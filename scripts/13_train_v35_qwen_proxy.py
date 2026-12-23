"""Train V3.5-Qwen0.5B Distilled Proxy Detector (modern 2024 CausalLM backbone + LoRA + Zhuque soft labels).

Apples-to-apples architectural ablation vs `hfl/chinese-roberta-wwm-ext`:
- Exact same length-matched + Zhuque-distilled data (`v35_stage_a_train.jsonl`, `v35_stage_b_train.jsonl`, `v35_zhuque_val.jsonl`).
- Uses `Qwen/Qwen2.5-0.5B` (494M, 151k vocab, modern math/code/Chinese pretraining) with LoRA (`r=16`) + trainable score head.
- Merges LoRA adapters into standalone `AutoModelForSequenceClassification` saved at
  `checkpoints/vip_proxy_qwen05b_v35_distilled/best` so existing inference code loads it seamlessly.
"""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.runtime import default_num_workers, free_gpu_memory, get_vram_stats, reset_peak_vram


def build_weighted_soft_trainer():
    import torch
    import torch.nn.functional as F
    from transformers import Trainer

    class _DistillTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            soft_labels = inputs.pop("soft_labels", None)
            sample_weights = inputs.pop("sample_weights", None)
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits

            if soft_labels is not None:
                p = soft_labels.clamp(1e-4, 1.0 - 1e-4).to(logits.dtype)
                probs_target = torch.stack([1.0 - p, p], dim=-1)
                log_probs = F.log_softmax(logits, dim=-1)
                per_sample_loss = -(probs_target * log_probs).sum(dim=-1)
            else:
                per_sample_loss = F.cross_entropy(logits, labels, reduction="none")

            if sample_weights is not None:
                loss = (per_sample_loss * sample_weights.to(per_sample_loss.dtype)).mean()
            else:
                loss = per_sample_loss.mean()
            return (loss, outputs) if return_outputs else loss

    return _DistillTrainer


def encode_records(records: list[dict[str, Any]], tokenizer: Any, max_length: int = 512) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    for rec in records:
        tok = tokenizer(
            rec["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        encoded.append(
            {
                "input_ids": tok["input_ids"],
                "attention_mask": tok["attention_mask"],
                "labels": int(rec["label"]),
                "soft_labels": float(rec.get("soft_label", rec["label"])),
                "sample_weights": float(rec.get("weight", 1.0)),
            }
        )
    return encoded


def make_dynamic_collator(pad_token_id: int):
    import torch

    def _collate(features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        # Pad to multiple of 8 for tensor core efficiency
        max_len = ((max_len + 7) // 8) * 8
        input_ids = []
        attn_masks = []
        for f in features:
            pad_n = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_token_id] * pad_n)
            attn_masks.append(f["attention_mask"] + [0] * pad_n)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            "labels": torch.tensor([f["labels"] for f in features], dtype=torch.long),
            "soft_labels": torch.tensor([f["soft_labels"] for f in features], dtype=torch.float32),
            "sample_weights": torch.tensor([f["sample_weights"] for f in features], dtype=torch.float32),
        }

    return _collate


def evaluate_on_records(model: Any, tokenizer: Any, records: list[dict[str, Any]], device: str, max_length: int = 512) -> dict[str, float]:
    import torch

    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(records), 8):
            batch_texts = [r["text"] for r in records[i : i + 8]]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits.float()
            p1 = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
            probs.extend(p1)

    y_soft = np.array([float(r.get("soft_label", r["label"])) for r in records], dtype=np.float32)
    y_hard = np.array([int(r["label"]) for r in records], dtype=np.int32)
    p_arr = np.array(probs, dtype=np.float32)

    auc = float(roc_auc_score(y_hard, p_arr)) if len(set(y_hard.tolist())) > 1 else 0.0
    pr_auc = float(average_precision_score(y_hard, p_arr)) if len(set(y_hard.tolist())) > 1 else 0.0
    f1 = float(f1_score(y_hard, (p_arr >= 0.5).astype(int))) if len(set(y_hard.tolist())) > 1 else 0.0
    sp = float(spearmanr(p_arr, y_soft).statistic) if np.std(p_arr) > 1e-8 and np.std(y_soft) > 1e-8 else 0.0
    pe = float(pearsonr(p_arr, y_soft).statistic) if np.std(p_arr) > 1e-8 and np.std(y_soft) > 1e-8 else 0.0
    mae = float(np.mean(np.abs(p_arr - y_soft)))
    brier = float(np.mean((p_arr - y_soft) ** 2))
    return {
        "auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "spearman": round(sp, 4),
        "pearson": round(pe, 4),
        "mae": round(mae, 4),
        "brier": round(brier, 4),
    }


def run_stage(
    model: Any,
    tokenizer: Any,
    train_records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    out_dir: Path,
    epochs: int,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_length: int,
) -> dict[str, float]:
    import torch
    from datasets import Dataset
    from transformers import TrainingArguments

    train_ds = Dataset.from_list(encode_records(train_records, tokenizer, max_length=max_length))
    val_ds = Dataset.from_list(encode_records(val_records, tokenizer, max_length=max_length))

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ta_sig = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in ta_sig else "evaluation_strategy"
    ta_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": batch_size * 2,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": lr,
        "weight_decay": 0.01,
        "logging_steps": 40,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "bf16": use_bf16,
        "fp16": (not use_bf16) and torch.cuda.is_available(),
        "gradient_checkpointing": False,
        "dataloader_num_workers": default_num_workers(),
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    if "warmup_ratio" in ta_sig:
        ta_kwargs["warmup_ratio"] = 0.08
    else:
        ta_kwargs["warmup_steps"] = 20

    TrainerCls = build_weighted_soft_trainer()
    trainer = TrainerCls(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=make_dynamic_collator(tokenizer.pad_token_id),
    )
    trainer.train()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return evaluate_on_records(trainer.model, tokenizer, val_records, device=device, max_length=max_length)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Qwen2.5-0.5B LoRA distilled proxy detector")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--stage-a-data", type=str, default="data/v35_stage_a_train.jsonl")
    parser.add_argument("--stage-b-data", type=str, default="data/v35_stage_b_train.jsonl")
    parser.add_argument("--zhuque-val", type=str, default="data/v35_zhuque_val.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/vip_proxy_qwen05b_v35_distilled")
    parser.add_argument("--metrics-out", type=str, default="reports/v35_qwen05b_proxy_metrics.json")
    parser.add_argument("--stage-a-epochs", type=int, default=2)
    parser.add_argument("--stage-b-epochs", type=int, default=3)
    args = parser.parse_args()

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    def load_jsonl(p: str) -> list[dict[str, Any]]:
        return [json.loads(l) for l in open(PROJECT_ROOT / p, "r", encoding="utf-8") if l.strip()]

    stage_a_rows = load_jsonl(args.stage_a_data)
    stage_b_rows = load_jsonl(args.stage_b_data)
    zq_val_rows = load_jsonl(args.zhuque_val)

    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    best_dir = out_root / "best"

    reset_peak_vram()
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        dtype=dtype,
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        modules_to_save=["score"],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    print(f"[V3.5-Qwen0.5B Stage A] Training on {len(stage_a_rows)} rows...", flush=True)
    stage_a_metrics = run_stage(
        model=model,
        tokenizer=tokenizer,
        train_records=stage_a_rows,
        val_records=zq_val_rows,
        out_dir=out_root / "stage_a",
        epochs=args.stage_a_epochs,
        lr=1.5e-4,
        batch_size=4,
        grad_accum=4,
        max_length=512,
    )
    print(f"[V3.5-Qwen0.5B Stage A Done] Zhuque Val: {json.dumps(stage_a_metrics)}", flush=True)

    # Snapshot Stage A adapter
    stage_a_adapter = out_root / "stage_a_adapter"
    model.save_pretrained(str(stage_a_adapter))

    print(f"[V3.5-Qwen0.5B Stage B] Calibration on {len(stage_b_rows)} rows...", flush=True)
    stage_b_metrics = run_stage(
        model=model,
        tokenizer=tokenizer,
        train_records=stage_b_rows,
        val_records=zq_val_rows,
        out_dir=out_root / "stage_b",
        epochs=args.stage_b_epochs,
        lr=5e-5,
        batch_size=4,
        grad_accum=4,
        max_length=512,
    )
    print(f"[V3.5-Qwen0.5B Stage B Done] Zhuque Val: {json.dumps(stage_b_metrics)}", flush=True)

    score_a = stage_a_metrics["spearman"] + stage_a_metrics["auc"] - stage_a_metrics["brier"]
    score_b = stage_b_metrics["spearman"] + stage_b_metrics["auc"] - stage_b_metrics["brier"]
    chosen = "stage_b" if score_b >= score_a else "stage_a"

    if chosen == "stage_a":
        # Reload stage_a adapter before merging
        from peft import PeftModel

        del model
        free_gpu_memory()
        base2 = AutoModelForSequenceClassification.from_pretrained(
            args.base_model, num_labels=2, dtype=dtype, low_cpu_mem_usage=True, use_kernels=False
        )
        base2.config.pad_token_id = tokenizer.pad_token_id
        model = PeftModel.from_pretrained(base2, str(stage_a_adapter))

    merged = model.merge_and_unload()
    merged.config.pad_token_id = tokenizer.pad_token_id
    if best_dir.exists():
        shutil.rmtree(best_dir)
    merged.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    elapsed = round(time.perf_counter() - t0, 2)
    vram = get_vram_stats()
    summary = {
        "base_model": args.base_model,
        "stage_a_val_metrics": stage_a_metrics,
        "stage_b_val_metrics": stage_b_metrics,
        "chosen_best_stage": chosen,
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram.get("peak_allocated_gb", 0.0),
        "output_dir": str(best_dir),
    }
    metrics_out_path = PROJECT_ROOT / args.metrics_out
    metrics_out_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_out_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[V3.5-Qwen0.5B Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    free_gpu_memory()


if __name__ == "__main__":
    main()
