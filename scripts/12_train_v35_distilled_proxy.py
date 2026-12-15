"""Train V3.5 Length-Matched + Tencent Zhuque Soft-Label Distilled Proxy Detector.

Two-stage curriculum on RTX 5070 8GB:
- Stage A (Debiased Representation): Train `hfl/chinese-roberta-wwm-ext` on length-matched
  public academic/frontier-LLM corpus (weight=1.0) + Zhuque soft-label train split (weight=4.0)
  for 3 epochs (`lr=2e-5`).
- Stage B (Zhuque Calibration Fine-Tune): Continue from Stage A best checkpoint on Zhuque
  soft-label train split (weight=3.0) + compact length-matched anchors (weight=0.5) for 3 epochs
  (`lr=1.2e-5`), selecting best checkpoint by Spearman + AUC + low Brier error on the held-out
  Zhuque validation split (`data/v35_zhuque_val.jsonl`).

Outputs:
- `checkpoints/vip_proxy_roberta_v35_distilled/best`
- `reports/v35_proxy_detector_metrics.json`
"""

from __future__ import annotations

import argparse
import inspect
import json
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
            padding="max_length",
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


def evaluate_on_records(model: Any, tokenizer: Any, records: list[dict[str, Any]], device: str, max_length: int = 512) -> dict[str, float]:
    import torch

    model.eval()
    probs: list[float] = []
    with torch.no_grad():
        for i in range(0, len(records), 16):
            batch_texts = [r["text"] for r in records[i : i + 16]]
            enc = tokenizer(
                batch_texts,
                truncation=True,
                max_length=max_length,
                padding=True,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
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


def make_hf_dataset(rows: list[dict[str, Any]]):
    from datasets import Dataset

    return Dataset.from_list(rows)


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
    from transformers import TrainingArguments

    train_ds = make_hf_dataset(encode_records(train_records, tokenizer, max_length=max_length))
    val_ds = make_hf_dataset(encode_records(val_records, tokenizer, max_length=max_length))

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
        "warmup_ratio": 0.1,
        "logging_steps": 25,
        eval_key: "epoch",
        "save_strategy": "epoch",
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "bf16": use_bf16,
        "fp16": (not use_bf16) and torch.cuda.is_available(),
        "dataloader_num_workers": default_num_workers(),
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    if "warmup_ratio" not in ta_sig:
        ta_kwargs.pop("warmup_ratio", None)
        ta_kwargs["warmup_steps"] = 20

    TrainerCls = build_weighted_soft_trainer()
    trainer = TrainerCls(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=train_ds,
        eval_dataset=val_ds,
    )
    trainer.train()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return evaluate_on_records(trainer.model, tokenizer, val_records, device=device, max_length=max_length)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V3.5 length-matched + Zhuque-distilled proxy detector")
    parser.add_argument("--base-model", type=str, default="hfl/chinese-roberta-wwm-ext")
    parser.add_argument("--stage-a-data", type=str, default="data/v35_stage_a_train.jsonl")
    parser.add_argument("--stage-b-data", type=str, default="data/v35_stage_b_train.jsonl")
    parser.add_argument("--zhuque-val", type=str, default="data/v35_zhuque_val.jsonl")
    parser.add_argument("--output-dir", type=str, default="checkpoints/vip_proxy_roberta_v35_distilled")
    parser.add_argument("--stage-a-epochs", type=int, default=3)
    parser.add_argument("--stage-b-epochs", type=int, default=3)
    args = parser.parse_args()

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    def load_jsonl(p: str) -> list[dict[str, Any]]:
        path = PROJECT_ROOT / p
        return [json.loads(l) for l in open(path, "r", encoding="utf-8") if l.strip()]

    stage_a_rows = load_jsonl(args.stage_a_data)
    stage_b_rows = load_jsonl(args.stage_b_data)
    zq_val_rows = load_jsonl(args.zhuque_val)

    out_root = PROJECT_ROOT / args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    stage_a_dir = out_root / "stage_a"
    stage_b_dir = out_root / "stage_b"
    best_dir = out_root / "best"

    reset_peak_vram()
    t0 = time.perf_counter()

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2, use_kernels=False)

    print(f"[V3.5 Stage A] Training on {len(stage_a_rows)} rows, validating on {len(zq_val_rows)} Zhuque val rows...", flush=True)
    stage_a_metrics = run_stage(
        model=model,
        tokenizer=tokenizer,
        train_records=stage_a_rows,
        val_records=zq_val_rows,
        out_dir=stage_a_dir,
        epochs=args.stage_a_epochs,
        lr=2e-5,
        batch_size=8,
        grad_accum=2,
        max_length=512,
    )
    print(f"[V3.5 Stage A Done] Zhuque Val Metrics: {json.dumps(stage_a_metrics)}", flush=True)
    (out_root / "stage_a_best").mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_root / "stage_a_best"))
    tokenizer.save_pretrained(str(out_root / "stage_a_best"))

    print(f"[V3.5 Stage B] Calibration fine-tune on {len(stage_b_rows)} rows...", flush=True)
    stage_b_metrics = run_stage(
        model=model,
        tokenizer=tokenizer,
        train_records=stage_b_rows,
        val_records=zq_val_rows,
        out_dir=stage_b_dir,
        epochs=args.stage_b_epochs,
        lr=1.2e-5,
        batch_size=8,
        grad_accum=2,
        max_length=512,
    )
    print(f"[V3.5 Stage B Done] Zhuque Val Metrics: {json.dumps(stage_b_metrics)}", flush=True)

    # Pick whichever stage achieved higher composite Zhuque alignment (Spearman + AUC - Brier)
    score_a = stage_a_metrics["spearman"] + stage_a_metrics["auc"] - stage_a_metrics["brier"]
    score_b = stage_b_metrics["spearman"] + stage_b_metrics["auc"] - stage_b_metrics["brier"]
    chosen = "stage_b" if score_b >= score_a else "stage_a"

    if chosen == "stage_b":
        model.save_pretrained(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))
    else:
        import shutil

        if best_dir.exists():
            shutil.rmtree(best_dir)
        shutil.copytree(out_root / "stage_a_best", best_dir)

    elapsed = round(time.perf_counter() - t0, 2)
    vram = get_vram_stats()
    summary = {
        "base_model": args.base_model,
        "stage_a_train_rows": len(stage_a_rows),
        "stage_b_train_rows": len(stage_b_rows),
        "zhuque_val_rows": len(zq_val_rows),
        "stage_a_val_metrics": stage_a_metrics,
        "stage_b_val_metrics": stage_b_metrics,
        "chosen_best_stage": chosen,
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram.get("peak_allocated_gb", 0.0),
        "output_dir": str(best_dir),
    }
    (PROJECT_ROOT / "reports" / "v35_proxy_detector_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[V3.5 Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    free_gpu_memory()


if __name__ == "__main__":
    main()
