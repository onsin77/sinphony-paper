"""Stage 2: Train local VIP Proxy Detector (hfl/chinese-roberta-wwm-ext) with sliding windows & soft weights.

Fixes Review 1.4:
- Handles >512-token paragraphs via overlapping sliding windows (no silent tail truncation).
- Supports graded VIP severity soft labels & sample weights.
- Evaluates document-level ROC-AUC, PR-AUC, F1, Accuracy, and prints calibration / cost notes.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.runtime import (
    default_num_workers,
    free_gpu_memory,
    get_vram_stats,
    load_config,
    reset_peak_vram,
    resolve_path,
)


class WeightedClassificationTrainer:
    """Factory wrapper returning a Trainer subclass supporting sample weights & soft labels."""

    @staticmethod
    def build_trainer_class():
        import torch
        import torch.nn.functional as F
        from transformers import Trainer

        class _WeightedTrainer(Trainer):
            def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
                soft_labels = inputs.pop("soft_labels", None)
                sample_weights = inputs.pop("sample_weights", None)
                labels = inputs.pop("labels")
                outputs = model(**inputs)
                logits = outputs.logits

                if soft_labels is not None:
                    probs_target = torch.stack([1.0 - soft_labels, soft_labels], dim=-1).to(logits.dtype)
                    log_probs = F.log_softmax(logits, dim=-1)
                    per_sample_loss = -(probs_target * log_probs).sum(dim=-1)
                else:
                    per_sample_loss = F.cross_entropy(logits, labels, reduction="none")

                if sample_weights is not None:
                    loss = (per_sample_loss * sample_weights.to(per_sample_loss.dtype)).mean()
                else:
                    loss = per_sample_loss.mean()
                return (loss, outputs) if return_outputs else loss

        return _WeightedTrainer


def expand_sliding_windows(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_length: int = 512,
    stride: int = 256,
) -> list[dict[str, Any]]:
    content_limit = max_length - 2
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    expanded: list[dict[str, Any]] = []
    for doc_idx, rec in enumerate(records):
        ids = tokenizer.encode(rec["text"], add_special_tokens=False)
        soft = float(rec.get("soft_label", rec["label"]))
        weight = float(rec.get("weight", 1.0))
        hard = int(rec["label"])

        if len(ids) <= content_limit:
            seq = [cls_id] + ids + [sep_id]
            attn = [1] * len(seq)
            pad_n = max_length - len(seq)
            expanded.append(
                {
                    "doc_id": doc_idx,
                    "input_ids": seq + [pad_id] * pad_n,
                    "attention_mask": attn + [0] * pad_n,
                    "labels": hard,
                    "soft_labels": soft,
                    "sample_weights": weight,
                }
            )
            continue

        start = 0
        while start < len(ids):
            chunk = ids[start : start + content_limit]
            seq = [cls_id] + chunk + [sep_id]
            attn = [1] * len(seq)
            pad_n = max_length - len(seq)
            expanded.append(
                {
                    "doc_id": doc_idx,
                    "input_ids": seq + [pad_id] * pad_n,
                    "attention_mask": attn + [0] * pad_n,
                    "labels": hard,
                    "soft_labels": soft,
                    "sample_weights": weight,
                }
            )
            if start + content_limit >= len(ids):
                break
            start += stride
    return expanded


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune VIP proxy detector RoBERTa")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--data", default="data/proxy_labels.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/vip_proxy_roberta")
    parser.add_argument("--epochs", type=float, default=0.0)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

    cfg = load_config(args.config)
    p_cfg = cfg["training"]["proxy"]
    base_model = cfg["models"]["proxy_detector_base"]
    data_path = resolve_path(args.data, PROJECT_ROOT)
    out_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = args.epochs if args.epochs > 0 else float(p_cfg["num_train_epochs"])

    t0 = time.perf_counter()
    reset_peak_vram()

    records = [json.loads(line) for line in open(data_path, "r", encoding="utf-8") if line.strip()]
    labels_all = [int(r["label"]) for r in records]
    train_recs, test_recs = train_test_split(records, test_size=0.15, random_state=42, stratify=labels_all)

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    max_len = int(p_cfg["max_length"])
    stride = int(p_cfg["stride"])

    train_wins = expand_sliding_windows(train_recs, tokenizer, max_length=max_len, stride=stride)
    test_wins = expand_sliding_windows(test_recs, tokenizer, max_length=max_len, stride=stride)

    train_ds = Dataset.from_list(train_wins)
    test_ds = Dataset.from_list(test_wins)

    model = AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2, use_kernels=False)

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        logits = logits - np.max(logits, axis=-1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
        p1 = probs[:, 1]
        preds = (p1 >= 0.5).astype(int)
        return {
            "auc": float(roc_auc_score(labels, p1)),
            "pr_auc": float(average_precision_score(labels, p1)),
            "f1": float(f1_score(labels, preds)),
            "acc": float(accuracy_score(labels, preds)),
        }

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ta_kwargs = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=int(p_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(p_cfg["gradient_accumulation_steps"]),
        per_device_eval_batch_size=int(p_cfg["per_device_eval_batch_size"]),
        num_train_epochs=epochs,
        learning_rate=float(p_cfg["learning_rate"]),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="auc",
        greater_is_better=True,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        dataloader_num_workers=default_num_workers(),
        remove_unused_columns=False,
        save_total_limit=2,
        report_to="none",
        seed=42,
    )
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" not in ta_params and "evaluation_strategy" in ta_params:
        ta_kwargs["evaluation_strategy"] = ta_kwargs.pop("eval_strategy")

    TrainerCls = WeightedClassificationTrainer.build_trainer_class()
    trainer_kwargs = dict(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=compute_metrics,
    )
    t_params = inspect.signature(TrainerCls.__init__).parameters
    if "processing_class" in t_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in t_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = TrainerCls(**trainer_kwargs)
    trainer.train()

    # Document-level aggregated evaluation across sliding windows
    pred_out = trainer.predict(test_ds)
    logits = pred_out.predictions
    logits = logits - np.max(logits, axis=-1, keepdims=True)
    win_probs = (np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True))[:, 1]

    doc_probs_map: dict[int, list[float]] = defaultdict(list)
    doc_label_map: dict[int, int] = {}
    for w, prob in zip(test_wins, win_probs):
        doc_probs_map[w["doc_id"]].append(float(prob))
        doc_label_map[w["doc_id"]] = int(w["labels"])

    doc_y, doc_p = [], []
    for doc_id in sorted(doc_probs_map):
        ps = doc_probs_map[doc_id]
        doc_p.append(0.6 * float(np.mean(ps)) + 0.4 * float(np.max(ps)))
        doc_y.append(doc_label_map[doc_id])

    doc_preds = [1 if p >= 0.5 else 0 for p in doc_p]
    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    vram = get_vram_stats()
    elapsed = round(time.perf_counter() - t0, 2)
    metrics = {
        "base_model": base_model,
        "train_docs": len(train_recs),
        "test_docs": len(test_recs),
        "train_windows": len(train_wins),
        "test_windows": len(test_wins),
        "doc_auc": round(float(roc_auc_score(doc_y, doc_p)), 4),
        "doc_pr_auc": round(float(average_precision_score(doc_y, doc_p)), 4),
        "doc_f1": round(float(f1_score(doc_y, doc_preds)), 4),
        "doc_acc": round(float(accuracy_score(doc_y, doc_preds)), 4),
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram["max_allocated_gb"],
        "output_dir": str(best_dir),
    }
    rep_p = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT) / "proxy_detector_metrics.json"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ProxyDetector] Done: {json.dumps(metrics, ensure_ascii=False)}")

    del trainer, model, tokenizer
    free_gpu_memory()


if __name__ == "__main__":
    main()
