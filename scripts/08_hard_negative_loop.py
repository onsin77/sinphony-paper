"""Stage 4: Real VIP Report Hard-Negative Replay & Incremental Proxy Update.

Addresses Review 1.4:
- Parses human-submitted VIP report annotations with severity levels (`重度`/`中度`/`轻度`/`未标红`).
- Aligns report fragments back to source paragraphs to extract hard negatives ("proxy said OK, VIP flagged red").
- Mixes hard negatives with an experience replay sample from `data/proxy_labels.jsonl` to prevent
  catastrophic forgetting, then runs lightweight incremental fine-tuning.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.metrics import ProxyDetectorScorer
from src.runtime import default_num_workers, free_gpu_memory, load_config, resolve_path
from src.vip_report_parser import align_paragraphs_with_vip_annotations, parse_vip_annotations

# Import sliding window helper and weighted trainer
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental VIP proxy fine-tuning from real report feedback")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--vip-report", required=True, help="Text file containing VIP flagged snippets & severity tags")
    parser.add_argument("--source-paras", required=True, help="JSONL or TXT of submitted paragraphs")
    parser.add_argument("--proxy-dir", default="checkpoints/vip_proxy_roberta/best")
    parser.add_argument("--replay-data", default="data/proxy_labels.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/vip_proxy_roberta_v2")
    parser.add_argument("--replay-ratio", type=float, default=2.0)
    parser.add_argument("--epochs", type=float, default=2.0)
    args = parser.parse_args()

    import importlib.util
    import torch
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

    spec = importlib.util.spec_from_file_location(
        "train_proxy_mod", str(PROJECT_ROOT / "scripts" / "03_train_proxy_detector.py")
    )
    proxy_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(proxy_mod)

    cfg = load_config(args.config)
    rep_dir = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT)
    rep_dir.mkdir(parents=True, exist_ok=True)

    report_text = Path(args.vip_report).read_text(encoding="utf-8")
    annotations = parse_vip_annotations(report_text)

    src_p = Path(args.source_paras)
    if src_p.suffix.lower() == ".jsonl":
        paras = [json.loads(l)["text"] if "text" in json.loads(l) else json.loads(l)["source_para"] for l in open(src_p, "r", encoding="utf-8") if l.strip()]
    else:
        paras = [p.strip() for p in src_p.read_text(encoding="utf-8").split("\n\n") if p.strip()]

    aligned = align_paragraphs_with_vip_annotations(paras, annotations)

    # Identify hard negatives where current proxy scored < 0.5 but VIP flagged >= 0.5
    proxy_dir = resolve_path(args.proxy_dir, PROJECT_ROOT)
    scorer = ProxyDetectorScorer(str(proxy_dir))
    pred_probs = scorer.predict_ai_probs([x["text"] for x in aligned])
    del scorer
    free_gpu_memory()

    hard_negs = []
    for rec, p in zip(aligned, pred_probs):
        rec["prev_proxy_prob"] = p
        if rec["label"] == 1 and p < 0.5:
            # Upweight hard negatives
            rec["weight"] = max(float(rec["weight"]), 1.5)
            hard_negs.append(rec)

    print(f"[HardNeg] Aligned {len(aligned)} paragraphs, discovered {len(hard_negs)} hard negatives.")

    # Mix with replay buffer
    replay_path = resolve_path(args.replay_data, PROJECT_ROOT)
    replay_pool = [json.loads(l) for l in open(replay_path, "r", encoding="utf-8") if l.strip()]
    rng = random.Random(42)
    n_replay = min(len(replay_pool), max(50, int(len(aligned) * args.replay_ratio)))
    replay_sample = rng.sample(replay_pool, n_replay)

    merged_records = aligned + replay_sample
    rng.shuffle(merged_records)

    tokenizer = AutoTokenizer.from_pretrained(str(proxy_dir))
    model = AutoModelForSequenceClassification.from_pretrained(str(proxy_dir), use_kernels=False)

    windows = proxy_mod.expand_sliding_windows(
        merged_records,
        tokenizer,
        max_length=int(cfg["training"]["proxy"]["max_length"]),
        stride=int(cfg["training"]["proxy"]["stride"]),
    )
    train_ds = Dataset.from_list(windows)

    out_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    ta = TrainingArguments(
        output_dir=str(out_dir),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        num_train_epochs=args.epochs,
        learning_rate=1e-5,
        bf16=use_bf16,
        fp16=(torch.cuda.is_available() and not use_bf16),
        dataloader_num_workers=default_num_workers(),
        remove_unused_columns=False,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    TrainerCls = proxy_mod.WeightedClassificationTrainer.build_trainer_class()
    t_kwargs = dict(model=model, args=ta, train_dataset=train_ds)
    t_params = inspect.signature(TrainerCls.__init__).parameters
    if "processing_class" in t_params:
        t_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in t_params:
        t_kwargs["tokenizer"] = tokenizer

    t0 = time.perf_counter()
    trainer = TrainerCls(**t_kwargs)
    trainer.train()

    best_dir = out_dir / "best"
    trainer.save_model(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))
    (rep_dir / "hard_negative_update.json").write_text(
        json.dumps(
            {
                "aligned_count": len(aligned),
                "hard_negative_count": len(hard_negs),
                "replay_count": len(replay_sample),
                "elapsed_sec": round(time.perf_counter() - t0, 2),
                "output_dir": str(best_dir),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[HardNeg] Updated proxy saved to {best_dir}")


if __name__ == "__main__":
    main()
