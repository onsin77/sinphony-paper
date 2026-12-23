"""Stage 1b: 4-bit QLoRA SFT with strict Response-Only Loss Masking.

Fixes Review items 2.3 and 2.6:
- Only tokens after `<|im_start|>assistant\n` compute loss (system & AI-styled user prompt are masked to -100).
- Dual backend support: Unsloth (WSL/Linux) or native HF bitsandbytes+SDPA (Windows Blackwell).
- Windows-safe DataLoader (num_workers=0) and gradient checkpointing (use_reentrant=False).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.runtime import (
    ResponseOnlyDataCollator,
    default_num_proc,
    default_num_workers,
    build_wddm_empty_cache_callback,
    chunked_causal_lm_loss,
    free_gpu_memory,
    get_vram_stats,
    load_causal_lm_and_tokenizer,
    load_config,
    prepare_4bit_model_wddm_safe,
    reset_peak_vram,
    resolve_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-bit QLoRA SFT model with response-only loss masking")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--data", default="data/sft_train.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/sft_qwen3_4b")
    parser.add_argument("--metrics-out", default="")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--epochs", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments

    cfg = load_config(args.config)
    sft_cfg = cfg["training"]["sft"]
    data_path = resolve_path(args.data, PROJECT_ROOT)
    out_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_seq_len = int(sft_cfg["max_seq_length"])
    epochs = args.epochs if args.epochs > 0 else float(sft_cfg["num_train_epochs"])

    t0 = time.perf_counter()
    reset_peak_vram()

    model, tokenizer, backend_used, model_used = load_causal_lm_and_tokenizer(
        model_name=cfg["models"]["base_model"],
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        backend=args.backend,
        for_training=True,
        fallback_model=cfg["models"].get("fallback_base_model"),
    )

    if backend_used == "unsloth":
        from unsloth import FastLanguageModel

        model = FastLanguageModel.get_peft_model(
            model,
            r=int(sft_cfg["lora_r"]),
            lora_alpha=int(sft_cfg["lora_alpha"]),
            lora_dropout=float(sft_cfg["lora_dropout"]),
            bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )
    else:
        model = prepare_4bit_model_wddm_safe(model)
        lora_cfg = LoraConfig(
            r=int(sft_cfg["lora_r"]),
            lora_alpha=int(sft_cfg["lora_alpha"]),
            lora_dropout=float(sft_cfg["lora_dropout"]),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.to(compute_dtype)

    model.print_trainable_parameters()

    raw_ds = load_dataset("json", data_files=str(data_path), split="train")

    def tokenize_chat(batch):
        texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in batch["messages"]
        ]
        enc = tokenizer(
            texts,
            truncation=False,
            add_special_tokens=False,
        )
        return {"input_ids": enc["input_ids"]}

    tok_ds = raw_ds.map(
        tokenize_chat,
        batched=True,
        num_proc=default_num_proc(),
        remove_columns=raw_ds.column_names,
    )
    pre_filter_n = len(tok_ds)
    tok_ds = tok_ds.filter(lambda x: len(x["input_ids"]) <= max_seq_len)
    print(f"[SFT] Kept {len(tok_ds)}/{pre_filter_n} complete untruncated samples (<= {max_seq_len} tokens)")

    collator = ResponseOnlyDataCollator(
        tokenizer=tokenizer,
        response_template="<|im_start|>assistant\n",
        max_length=max_seq_len,
    )

    # Verify masking sanity on first sample
    sample_batch = collator([tok_ds[0]])
    n_total = int(sample_batch["labels"].numel())
    n_unmasked = int((sample_batch["labels"] != -100).sum().item())
    print(f"[SFT] Sample 0 response-only loss tokens: {n_unmasked}/{n_total} ({n_unmasked / max(n_total, 1):.1%})")
    if n_unmasked == 0:
        raise RuntimeError("ResponseOnlyDataCollator masked 100% of sample 0; check chat template or max_seq_length!")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ta_kwargs = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=int(sft_cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(sft_cfg["gradient_accumulation_steps"]),
        num_train_epochs=epochs,
        max_steps=args.max_steps,
        learning_rate=float(sft_cfg["learning_rate"]),
        lr_scheduler_type="cosine",
        warmup_ratio=float(sft_cfg["warmup_ratio"]),
        optim="adamw_bnb_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=int(sft_cfg["logging_steps"]),
        save_steps=int(sft_cfg["save_steps"]),
        save_total_limit=int(sft_cfg["save_total_limit"]),
        dataloader_num_workers=default_num_workers(),
        remove_unused_columns=False,
        report_to="none",
        seed=42,
    )
    sig_params = inspect.signature(TrainingArguments.__init__).parameters
    if "warmup_ratio" not in sig_params and "warmup_steps" in sig_params:
        ratio = ta_kwargs.pop("warmup_ratio", 0.05)
        ta_kwargs["warmup_steps"] = float(ratio)

    trainer_kwargs = dict(
        model=model,
        args=TrainingArguments(**ta_kwargs),
        train_dataset=tok_ds,
        data_collator=collator,
        callbacks=[build_wddm_empty_cache_callback()],
    )
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "compute_loss_func" in trainer_params:
        trainer_kwargs["compute_loss_func"] = chunked_causal_lm_loss
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    train_result = trainer.train()

    final_dir = out_dir / "final_lora"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    vram = get_vram_stats()
    elapsed = round(time.perf_counter() - t0, 2)
    git_head = "unknown"
    git_dirty: bool | None = None
    try:
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True, stderr=subprocess.DEVNULL).strip()
        git_dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=str(PROJECT_ROOT), text=True, stderr=subprocess.DEVNULL).strip())
    except Exception:
        pass
    metrics = {
        "backend": backend_used,
        "base_model": model_used,
        "data_path": str(args.data),
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest() if data_path.is_file() else "",
        "git_head": git_head,
        "git_dirty": git_dirty,
        "train_samples": len(tok_ds),
        "epochs": epochs,
        "max_steps": int(args.max_steps),
        "learning_rate": float(sft_cfg["learning_rate"]),
        "warmup_ratio": float(sft_cfg.get("warmup_ratio", 0.05)),
        "lora_r": int(sft_cfg.get("lora_r", 16)),
        "lora_alpha": int(sft_cfg.get("lora_alpha", 32)),
        "effective_batch_size": int(sft_cfg["per_device_train_batch_size"]) * int(sft_cfg["gradient_accumulation_steps"]),
        "max_seq_length": max_seq_len,
        "seed": 42,
        "global_step": int(getattr(trainer.state, "global_step", 0)),
        "train_loss": round(float(train_result.training_loss), 4),
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram["max_allocated_gb"],
        "output_dir": str(final_dir),
    }
    report_p = (
        resolve_path(args.metrics_out, PROJECT_ROOT)
        if args.metrics_out
        else resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT) / "sft_train_metrics.json"
    )
    report_p.parent.mkdir(parents=True, exist_ok=True)
    report_p.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SFT] Finished: {json.dumps(metrics, ensure_ascii=False)}")

    del trainer, model, tokenizer
    free_gpu_memory()


if __name__ == "__main__":
    main()
