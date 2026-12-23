"""Stage 3c: 4-bit DPO Preference Alignment with Dual-Adapter SFT Reference Anchoring.

Fixes Review items 2.1 and 2.6:
- NEVER lets `ref_model=None` silently fall back to un-finetuned base Qwen!
- On TRL >= 1.x (such as installed TRL 1.19.0 + PEFT 0.22.0): loads the trained SFT LoRA
  with adapter_name="default"; DPOTrainer automatically clones `"default"` into frozen `"ref"`
  so KL regularization anchors strictly to the SFT model without duplicating 4-bit base weights.
- On older TRL versions supporting `model_adapter_name` / `ref_adapter_name`, explicitly attaches
  both `"sft_train"` and `"sft_ref"`.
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
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.runtime import (
    build_wddm_empty_cache_callback,
    default_num_workers,
    free_gpu_memory,
    get_vram_stats,
    load_causal_lm_and_tokenizer,
    load_config,
    prepare_4bit_model_wddm_safe,
    reset_peak_vram,
    resolve_path,
)


class MarginEarlyStopTracker:
    """Pure-Python state machine to prevent DPO reward-margin collapse (e.g., V6.1 margin=7.70).

    Triggers once `rewards/margins >= target_margin` for `patience` consecutive logged steps
    after `min_steps`, preserving multi-candidate sampling diversity.
    """

    def __init__(self, target_margin: float, min_steps: int = 15, patience: int = 2) -> None:
        self.target_margin = float(target_margin)
        self.min_steps = max(1, int(min_steps))
        self.patience = max(1, int(patience))
        self.consecutive_hits = 0
        self.triggered = False
        self.stopped_step: int | None = None
        self.stopped_margin: float | None = None

    def update(self, step: int, logs: dict[str, Any] | None) -> bool:
        if self.target_margin <= 0 or self.triggered or not logs:
            return False
        if "rewards/margins" not in logs or logs["rewards/margins"] is None:
            return False
        margin = float(logs["rewards/margins"])
        if step < self.min_steps:
            return False
        if margin >= self.target_margin:
            self.consecutive_hits += 1
            if self.consecutive_hits >= self.patience:
                self.triggered = True
                self.stopped_step = int(step)
                self.stopped_margin = round(margin, 4)
                return True
        else:
            self.consecutive_hits = 0
        return False


def build_margin_early_stopping_callback(tracker: MarginEarlyStopTracker) -> Any:
    """Wrap MarginEarlyStopTracker as a HuggingFace TrainerCallback."""
    from transformers import TrainerCallback

    class _MarginEarlyStopCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if tracker.update(int(getattr(state, "global_step", 0)), logs):
                print(
                    f"[DPO MarginGuard] Stopping cleanly at step={tracker.stopped_step} "
                    f"(rewards/margins={tracker.stopped_margin} >= target={tracker.target_margin} "
                    f"for {tracker.patience} consecutive logs)",
                    flush=True,
                )
                control.should_save = True
                control.should_training_stop = True
            return control

    return _MarginEarlyStopCallback()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 4-bit DPO with SFT reference adapter anchoring")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--sft-lora", default="checkpoints/sft_qwen3_4b/final_lora")
    parser.add_argument("--data", default="data/dpo_train.jsonl")
    parser.add_argument("--output-dir", default="checkpoints/dpo_qwen3_4b")
    parser.add_argument("--metrics-out", default="")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--epochs", type=float, default=0.0)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--beta", type=float, default=0.0, help="Optional DPO beta override (0 = use config)")
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.0,
        help="Optional DPO learning rate override (0 = use config)",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=0,
        help="Optional checkpoint save_steps override (0 = use config; e.g., 20 for healthy-margin snapshots)",
    )
    parser.add_argument(
        "--save-total-limit",
        type=int,
        default=0,
        help="Optional save_total_limit override (0 = use config)",
    )
    parser.add_argument(
        "--target-margin-stop",
        type=float,
        default=0.0,
        help="Stop DPO cleanly once rewards/margins >= target for --margin-patience logs (0 = disabled; V6.2 recommends 2.8-3.2)",
    )
    parser.add_argument(
        "--min-steps-before-margin-stop",
        type=int,
        default=15,
        help="Minimum global_step before margin early stopping can trigger",
    )
    parser.add_argument(
        "--margin-patience",
        type=int,
        default=2,
        help="Consecutive log hits >= --target-margin-stop required before stopping",
    )
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from trl import DPOConfig, DPOTrainer

    cfg = load_config(args.config)
    dpo_cfg = cfg["training"]["dpo"]
    sft_lora_dir = resolve_path(args.sft_lora, PROJECT_ROOT)
    data_path = resolve_path(args.data, PROJECT_ROOT)
    out_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_length = int(dpo_cfg["max_length"])
    max_prompt_length = int(dpo_cfg["max_prompt_length"])
    epochs = args.epochs if args.epochs > 0 else float(dpo_cfg["num_train_epochs"])
    beta = float(args.beta if args.beta > 0 else dpo_cfg["beta"])
    learning_rate = float(
        args.learning_rate if args.learning_rate > 0 else dpo_cfg["learning_rate"]
    )
    save_steps = int(args.save_steps if args.save_steps > 0 else dpo_cfg["save_steps"])
    save_total_limit = int(args.save_total_limit if args.save_total_limit > 0 else dpo_cfg["save_total_limit"])
    per_device_bs = int(dpo_cfg["per_device_train_batch_size"])
    grad_accum = int(dpo_cfg["gradient_accumulation_steps"])

    t0 = time.perf_counter()
    reset_peak_vram()

    base_model, tokenizer, backend_used, model_used = load_causal_lm_and_tokenizer(
        model_name=cfg["models"]["base_model"],
        max_seq_length=max_length,
        load_in_4bit=True,
        backend=args.backend,
        for_training=True,
        fallback_model=cfg["models"].get("fallback_base_model"),
    )

    if backend_used != "unsloth":
        base_model = prepare_4bit_model_wddm_safe(base_model)
    else:
        base_model.gradient_checkpointing_enable()

    dpo_config_params = inspect.signature(DPOConfig.__init__).parameters
    dpo_trainer_params = inspect.signature(DPOTrainer.__init__).parameters
    explicit_adapter_names = (
        "model_adapter_name" in dpo_config_params or "model_adapter_name" in dpo_trainer_params
    )

    if explicit_adapter_names:
        model = PeftModel.from_pretrained(
            base_model,
            str(sft_lora_dir),
            is_trainable=True,
            adapter_name="sft_train",
        )
        model.load_adapter(str(sft_lora_dir), adapter_name="sft_ref")
        model.set_adapter("sft_train")
        for n, p in model.named_parameters():
            if "sft_ref" in n:
                p.requires_grad_(False)
        active_adapter = "sft_train"
        print("[DPO] Loaded explicit dual adapters: 'sft_train' & frozen 'sft_ref'")
    else:
        # Modern TRL (e.g. 1.19.0) clones PEFT 'default' adapter into frozen 'ref' inside DPOTrainer.__init__
        model = PeftModel.from_pretrained(
            base_model,
            str(sft_lora_dir),
            is_trainable=True,
            adapter_name="default",
        )
        active_adapter = "default"
        print("[DPO] Loaded SFT adapter as 'default' (TRL auto-clones frozen 'ref' copy of SFT adapter)")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    target_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for name, param in model.named_parameters():
        if ("lora_" in name) and param.dtype != target_dtype:
            param.data = param.data.to(target_dtype)

    raw_ds = load_dataset("json", data_files=str(data_path), split="train")
    keep_cols = {"prompt", "chosen", "rejected"}
    drop_cols = [c for c in raw_ds.column_names if c not in keep_cols]
    if drop_cols:
        raw_ds = raw_ds.remove_columns(drop_cols)

    cfg_kwargs = dict(
        output_dir=str(out_dir),
        beta=beta,
        max_length=max_length,
        max_prompt_length=max_prompt_length,
        precompute_ref_log_probs=True,
        precompute_ref_batch_size=1,
        per_device_train_batch_size=per_device_bs,
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=epochs,
        max_steps=args.max_steps,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=float(dpo_cfg["warmup_ratio"]),
        optim="adamw_bnb_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        logging_steps=int(dpo_cfg["logging_steps"]),
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        dataloader_num_workers=default_num_workers(),
        report_to="none",
        seed=42,
    )
    if "warmup_ratio" not in dpo_config_params and "warmup_steps" in dpo_config_params:
        ratio = cfg_kwargs.pop("warmup_ratio", 0.1)
        cfg_kwargs["warmup_steps"] = float(ratio)

    callbacks = [build_wddm_empty_cache_callback()]
    margin_tracker: MarginEarlyStopTracker | None = None
    if args.target_margin_stop > 0:
        margin_tracker = MarginEarlyStopTracker(
            target_margin=float(args.target_margin_stop),
            min_steps=int(args.min_steps_before_margin_stop),
            patience=int(args.margin_patience),
        )
        callbacks.append(build_margin_early_stopping_callback(margin_tracker))
        print(
            f"[DPO] Enabled MarginGuard: target={margin_tracker.target_margin} "
            f"min_steps={margin_tracker.min_steps} patience={margin_tracker.patience}"
        )

    trainer_kwargs = dict(
        model=model,
        ref_model=None,
        train_dataset=raw_ds,
        callbacks=callbacks,
    )

    if "model_adapter_name" in dpo_config_params:
        cfg_kwargs["model_adapter_name"] = "sft_train"
        cfg_kwargs["ref_adapter_name"] = "sft_ref"
    elif "model_adapter_name" in dpo_trainer_params:
        trainer_kwargs["model_adapter_name"] = "sft_train"
        trainer_kwargs["ref_adapter_name"] = "sft_ref"

    filtered_cfg_kwargs = {k: v for k, v in cfg_kwargs.items() if k in dpo_config_params}
    dropped_cfg_keys = sorted(k for k in cfg_kwargs.keys() if k not in dpo_config_params)
    dpo_args = DPOConfig(**filtered_cfg_kwargs)
    trainer_kwargs["args"] = dpo_args

    if "processing_class" in dpo_trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in dpo_trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    class _WddmSafeDPOTrainer(DPOTrainer):
        """Flush PyTorch CUDA cache after each precompute_ref_log_probs batch to prevent WDDM VRAM paging."""

        def compute_ref_log_probs(self, model, inputs):
            out = super().compute_ref_log_probs(model, inputs)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return out

    trainer = _WddmSafeDPOTrainer(**trainer_kwargs)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Verify reference adapter actually exists and is frozen (not falling back to raw un-tuned Qwen)
    ref_adapter_present = "ref" in getattr(model, "peft_config", {}) or "sft_ref" in getattr(model, "peft_config", {})
    if not ref_adapter_present:
        raise RuntimeError("Reference SFT adapter was not created! Refusing to anchor DPO to un-tuned base model.")
    print(f"[DPO] Verified PEFT adapters attached: {list(model.peft_config.keys())}")

    # Ensure ref adapter weights have matching dtype with base/compute (bf16 on QLoRA)
    if getattr(model, "is_loaded_in_4bit", False):
        target_dtype = torch.bfloat16 if use_bf16 else torch.float16
        for name, param in model.named_parameters():
            if ".ref." in name and param.dtype != target_dtype:
                param.data = param.data.to(target_dtype)

    train_result = trainer.train()

    final_dir = out_dir / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter(active_adapter)
    model.save_pretrained(str(final_dir), selected_adapters=[active_adapter])
    nested_dir = final_dir / active_adapter
    if nested_dir.exists() and (nested_dir / "adapter_config.json").exists():
        import shutil

        for f in nested_dir.iterdir():
            shutil.move(str(f), str(final_dir / f.name))
        nested_dir.rmdir()
    tokenizer.save_pretrained(str(final_dir))
    try:
        trainer.state.save_to_json(str(final_dir / "trainer_state.json"))
    except Exception:
        pass

    vram = get_vram_stats()
    elapsed = round(time.perf_counter() - t0, 2)
    log_hist = [x for x in trainer.state.log_history if "rewards/margins" in x]
    first_margin = log_hist[0]["rewards/margins"] if log_hist else None
    last_margin = log_hist[-1]["rewards/margins"] if log_hist else None
    last_margin_step = int(log_hist[-1].get("step", 0)) if log_hist else None
    last_5_margin_logs = [
        {
            "step": int(x.get("step", 0)),
            "loss": round(float(x["loss"]), 4) if "loss" in x and x["loss"] is not None else None,
            "margin": round(float(x["rewards/margins"]), 4),
        }
        for x in log_hist[-5:]
    ]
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
        "peft_adapters_used": list(model.peft_config.keys()),
        "sft_lora": str(args.sft_lora),
        "data_path": str(args.data),
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest() if data_path.is_file() else "",
        "git_head": git_head,
        "git_dirty": git_dirty,
        "train_samples": len(raw_ds),
        "epochs": epochs,
        "max_steps": int(args.max_steps),
        "beta": beta,
        "learning_rate": learning_rate,
        "seed": 42,
        "effective_batch_size": per_device_bs * grad_accum,
        "max_length": max_length,
        "max_prompt_length_requested": max_prompt_length,
        "max_prompt_length_applied_by_trl": filtered_cfg_kwargs.get("max_prompt_length"),
        "dropped_dpo_config_keys": dropped_cfg_keys,
        "save_steps": save_steps,
        "save_total_limit": save_total_limit,
        "target_margin_stop": float(args.target_margin_stop),
        "min_steps_before_margin_stop": int(args.min_steps_before_margin_stop),
        "margin_patience": int(args.margin_patience),
        "stopped_by_margin_guard": bool(margin_tracker.triggered) if margin_tracker is not None else False,
        "stopped_step": margin_tracker.stopped_step if margin_tracker is not None else None,
        "stopped_margin": margin_tracker.stopped_margin if margin_tracker is not None else None,
        "global_step": int(getattr(trainer.state, "global_step", 0)),
        "train_loss": round(float(train_result.training_loss), 4),
        "first_logged_margin": round(float(first_margin), 4) if first_margin is not None else None,
        "last_logged_margin": round(float(last_margin), 4) if last_margin is not None else None,
        "last_logged_margin_step": last_margin_step,
        "last_5_margin_logs": last_5_margin_logs,
        "final_trainer_state_json": str(final_dir / "trainer_state.json"),
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram["max_allocated_gb"],
        "output_dir": str(final_dir),
    }
    rep_p = (
        resolve_path(args.metrics_out, PROJECT_ROOT)
        if args.metrics_out
        else resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT) / "dpo_train_metrics.json"
    )
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DPO] Done: {json.dumps(metrics, ensure_ascii=False)}")

    del trainer, model, tokenizer
    free_gpu_memory()


if __name__ == "__main__":
    main()
