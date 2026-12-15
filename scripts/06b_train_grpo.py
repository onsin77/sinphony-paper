"""Stage 3d: Online Verifiable-Reward GRPO Fine-Tuning on 8 GB RTX 5070.

Heterogeneous CPU+GPU design:
- Policy + reference log-probs run in 4-bit + BF16 on GPU (`cast_lm_head_to_fp32=False` to avoid WDDM paging).
- Proxy RoBERTa detector runs on 24-core CPU (`device="cpu"`), consuming 0 GiB GPU VRAM.
- Verifiable reward combines:
  +1.0 if all placeholders survive intact & restore cleanly (-1.0 penalty otherwise)
  + (1.0 - composite_ai_risk) from CPU proxy prob + cliché density + sentence-length burstiness
  - excess copy penalty if 13-gram overlap with source > 0.50.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.metrics import (
    ProxyDetectorScorer,
    compute_burstiness,
    compute_cliche_stats,
    compute_composite_ai_risk,
    compute_copy_ratio,
)
from src.placeholder_guard import check_rigid_tokens, protect_with_placeholders, restore_placeholders
from src.prompts import format_dpo_prompt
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Online GRPO alignment with CPU proxy + verifiable placeholder rewards")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--dpo-lora", default="checkpoints/dpo_qwen3_4b/final_lora")
    parser.add_argument("--data", default="data/dpo_seeds.jsonl")
    parser.add_argument("--proxy-dir", default="checkpoints/vip_proxy_roberta/best")
    parser.add_argument("--output-dir", default="checkpoints/grpo_qwen3_4b")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--max-steps", type=int, default=0)
    args = parser.parse_args()

    import torch
    from datasets import Dataset
    from peft import PeftModel
    from trl import GRPOConfig, GRPOTrainer

    cfg = load_config(args.config)
    grpo_cfg = cfg["training"]["grpo"]
    gen_cfg = cfg["generation"]
    terms = cfg.get("protected_terms", [])
    use_ph = bool(cfg.get("use_placeholder_training", False))

    dpo_lora_dir = resolve_path(args.dpo_lora, PROJECT_ROOT)
    data_path = resolve_path(args.data, PROJECT_ROOT)
    proxy_dir = resolve_path(args.proxy_dir, PROJECT_ROOT)
    out_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    max_steps = args.max_steps if args.max_steps > 0 else int(grpo_cfg["max_steps"])

    t0 = time.perf_counter()
    reset_peak_vram()

    # Load proxy detector on multi-core CPU so it uses 0 GiB GPU VRAM during GRPO rollouts
    cpu_proxy = ProxyDetectorScorer(
        str(proxy_dir),
        device="cpu",
        max_length=int(cfg["training"]["proxy"]["max_length"]),
        stride=int(cfg["training"]["proxy"]["stride"]),
    )
    print(f"[GRPO] Loaded CPU ProxyDetectorScorer from {proxy_dir}")

    max_total_len = int(grpo_cfg["max_prompt_length"]) + int(grpo_cfg["max_completion_length"])
    base_model, tokenizer, backend_used, model_used = load_causal_lm_and_tokenizer(
        model_name=cfg["models"]["base_model"],
        max_seq_length=max_total_len,
        load_in_4bit=True,
        backend=args.backend,
        for_training=True,
        fallback_model=cfg["models"].get("fallback_base_model"),
    )
    tokenizer.padding_side = "left"

    if backend_used != "unsloth":
        base_model = prepare_4bit_model_wddm_safe(base_model)
    else:
        base_model.gradient_checkpointing_enable()

    model = PeftModel.from_pretrained(
        base_model,
        str(dpo_lora_dir),
        is_trainable=True,
        adapter_name="default",
    )
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    target_dtype = torch.bfloat16 if use_bf16 else torch.float16
    for name, param in model.named_parameters():
        if "lora_" in name and param.dtype != target_dtype:
            param.data = param.data.to(target_dtype)

    raw_rows = [json.loads(line) for line in open(data_path, "r", encoding="utf-8") if line.strip()]
    ds_rows: list[dict[str, str]] = []
    for it in raw_rows:
        src = it["source_para"]
        ctx = it.get("context", "")
        work_src, mapping = protect_with_placeholders(src, terms=terms) if use_ph else (src, {})
        prompt_str = format_dpo_prompt(tokenizer, source_para=work_src, context=ctx, use_placeholders=use_ph)
        ds_rows.append(
            {
                "prompt": prompt_str,
                "source_para": src,
                "mapping_json": json.dumps(mapping, ensure_ascii=False),
            }
        )
    train_ds = Dataset.from_list(ds_rows)

    def verifiable_reward_fn(
        prompts: list[Any],
        completions: list[Any],
        source_para: list[str],
        mapping_json: list[str],
        **kwargs,
    ) -> list[float]:
        # Extract completion texts whether TRL passes strings or chat dicts
        comp_texts: list[str] = []
        for c in completions:
            if isinstance(c, list) and c and isinstance(c[0], dict):
                comp_texts.append(str(c[0].get("content", "")).strip())
            elif isinstance(c, dict):
                comp_texts.append(str(c.get("content", "")).strip())
            else:
                comp_texts.append(str(c).strip())

        restored_texts: list[str] = []
        rigid_valid: list[bool] = []
        for raw_out, src, m_json in zip(comp_texts, source_para, mapping_json):
            mapping = json.loads(m_json)
            if use_ph:
                restored, intact = restore_placeholders(raw_out, mapping)
                ok = intact and check_rigid_tokens(src, restored, terms=terms, forbid_hallucinated=True).passed
            else:
                restored = raw_out
                ok = check_rigid_tokens(src, restored, terms=terms, forbid_hallucinated=True).passed
            len_ok = len(restored.strip()) >= max(30, int(len(src.strip()) * 0.45))
            restored_texts.append(restored)
            rigid_valid.append(ok and len_ok)

        # Score intact completions in one CPU RoBERTa batch
        valid_indices = [idx for idx, ok in enumerate(rigid_valid) if ok]
        valid_probs = cpu_proxy.predict_ai_probs([restored_texts[idx] for idx in valid_indices]) if valid_indices else []
        prob_map = {idx: p for idx, p in zip(valid_indices, valid_probs)}

        rewards: list[float] = []
        for idx, (ok, restored, src) in enumerate(zip(rigid_valid, restored_texts, source_para)):
            if not ok:
                rewards.append(-1.0)
                continue
            ai_prob = prob_map[idx]
            cs = compute_cliche_stats(restored)
            bs = compute_burstiness(restored)
            comp_risk = compute_composite_ai_risk(ai_prob, cs["cliche_per_100chars"], bs["burstiness_cv"])
            copy_src = compute_copy_ratio(restored, [src])
            copy_pen = max(0.0, copy_src - 0.50) * 1.2
            r = 1.0 + (1.0 - comp_risk) - copy_pen
            rewards.append(round(float(r), 4))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return rewards

    grpo_params = inspect.signature(GRPOConfig.__init__).parameters
    raw_grpo_kwargs = dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=int(grpo_cfg["per_device_train_batch_size"]),
        steps_per_generation=int(grpo_cfg.get("steps_per_generation", 1)),
        gradient_accumulation_steps=int(grpo_cfg["gradient_accumulation_steps"]),
        num_generations=int(grpo_cfg["num_generations"]),
        max_completion_length=int(grpo_cfg["max_completion_length"]),
        learning_rate=float(grpo_cfg["learning_rate"]),
        beta=float(grpo_cfg["beta"]),
        temperature=float(grpo_cfg["temperature"]),
        top_p=float(gen_cfg["top_p"]),
        repetition_penalty=float(gen_cfg["repetition_penalty"]),
        max_steps=max_steps,
        optim="adamw_bnb_8bit",
        bf16=use_bf16,
        fp16=not use_bf16,
        cast_lm_head_to_fp32=False,
        logging_steps=int(grpo_cfg["logging_steps"]),
        save_steps=int(grpo_cfg["save_steps"]),
        save_total_limit=2,
        dataloader_num_workers=default_num_workers(),
        report_to="none",
        seed=42,
    )
    filtered_grpo = {k: v for k, v in raw_grpo_kwargs.items() if k in grpo_params}
    grpo_args = GRPOConfig(**filtered_grpo)

    trainer_kwargs: dict[str, Any] = dict(
        model=model,
        reward_funcs=verifiable_reward_fn,
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        callbacks=[build_wddm_empty_cache_callback()],
    )
    trainer = GRPOTrainer(**trainer_kwargs)
    if float(grpo_cfg["beta"]) > 0.0 and "ref" not in getattr(model, "peft_config", {}):
        raise RuntimeError("GRPO reference adapter 'ref' was not cloned from DPO policy!")
    print(f"[GRPO] Verified PEFT adapters attached: {list(model.peft_config.keys())}")

    if getattr(model, "is_loaded_in_4bit", False):
        for name, param in model.named_parameters():
            if ".ref." in name and param.dtype != target_dtype:
                param.data = param.data.to(target_dtype)

    train_result = trainer.train()

    final_dir = out_dir / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.set_adapter("default")
    model.save_pretrained(str(final_dir), selected_adapters=["default"])
    nested_dir = final_dir / "default"
    if nested_dir.exists() and (nested_dir / "adapter_config.json").exists():
        import shutil

        for f in nested_dir.iterdir():
            shutil.move(str(f), str(final_dir / f.name))
        nested_dir.rmdir()
    tokenizer.save_pretrained(str(final_dir))

    vram = get_vram_stats()
    elapsed = round(time.perf_counter() - t0, 2)
    reward_hist = [x["reward"] for x in trainer.state.log_history if "reward" in x]
    metrics = {
        "backend": backend_used,
        "base_model": model_used,
        "peft_adapters_used": list(model.peft_config.keys()),
        "train_prompts": len(train_ds),
        "max_steps": max_steps,
        "train_loss": round(float(train_result.training_loss), 4),
        "first_logged_reward": round(float(reward_hist[0]), 4) if reward_hist else None,
        "last_logged_reward": round(float(reward_hist[-1]), 4) if reward_hist else None,
        "elapsed_sec": elapsed,
        "peak_vram_gb": vram["max_allocated_gb"],
        "output_dir": str(final_dir),
    }
    rep_p = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT) / "grpo_train_metrics.json"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GRPO] Done: {json.dumps(metrics, ensure_ascii=False)}")

    del trainer, model, tokenizer, cpu_proxy
    free_gpu_memory()


if __name__ == "__main__":
    main()
