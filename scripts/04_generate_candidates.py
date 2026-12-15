"""Stage 3a: Generate multi-candidate rewrites from SFT model (missing script in original doc).

Supports:
- Native HF 4-bit + SDPA (`use_cache=True`), Unsloth `for_inference`, or OpenAI-compatible vLLM endpoint.
- Placeholder-space generation (`use_placeholder_training=true`): masks rigid tokens before generation,
  restores placeholders afterward, and records both restored plaintext and intact masked candidates.
- Multi-temperature batched `num_return_sequences` generation for diversity & throughput.
- Line-by-line checkpoint/resume so long runs survive interruption cleanly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.placeholder_guard import protect_with_placeholders, restore_placeholders
from src.prompts import build_messages
from src.runtime import (
    free_gpu_memory,
    get_vram_stats,
    load_causal_lm_and_tokenizer,
    load_config,
    reset_peak_vram,
    resolve_path,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate N rewrite candidates per seed paragraph for DPO filtering")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--input", default="data/dpo_seeds.jsonl")
    parser.add_argument("--output", default="data/candidates.jsonl")
    parser.add_argument("--adapter-dir", default="checkpoints/sft_qwen3_4b/final_lora")
    parser.add_argument("--num-candidates", type=int, default=0)
    parser.add_argument("--no-placeholders", action="store_true", help="Disable placeholder masking even if enabled in config")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--vllm-url", default=None, help="Optional OpenAI-compatible vLLM base URL")
    parser.add_argument("--vllm-model", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    gen_cfg = cfg["generation"]
    terms = cfg.get("protected_terms", [])
    use_ph = bool(cfg.get("use_placeholder_training", False)) and (not args.no_placeholders)

    in_path = resolve_path(args.input, PROJECT_ROOT)
    out_path = resolve_path(args.output, PROJECT_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    num_cands = args.num_candidates if args.num_candidates > 0 else int(gen_cfg["num_candidates"])

    items = [json.loads(line) for line in open(in_path, "r", encoding="utf-8") if line.strip()]

    done_ids: set[str] = set()
    if out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    done_ids.add(str(rec.get("id", "")))
        if done_ids:
            print(f"[Candidates] Resuming: skipping {len(done_ids)} already generated items.")

    pending = [it for it in items if str(it.get("id", "")) not in done_ids]
    if not pending:
        print("[Candidates] Nothing pending to generate.")
        return

    t0 = time.perf_counter()
    reset_peak_vram()

    if args.vllm_url:
        import urllib.request

        vllm_endpoint = args.vllm_url.rstrip("/") + "/chat/completions"
        model_id = args.vllm_model or cfg["models"]["base_model"]

        with open(out_path, "a", encoding="utf-8") as fout:
            for idx, item in enumerate(pending):
                src = item["source_para"]
                ctx = item.get("context", "")
                work_src, mapping = protect_with_placeholders(src, terms=terms) if use_ph else (src, {})
                msgs = build_messages(source_para=work_src, target_para=None, context=ctx, use_placeholders=use_ph)
                cands: list[str] = []
                masked_cands: list[str] = []
                for temp in [0.7, 0.95][: max(1, (num_cands + 1) // 2)]:
                    payload = json.dumps(
                        {
                            "model": model_id,
                            "messages": msgs,
                            "n": max(1, num_cands // 2),
                            "temperature": temp,
                            "top_p": float(gen_cfg["top_p"]),
                            "max_tokens": int(gen_cfg["max_new_tokens"]),
                        }
                    ).encode("utf-8")
                    req = urllib.request.Request(vllm_endpoint, data=payload, headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    for ch in data.get("choices", []):
                        txt = ch["message"]["content"].strip()
                        if not txt:
                            continue
                        if use_ph:
                            restored, intact = restore_placeholders(txt, mapping)
                            if intact:
                                cands.append(restored)
                                masked_cands.append(txt)
                        else:
                            cands.append(txt)
                            masked_cands.append(txt)
                out_row = {
                    "id": item.get("id", f"seed_{idx}"),
                    "source_para": src,
                    "masked_source_para": work_src,
                    "placeholder_mapping": mapping,
                    "context": ctx,
                    "human_ref": item.get("human_ref", ""),
                    "candidates": cands[:num_cands],
                    "masked_candidates": masked_cands[:num_cands],
                }
                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
                fout.flush()
        print(f"[Candidates] vLLM generated {len(pending)} items in {round(time.perf_counter() - t0, 2)}s")
        return

    # Local 4-bit model + SFT LoRA adapter
    import torch
    from peft import PeftModel

    model, tokenizer, used_backend, used_model = load_causal_lm_and_tokenizer(
        model_name=cfg["models"]["base_model"],
        max_seq_length=cfg["training"]["sft"]["max_seq_length"],
        load_in_4bit=True,
        backend=args.backend,
        for_training=False,
        fallback_model=cfg["models"].get("fallback_base_model"),
    )

    if args.adapter_dir and args.adapter_dir.lower() != "none":
        adapter_path = resolve_path(args.adapter_dir, PROJECT_ROOT)
        if used_backend == "unsloth":
            from unsloth import FastLanguageModel

            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
            FastLanguageModel.for_inference(model)
        else:
            model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=False)
            model.eval()
        print(f"[Candidates] Attached adapter {adapter_path} on {used_model} ({used_backend}), use_placeholders={use_ph}")

    tokenizer.padding_side = "left"
    n_low = max(1, num_cands // 2)
    n_high = max(1, num_cands - n_low)
    temp_schedule = [(0.68, n_low), (0.95, n_high)] if num_cands > 1 else [(0.75, 1)]
    batch_size = 2

    total_intact = 0
    total_raw = 0

    with open(out_path, "a", encoding="utf-8") as fout:
        for st in range(0, len(pending), batch_size):
            batch_items = pending[st : st + batch_size]
            work_srcs: list[str] = []
            mappings: list[dict[str, str]] = []
            prompts: list[str] = []

            for it in batch_items:
                src = it["source_para"]
                work_src, mapping = protect_with_placeholders(src, terms=terms) if use_ph else (src, {})
                work_srcs.append(work_src)
                mappings.append(mapping)
                prompts.append(
                    tokenizer.apply_chat_template(
                        build_messages(
                            source_para=work_src,
                            target_para=None,
                            context=it.get("context", ""),
                            use_placeholders=use_ph,
                        ),
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )

            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
            p_len = enc["input_ids"].shape[1]

            per_item_cands: list[list[str]] = [[] for _ in batch_items]
            per_item_masked: list[list[str]] = [[] for _ in batch_items]

            for temp, n_ret in temp_schedule:
                with torch.no_grad():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=int(gen_cfg["max_new_tokens"]),
                        do_sample=True,
                        temperature=temp,
                        top_p=float(gen_cfg["top_p"]),
                        repetition_penalty=float(gen_cfg["repetition_penalty"]),
                        num_return_sequences=n_ret,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                for b_idx in range(len(batch_items)):
                    chunk = gen_ids[b_idx * n_ret : (b_idx + 1) * n_ret]
                    mapping = mappings[b_idx]
                    for seq in chunk:
                        txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True).strip()
                        if not txt:
                            continue
                        total_raw += 1
                        if use_ph:
                            restored, intact = restore_placeholders(txt, mapping)
                            if intact:
                                total_intact += 1
                                per_item_cands[b_idx].append(restored)
                                per_item_masked[b_idx].append(txt)
                        else:
                            total_intact += 1
                            per_item_cands[b_idx].append(txt)
                            per_item_masked[b_idx].append(txt)

            for offset, (item, work_src, mapping, cands, mcands) in enumerate(
                zip(batch_items, work_srcs, mappings, per_item_cands, per_item_masked)
            ):
                out_row = {
                    "id": item.get("id", f"seed_{st + offset}"),
                    "source_para": item["source_para"],
                    "masked_source_para": work_src,
                    "placeholder_mapping": mapping,
                    "context": item.get("context", ""),
                    "human_ref": item.get("human_ref", ""),
                    "candidates": cands,
                    "masked_candidates": mcands,
                }
                fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            fout.flush()
            del enc, gen_ids
            free_gpu_memory()
            done = min(st + batch_size, len(pending))
            if done % 8 == 0 or done == len(pending):
                print(f"[Candidates] Generated {done}/{len(pending)} (intact={total_intact}/{total_raw})", flush=True)

    elapsed = round(time.perf_counter() - t0, 2)
    vram = get_vram_stats()
    del model, tokenizer
    free_gpu_memory()
    print(f"[Candidates] Done in {elapsed}s | intact={total_intact}/{total_raw} | peak_vram={vram['max_allocated_gb']} GiB -> {out_path}")


if __name__ == "__main__":
    main()
