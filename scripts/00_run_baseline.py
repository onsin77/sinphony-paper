"""Stage 0: Rule + Base-Model Zero-Shot Baseline on fixed benchmark_test.jsonl.

Provides the mandatory reference bar (Review 3.1): if trained SFT/DPO models cannot
beat this baseline across AIGC risk, copy ratio, and factual fidelity, training isn't justified.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.placeholder_guard import check_rigid_tokens
from src.prompts import build_messages
from src.runtime import (
    free_gpu_memory,
    get_vram_stats,
    load_causal_lm_and_tokenizer,
    load_config,
    reset_peak_vram,
    resolve_path,
)

# Rule-based cliché de-templating patterns for Stage 0 baseline
_RULE_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"综上所述[，,、]?\s*"), ""),
    (re.compile(r"总而言之[，,、]?\s*"), ""),
    (re.compile(r"值得注意的是[，,、]?\s*"), ""),
    (re.compile(r"需要指出的是[，,、]?\s*"), ""),
    (re.compile(r"由此可见[，,、]?\s*"), "据此可知，"),
    (re.compile(r"具体而言[，,、]?\s*"), ""),
    (re.compile(r"不仅如此[，,、]?\s*"), "此外，"),
    (re.compile(r"显而易见[，,、]?\s*"), ""),
    (re.compile(r"毫无疑问[，,、]?\s*"), ""),
    (re.compile(r"毋庸置疑[，,、]?\s*"), ""),
    (re.compile(r"与此同时[，,、]?\s*"), "同时，"),
    (re.compile(r"在此基础上[，,、]?\s*"), "进一步，"),
    (re.compile(r"呈现出([^。！？；，]+?)的显著趋势"), r"呈现\1趋势"),
    (re.compile(r"扮演着至关重要的角色"), "起关键作用"),
    (re.compile(r"发挥着重要作用"), "起重要作用"),
]


def rule_clean_text(text: str) -> str:
    out = text.strip()
    for pat, repl in _RULE_REPLACEMENTS:
        out = pat.sub(repl, out)
    # Clean accidental leading punctuation or double commas after removal
    out = re.sub(r"^[，,、；;]+", "", out)
    out = re.sub(r"([。！？；])[，,、]+", r"\1", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 0 baseline rewriter on benchmark_test.jsonl")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--input", default="data/benchmark_test.jsonl")
    parser.add_argument("--output", default="data/baseline_outputs.jsonl")
    parser.add_argument("--rule-only", action="store_true", help="Skip base LLM generation and run rule baseline only")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    in_path = resolve_path(args.input, PROJECT_ROOT)
    out_path = resolve_path(args.output, PROJECT_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    terms = cfg.get("protected_terms", [])

    items = []
    with open(in_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))
    if args.max_samples > 0:
        items = items[: args.max_samples]

    t0 = time.perf_counter()
    reset_peak_vram()

    model = tokenizer = None
    if not args.rule_only:
        model, tokenizer, backend_used, model_used = load_causal_lm_and_tokenizer(
            model_name=cfg["models"]["base_model"],
            max_seq_length=cfg["training"]["sft"]["max_seq_length"],
            load_in_4bit=True,
            backend=args.backend,
            for_training=False,
            fallback_model=cfg["models"].get("fallback_base_model"),
        )
        print(f"[Baseline] Loaded {model_used} via backend={backend_used}")

    import torch

    fallback_count = 0
    guard_pass_count = 0

    with open(out_path, "w", encoding="utf-8") as fout:
        for idx, item in enumerate(items):
            src = item["source_para"]
            ctx = item.get("context", "")
            cand_out = ""
            used_fallback = False

            if args.rule_only:
                cand_out = rule_clean_text(src)
                guard_res = check_rigid_tokens(src, cand_out, terms=terms)
                if not guard_res.passed:
                    cand_out = src
                    used_fallback = True
            else:
                messages = build_messages(source_para=src, target_para=None, context=ctx)
                prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
                prompt_len = inputs["input_ids"].shape[1]

                best_cand = None
                for temp in (0.6, 0.8):
                    with torch.no_grad():
                        gen_ids = model.generate(
                            **inputs,
                            max_new_tokens=cfg["generation"]["max_new_tokens"],
                            do_sample=True,
                            temperature=temp,
                            top_p=0.9,
                            repetition_penalty=1.08,
                            pad_token_id=tokenizer.pad_token_id,
                        )
                    gen_text = tokenizer.decode(gen_ids[0][prompt_len:], skip_special_tokens=True).strip()
                    gen_text = rule_clean_text(gen_text)
                    guard_res = check_rigid_tokens(src, gen_text, terms=terms)
                    if guard_res.passed and len(gen_text) >= max(30, int(len(src) * 0.45)):
                        best_cand = gen_text
                        break

                if best_cand is not None:
                    cand_out = best_cand
                    guard_pass_count += 1
                else:
                    cand_out = rule_clean_text(src)
                    if not check_rigid_tokens(src, cand_out, terms=terms).passed:
                        cand_out = src
                    used_fallback = True
                    fallback_count += 1

            record = {
                "id": item.get("id", f"bench_{idx}"),
                "source_para": src,
                "context": ctx,
                "human_ref": item.get("human_ref", ""),
                "baseline_output": cand_out,
                "used_fallback": used_fallback,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            if (idx + 1) % 10 == 0 or (idx + 1) == len(items):
                print(f"[Baseline] Processed {idx + 1}/{len(items)}")

    elapsed = round(time.perf_counter() - t0, 2)
    vram = get_vram_stats()
    del model, tokenizer
    free_gpu_memory()
    print(
        f"[Baseline] Done in {elapsed}s | guard_pass={guard_pass_count}/{len(items)} "
        f"| fallbacks={fallback_count} | peak_vram={vram['max_allocated_gb']} GiB -> {out_path}"
    )


if __name__ == "__main__":
    main()
