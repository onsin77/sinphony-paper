"""Production Inference CLI with Best-of-N Sampling, Placeholder Guard, & Safe Fallback.

Never silently corrupts paper data: if all N generated candidates violate rigid numbers/citations
or (optional) NLI factual checks, emits an explicit warning and preserves the source paragraph.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.metrics import (
    BgeSimilarityScorer,
    BidirectionalNliScorer,
    compute_burstiness,
    compute_cliche_stats,
    compute_composite_ai_risk,
)
from src.placeholder_guard import check_rigid_tokens, protect_with_placeholders, restore_placeholders
from src.prompts import build_messages
from src.runtime import (
    free_gpu_memory,
    load_causal_lm_and_tokenizer,
    load_config,
    resolve_path,
)


def resolve_best_adapter(cfg: dict, requested_adapter: str | None) -> Path | None:
    if requested_adapter and requested_adapter != "auto":
        return resolve_path(requested_adapter, PROJECT_ROOT)
    candidates = [
        "checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora",
        "checkpoints/dpo_qwen3_4b_v5_clean/final_lora",
        "checkpoints/dpo_qwen3_4b_v3/final_lora",
        "checkpoints/grpo_qwen3_4b/final_lora",
        "checkpoints/dpo_qwen3_4b/final_lora",
        "checkpoints/sft_qwen3_4b/final_lora",
        "checkpoints/dpo_qwen3b/final_lora",
    ]
    for rel in candidates:
        p = resolve_path(rel, PROJECT_ROOT)
        if p.exists():
            return p
    return None


def rewrite_paragraphs(
    paragraphs: list[str],
    cfg: dict,
    adapter_dir: Path | None,
    backend: str = "auto",
    best_of_n: int = 4,
    protect_placeholders: bool | None = None,
    strict_nli: bool = False,
    contexts: list[str] | None = None,
) -> list[dict]:
    import torch
    from peft import PeftModel

    terms = cfg.get("protected_terms", [])
    use_ph = bool(cfg.get("use_placeholder_training", False)) if protect_placeholders is None else protect_placeholders

    model, tokenizer, used_backend, used_model = load_causal_lm_and_tokenizer(
        model_name=cfg["models"]["base_model"],
        max_seq_length=int(cfg["training"]["sft"]["max_seq_length"]),
        load_in_4bit=True,
        backend=backend,
        for_training=False,
        fallback_model=cfg["models"].get("fallback_base_model"),
    )
    if adapter_dir and adapter_dir.exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        model.eval()
        print(f"[Infer] Loaded adapter {adapter_dir} on {used_model} ({used_backend}), placeholders={use_ph}")

    raw_candidates_per_para: list[list[str]] = []
    prev_ctx = ""
    for idx, para in enumerate(paragraphs):
        ctx = contexts[idx] if (contexts is not None and idx < len(contexts)) else prev_ctx
        work_para = para
        mapping: dict[str, str] = {}
        if use_ph:
            work_para, mapping = protect_with_placeholders(para, terms=terms)

        msgs = build_messages(source_para=work_para, target_para=None, context=ctx, use_placeholders=use_ph)
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tokenizer(prompt, return_tensors="pt").to(model.device)
        p_len = enc["input_ids"].shape[1]

        cands: list[str] = []
        remaining = max(1, best_of_n)
        while remaining > 0:
            chunk_n = min(2, remaining)
            with torch.no_grad():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.92,
                    repetition_penalty=float(cfg["generation"]["repetition_penalty"]),
                    num_return_sequences=chunk_n,
                    pad_token_id=tokenizer.pad_token_id,
                )
            for seq in gen_ids:
                txt = tokenizer.decode(seq[p_len:], skip_special_tokens=True).strip()
                if use_ph:
                    restored, intact = restore_placeholders(txt, mapping)
                    if intact:
                        cands.append(restored)
                elif txt:
                    cands.append(txt)
            del gen_ids
            remaining -= chunk_n

        del enc
        free_gpu_memory()
        raw_candidates_per_para.append(cands)
        prev_ctx = para[-120:]

    del model, tokenizer
    free_gpu_memory()

    bge = BgeSimilarityScorer(cfg["models"]["embedding_model"]) if strict_nli else None
    nli = BidirectionalNliScorer(cfg["models"]["nli_model"]) if strict_nli else None

    results: list[dict] = []
    for src, cands in zip(paragraphs, raw_candidates_per_para):
        valid = [c for c in cands if check_rigid_tokens(src, c, terms=terms, forbid_hallucinated=True).passed]
        bge_map: dict[str, float] = {}
        nli_map: dict[str, tuple[float, float]] = {}

        if strict_nli and valid:
            sims = bge.similarity_batch([src] * len(valid), valid)
            nli_res = nli.score_batch(
                [src] * len(valid),
                valid,
                entail_min=float(cfg["thresholds"]["nli_entailment_min"]),
                contra_max=float(cfg["thresholds"]["nli_contradiction_max"]),
            )
            filtered: list[str] = []
            for c, s, nr in zip(valid, sims, nli_res):
                bge_map[c] = round(s, 4)
                nli_map[c] = (nr.bidirectional_entail, nr.max_contradiction)
                if s >= float(cfg["thresholds"]["bge_similarity_min"]) and nr.passed:
                    filtered.append(c)
            valid = filtered

        if valid:
            ranked = sorted(
                valid,
                key=lambda c: compute_composite_ai_risk(
                    0.5,
                    compute_cliche_stats(c)["cliche_per_100chars"],
                    compute_burstiness(c)["burstiness_cv"],
                ),
            )
            best_txt = ranked[0]
            results.append(
                {
                    "source": src,
                    "rewritten": best_txt,
                    "fallback": False,
                    "valid_count": len(valid),
                    "bge_sim": bge_map.get(best_txt),
                    "nli_entail": nli_map.get(best_txt, (None, None))[0],
                    "nli_contra": nli_map.get(best_txt, (None, None))[1],
                }
            )
        else:
            results.append(
                {
                    "source": src,
                    "rewritten": src,
                    "fallback": True,
                    "valid_count": 0,
                    "bge_sim": None,
                    "nli_entail": None,
                    "nli_contra": None,
                }
            )

    if bge is not None:
        del bge
    if nli is not None:
        del nli
    free_gpu_memory()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Safe academic paragraph rewriter CLI")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--adapter-dir", default="auto", help="Adapter directory or 'auto' (prefers GRPO->DPO->SFT)")
    parser.add_argument("--text", default=None, help="Single paragraph text to rewrite")
    parser.add_argument("--input-file", default=None, help="Optional .txt/.md/.docx input file")
    parser.add_argument("--output-file", default=None, help="Optional output .txt path")
    parser.add_argument("--best-of-n", type=int, default=4)
    parser.add_argument("--protect-placeholders", action="store_true", default=None)
    parser.add_argument("--no-placeholders", action="store_true")
    parser.add_argument("--strict-nli", action="store_true")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    args = parser.parse_args()

    cfg = load_config(args.config)
    adapter_path = resolve_best_adapter(cfg, args.adapter_dir)
    ph_flag = False if args.no_placeholders else args.protect_placeholders

    if args.text:
        paras = [args.text.strip()]
    elif args.input_file:
        in_p = Path(args.input_file)
        if in_p.suffix.lower() == ".docx":
            from docx import Document

            doc = Document(str(in_p))
            paras = [p.text.strip() for p in doc.paragraphs if len(p.text.strip()) >= 30]
        else:
            paras = [p.strip() for p in in_p.read_text(encoding="utf-8").split("\n\n") if len(p.strip()) >= 30]
    else:
        raise ValueError("Specify either --text or --input-file")

    res = rewrite_paragraphs(
        paragraphs=paras,
        cfg=cfg,
        adapter_dir=adapter_path,
        backend=args.backend,
        best_of_n=args.best_of_n,
        protect_placeholders=ph_flag,
        strict_nli=args.strict_nli,
    )

    out_lines = []
    for i, r in enumerate(res):
        flag = "[FALLBACK-ORIGINAL]" if r["fallback"] else f"[OK valid={r['valid_count']}]"
        print(f"--- Paragraph {i + 1} {flag} ---")
        print(r["rewritten"])
        out_lines.append(r["rewritten"])

    if args.output_file:
        Path(args.output_file).write_text("\n\n".join(out_lines), encoding="utf-8")
        print(f"[Infer] Saved output to {args.output_file}")


if __name__ == "__main__":
    main()
