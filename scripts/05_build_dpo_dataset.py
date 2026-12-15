"""Stage 3b: Offline Multi-Objective Filtering & DPO Preference Pair Construction.

V2 upgrades:
- Splits 13-gram CopyRatio into external reference corpus overlap (`copy_13gram_ext_max`, excluding own doc)
  and self-overlap against `source_para` (`copy_13gram_source_max`) to avoid rejecting valid long domain terms.
- Integrates Fast-DetectGPT analytical conditional curvature into anti-reward-hacking composite risk.
- Preserves unified placeholder-space `(prompt, chosen, rejected)` alignment when `use_placeholder_training=true`.
"""

from __future__ import annotations

import argparse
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
    BgeSimilarityScorer,
    BidirectionalNliScorer,
    FluencyPerplexityScorer,
    ProxyDetectorScorer,
    compute_burstiness,
    compute_cliche_stats,
    compute_composite_ai_risk,
    compute_copy_ratio,
    extract_13grams,
    verify_factual_gate,
)
from src.prompts import format_dpo_prompt
from src.runtime import free_gpu_memory, load_config, resolve_path, sanitize_qwen_instruct_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter multi-candidate outputs into factual, calibrated DPO pairs")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--input", default="data/candidates.jsonl")
    parser.add_argument("--output", default="data/dpo_train.jsonl")
    parser.add_argument("--proxy-dir", default="checkpoints/vip_proxy_roberta/best")
    parser.add_argument("--ref-corpus", default="data/reference_corpus.jsonl")
    parser.add_argument("--enable-ppl", action="store_true", help="Enable Qwen-0.5B perplexity + Fast-DetectGPT curvature scoring")
    parser.add_argument("--include-source-rejected", action="store_true", help="Allow AI-styled source as rejected when all valid candidates tie")
    parser.add_argument("--no-placeholders", action="store_true")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    th = cfg["thresholds"]
    terms = cfg.get("protected_terms", [])
    use_ph = bool(cfg.get("use_placeholder_training", False)) and (not args.no_placeholders)

    in_path = resolve_path(args.input, PROJECT_ROOT)
    out_path = resolve_path(args.output, PROJECT_ROOT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    proxy_dir = resolve_path(args.proxy_dir, PROJECT_ROOT)
    ref_path = resolve_path(args.ref_corpus, PROJECT_ROOT)

    items = [json.loads(line) for line in open(in_path, "r", encoding="utf-8") if line.strip()]

    # Build external reference 13-gram lookup keyed by doc id so each item checks against OTHER documents
    ref_docs: list[tuple[str, set[str]]] = []
    if ref_path.exists():
        for line in open(ref_path, "r", encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                ref_docs.append((str(rec.get("id", "")), extract_13grams(rec["text"])))

    # Flatten (item_idx, cand_idx, src_plain, cand_plain, cand_masked)
    flat_pairs: list[tuple[int, int, str, str, str]] = []
    for i, it in enumerate(items):
        src = it["source_para"]
        raw_cands = it.get("candidates", [])
        raw_masked = it.get("masked_candidates", raw_cands)
        if len(raw_masked) != len(raw_cands):
            raw_masked = raw_cands

        seen_cands: set[str] = set()
        for c, mc in zip(raw_cands, raw_masked):
            cs = c.strip()
            mcs = mc.strip()
            if cs and cs not in seen_cands:
                seen_cands.add(cs)
                flat_pairs.append((i, len(seen_cands) - 1, src, cs, mcs))

    if not flat_pairs:
        raise RuntimeError(f"No valid candidates found in {in_path}")

    flat_srcs = [x[2] for x in flat_pairs]
    flat_cands = [x[3] for x in flat_pairs]
    print(f"[DPO-Filter] Scoring {len(flat_pairs)} candidate pairs across {len(items)} items...")

    # 1. CPU Dual CopyRatios: external reference corpus (excluding self id) vs source paragraph
    copy_ext_ratios: list[float] = []
    copy_src_ratios: list[float] = []
    for i, _, src, cand, _ in flat_pairs:
        item_id = str(items[i].get("id", ""))
        cand_grams = extract_13grams(cand)
        if cand_grams and ref_docs:
            ext_matched = set()
            for r_id, r_grams in ref_docs:
                if r_id == item_id:
                    continue
                ext_matched |= (cand_grams & r_grams)
            ext_ratio = round(len(ext_matched) / len(cand_grams), 4)
        else:
            ext_ratio = 0.0
        copy_ext_ratios.append(ext_ratio)
        copy_src_ratios.append(compute_copy_ratio(cand, [src]))

    # 2. GPU BGE Similarity -> free
    bge = BgeSimilarityScorer(cfg["models"]["embedding_model"])
    bge_sims = bge.similarity_batch(flat_srcs, flat_cands)
    del bge
    free_gpu_memory()

    # 3. GPU Bidirectional NLI -> free
    nli = BidirectionalNliScorer(cfg["models"]["nli_model"])
    nli_res = nli.score_batch(
        flat_srcs,
        flat_cands,
        entail_min=float(th["nli_entailment_min"]),
        contra_max=float(th["nli_contradiction_max"]),
    )
    del nli
    free_gpu_memory()

    # 4. GPU VIP Proxy Detector -> free (score candidates + source_para)
    proxy = ProxyDetectorScorer(
        str(proxy_dir),
        max_length=int(cfg["training"]["proxy"]["max_length"]),
        stride=int(cfg["training"]["proxy"]["stride"]),
    )
    cand_ai_probs = proxy.predict_ai_probs(flat_cands)
    src_ai_probs = proxy.predict_ai_probs([it["source_para"] for it in items])
    del proxy
    free_gpu_memory()

    # 5. Optional Fluency PPL + Fast-DetectGPT Analytical Curvature -> free
    ppls: list[float | None] = [None] * len(flat_pairs)
    curvs: list[float | None] = [None] * len(flat_pairs)
    src_curvs: list[float | None] = [None] * len(items)
    if args.enable_ppl:
        ppl_scorer = FluencyPerplexityScorer(cfg["models"]["fluency_lm_model"])
        ppls, curvs = ppl_scorer.score_ppl_and_curvature(flat_cands)
        _, src_curvs = ppl_scorer.score_ppl_and_curvature([it["source_para"] for it in items])
        del ppl_scorer
        free_gpu_memory()

    copy_ext_max = float(th.get("copy_13gram_ext_max", 0.16))
    copy_src_max = float(th.get("copy_13gram_source_max", 0.55))

    # Group scores back per item
    per_item_scored: dict[int, list[dict[str, Any]]] = {i: [] for i in range(len(items))}
    fail_reasons_hist: dict[str, int] = {}

    for k, (i, j, src, cand, masked_cand) in enumerate(flat_pairs):
        passed, reasons, _ = verify_factual_gate(
            source=src,
            candidate=cand,
            bge_sim=bge_sims[k],
            nli_res=nli_res[k],
            copy_ext_ratio=copy_ext_ratios[k],
            copy_src_ratio=copy_src_ratios[k],
            ppl=ppls[k],
            bge_min=float(th["bge_similarity_min"]),
            copy_ext_max=copy_ext_max,
            copy_src_max=copy_src_max,
            ppl_min=float(th["ppl_min"]),
            ppl_max=float(th["ppl_max"]),
            terms=terms,
        )
        for r in reasons:
            r_key = r.split(":")[0]
            fail_reasons_hist[r_key] = fail_reasons_hist.get(r_key, 0) + 1

        c_stat = compute_cliche_stats(cand)
        b_stat = compute_burstiness(cand)
        comp_risk = compute_composite_ai_risk(
            proxy_ai_prob=cand_ai_probs[k],
            cliche_per_100chars=c_stat["cliche_per_100chars"],
            burstiness_cv=b_stat["burstiness_cv"],
            curvature_d=curvs[k],
        )
        per_item_scored[i].append(
            {
                "text": cand,
                "masked_text": masked_cand,
                "passed": passed,
                "reasons": reasons,
                "proxy_prob": cand_ai_probs[k],
                "curvature_d": curvs[k],
                "composite_risk": comp_risk,
                "bge_sim": round(bge_sims[k], 4),
                "nli_entail": nli_res[k].bidirectional_entail,
                "copy_ext_ratio": copy_ext_ratios[k],
                "copy_src_ratio": copy_src_ratios[k],
            }
        )

    try:
        tok = sanitize_qwen_instruct_tokenizer(
            AutoTokenizer.from_pretrained(cfg["models"]["base_model"]),
            cfg["models"]["base_model"],
        )
    except Exception:
        fb_name = cfg["models"]["fallback_base_model"]
        tok = sanitize_qwen_instruct_tokenizer(AutoTokenizer.from_pretrained(fb_name), fb_name)

    margin_min = float(th["dpo_margin_min"])
    written = 0
    skipped_no_valid = 0
    skipped_low_margin = 0

    with open(out_path, "w", encoding="utf-8") as fout:
        for i, it in enumerate(items):
            scored = per_item_scored[i]
            valid = [x for x in scored if x["passed"]]
            if not valid:
                skipped_no_valid += 1
                continue

            valid.sort(key=lambda x: x["composite_risk"])
            chosen = valid[0]

            all_desc = sorted(scored, key=lambda x: x["composite_risk"], reverse=True)
            rejected = all_desc[0]

            use_item_ph = use_ph and bool(it.get("masked_source_para"))
            prompt_src = it["masked_source_para"] if use_item_ph else it["source_para"]

            if rejected["composite_risk"] - chosen["composite_risk"] < margin_min:
                if args.include_source_rejected:
                    src_c = compute_cliche_stats(it["source_para"])
                    src_b = compute_burstiness(it["source_para"])
                    src_risk = compute_composite_ai_risk(
                        src_ai_probs[i],
                        src_c["cliche_per_100chars"],
                        src_b["burstiness_cv"],
                        curvature_d=src_curvs[i],
                    )
                    if src_risk - chosen["composite_risk"] >= margin_min:
                        rejected = {
                            "text": it["source_para"],
                            "masked_text": prompt_src,
                            "composite_risk": src_risk,
                            "proxy_prob": src_ai_probs[i],
                        }
                    else:
                        skipped_low_margin += 1
                        continue
                else:
                    skipped_low_margin += 1
                    continue

            prompt_str = format_dpo_prompt(
                tok,
                source_para=prompt_src,
                context=it.get("context", ""),
                use_placeholders=use_item_ph,
            )
            row = {
                "id": it.get("id", f"dpo_{i}"),
                "prompt": prompt_str,
                "chosen": chosen["masked_text"] if use_item_ph else chosen["text"],
                "rejected": rejected["masked_text"] if use_item_ph else rejected["text"],
                "chosen_plain": chosen["text"],
                "rejected_plain": rejected["text"],
                "chosen_risk": chosen["composite_risk"],
                "rejected_risk": rejected["composite_risk"],
                "chosen_bge": chosen["bge_sim"],
                "chosen_nli": chosen["nli_entail"],
                "chosen_curv": chosen.get("curvature_d"),
            }
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_items": len(items),
        "total_candidates": len(flat_pairs),
        "written_dpo_pairs": written,
        "skipped_no_valid": skipped_no_valid,
        "skipped_low_margin": skipped_low_margin,
        "use_placeholder_training": use_ph,
        "enable_ppl_curvature": bool(args.enable_ppl),
        "gate_failure_counts": fail_reasons_hist,
    }
    rep_p = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT) / "dpo_filter_summary.json"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DPO-Filter] Done: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
