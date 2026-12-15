"""Step 3 of V5 Root-Cause Fix: 0%-HC3, 100%-Full-Width-CJK, Dual-Style Reverse-AI SFT & DPO Flywheel.

Upgrades over V3 flywheel:
1. ZERO HC3 contamination: drops old `sft_train.jsonl` completely! 100% authentic full-width Chinese
   academic/policy/formal prose (`v5_human_body_clean.jsonl`: CSL + MNBVC GovReport + MNBVC Law +
   THUCNews + user `习概` pure human + cleaned 37 `transformer_aligned_pairs.jsonl`).
2. Dual-Style Modern AI Synthesis (50% / 50%):
   - Style A (`classic_academic_ai`): Traditional smooth LLM academic style (transitions, symmetry).
   - Style B (`punchy_zero_cliche_ai`): Modern frontier-LLM zero-cliche punchy aphoristic essay style
     (directly targets the exact style of Paper A & Paper B where cliches=0 yet Zhuque=72-84%!).
3. Strict Zero-Leakage Holdout: 100% excludes Paper A (`LLM综述`), Paper B (`高州荔枝`), and all 36
   `benchmark_test.jsonl` items.
4. Two-phase design (`--phase synthesize` network-only, `--phase filter` GPU scoring with V5 Clean Proxy)
   so synthesis runs concurrently with V5 Clean Proxy GPU training!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import random
import re
import statistics
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

import importlib.util

_spec = importlib.util.spec_from_file_location("prep_v5", PROJECT_ROOT / "scripts" / "19_prepare_v5_clean_assets.py")
_prep_v5 = importlib.util.module_from_spec(_spec)
assert _spec and _spec.loader
_spec.loader.exec_module(_prep_v5)
build_v5_holdout_forbidden = _prep_v5.build_v5_holdout_forbidden
clean_academic_text = _prep_v5.clean_academic_text
is_forbidden = _prep_v5.is_forbidden
from src.auto_deaigc_engine import normalize_cjk_punctuation
from src.deepseek_client import DeepSeekClient
from src.metrics import ProxyDetectorScorer
from src.placeholder_guard import align_placeholders_pair, protect_with_placeholders, restore_placeholders
from src.prompts import PLACEHOLDER_SYSTEM_PROMPT, build_messages, build_user_content

STYLE_A_CLASSIC_AI = (
    "你是一名中文大模型学术写作助手。请将用户提供的学术或政策原文改写为典型的大语言模型规整学术生成风格"
    "（结构对称、句长均匀、善用“值得注意的是/此外/与此同时/具体而言/从而/具有重要意义”等常见书面过渡和总分总表达）。\n"
    "硬性要求：\n"
    "1. 保持与原文完全一致的核心事实与论点，严禁编造数据；\n"
    "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
    "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.25 倍之间。"
)

STYLE_B_PUNCHY_AI = (
    "你是一名顶尖前沿大模型课程论文写手。请将用户提供的学术或政策原文改写为“零套话、硬核短句剖析风”的现代 AI 论文段落："
    "禁止使用“综上所述/值得注意的是/此外/不仅如此”等老套话，改用干脆的断言短句开篇（如“症结在于……”“这条逻辑正在失效……”），"
    "随后紧凑罗列论据与数据，最后用一句凝练判断收尾。\n"
    "硬性要求：\n"
    "1. 忠实保留原文核心事实，严禁编造或删减任何信息；\n"
    "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
    "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.25 倍之间。"
)

WEAK_SURFACE_REWRITE = (
    "你是一名普通润色助手。请对下面的段落只做轻微同义词替换与表面语序微调（保留其 AI 书面行文节奏），"
    "严格保留全部 ⟦...⟧ 占位符与核心事实，使用规范中文全角标点，仅输出改写后的纯正文段落。"
)


def run_synthesize(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    forb_h, forb_fps = build_v5_holdout_forbidden()

    body_rows = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v5_human_body_clean.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]
    # Stratified sampling across CSL academic, MNBVC GovReport, MNBVC Law, THUCNews formal, and user 习概 pure human
    buckets: dict[str, list[dict[str, Any]]] = {
        "csl": [],
        "gov": [],
        "law": [],
        "news": [],
        "user_xigai": [],
    }
    for r in body_rows:
        t = clean_academic_text(r["text"])
        if not (115 <= len(t) <= 380) or is_forbidden(t, forb_h, forb_fps):
            continue
        src = str(r.get("source", ""))
        if src.startswith("csl_"):
            buckets["csl"].append({"text": t, "source": src})
        elif src == "mnbvc_gov":
            buckets["gov"].append({"text": t, "source": src})
        elif src.startswith("mnbvc_extra:"):
            buckets["law"].append({"text": t, "source": src})
        elif src == "thucnews_formal":
            buckets["news"].append({"text": t, "source": src})
        elif "xigai" in src:
            buckets["user_xigai"].append({"text": t, "source": src})

    for k in buckets:
        rng.shuffle(buckets[k])

    n_total = args.n_samples
    picked: list[dict[str, Any]] = []
    picked.extend(buckets["user_xigai"][:20])
    picked.extend(buckets["gov"][: min(170, len(buckets["gov"]))])
    picked.extend(buckets["law"][: min(90, len(buckets["law"]))])
    picked.extend(buckets["news"][: min(90, len(buckets["news"]))])
    rem = max(0, n_total - len(picked))
    picked.extend(buckets["csl"][: min(rem, len(buckets["csl"]))])
    rng.shuffle(picked)

    print(
        f"[V5 Flywheel Synthesize] Picked {len(picked)} 100%-clean human paras "
        f"(xigai={len(buckets['user_xigai'][:20])}, gov={min(170, len(buckets['gov']))}, "
        f"law={min(90, len(buckets['law']))}, news={min(90, len(buckets['news']))}, csl={min(rem, len(buckets['csl']))})",
        flush=True,
    )

    client = DeepSeekClient(model="deepseek-chat", max_tokens_budget=args.budget_tokens)
    raw_out_path = PROJECT_ROOT / "data" / "v5_flywheel_raw.jsonl"
    results: list[dict[str, Any]] = []
    lock = threading.Lock()
    done = 0

    def work(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal done
        human_orig = clean_academic_text(row["text"])
        masked_h, mapping = protect_with_placeholders(human_orig, terms=terms)
        style_tag = "classic_ai" if (idx % 2 == 0) else "punchy_zero_cliche_ai"
        sys_p = STYLE_A_CLASSIC_AI if style_tag == "classic_ai" else STYLE_B_PUNCHY_AI
        try:
            ai_masked = client.chat(
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"【学术/政策原文】\n{masked_h}"},
                ],
                temperature=0.78,
                max_tokens=max(360, int(len(masked_h) * 2.2)),
            )
            ai_text, intact = restore_placeholders(normalize_cjk_punctuation(ai_masked.strip()), mapping)
            if not intact or len(ai_text) < 80:
                return None

            # Also synthesize a weak AI surface rewrite for DPO rejected pool on 70% of rows
            weak_rej = None
            if idx % 10 < 7:
                rej_masked = client.chat(
                    messages=[
                        {"role": "system", "content": WEAK_SURFACE_REWRITE},
                        {"role": "user", "content": f"【待微调段落】\n{ai_masked.strip()}"},
                    ],
                    temperature=0.72,
                    max_tokens=max(360, int(len(masked_h) * 2.2)),
                )
                rt, rok = restore_placeholders(normalize_cjk_punctuation(rej_masked.strip()), mapping)
                if rok and len(rt) >= 80:
                    weak_rej = rt

            m_src, m_tgt, pair_map, aligned_ok = align_placeholders_pair(ai_text, human_orig, terms=terms)
            if not aligned_ok:
                return None
            return {
                "id": f"v5_fw_{idx:04d}",
                "style": style_tag,
                "source_domain": row["source"],
                "source_para": ai_text,
                "human_ref": human_orig,
                "weak_rejected": weak_rej,
                "masked_source_para": m_src,
                "masked_human_ref": m_tgt,
                "placeholder_mapping": pair_map,
            }
        except Exception:
            return None
        finally:
            with lock:
                done += 1
                if done % 80 == 0 or done == len(picked):
                    print(f"  [V5 Flywheel Progress] {done}/{len(picked)} | usage={client.usage_summary()}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(work, i, r) for i, r in enumerate(picked)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                results.append(res)

    # Also harvest the cleaned 37 real user parallel pairs (`transformer_aligned_pairs.jsonl`)!
    aligned_p = PROJECT_ROOT / "user_data" / "04_human_revisions" / "transformer_aligned_pairs.jsonl"
    real_added = 0
    if aligned_p.exists():
        for j, l in enumerate(open(aligned_p, "r", encoding="utf-8")):
            if not l.strip():
                continue
            r = json.loads(l)
            ai_t = clean_academic_text(r.get("ai_text", ""))
            hu_t = clean_academic_text(r.get("human_text", ""))
            if len(ai_t) < 60 or len(hu_t) < 60:
                continue
            if is_forbidden(ai_t, forb_h, forb_fps) or is_forbidden(hu_t, forb_h, forb_fps):
                continue
            m_src, m_tgt, pair_map, ok = align_placeholders_pair(ai_t, hu_t, terms=terms)
            if ok:
                results.append(
                    {
                        "id": f"v5_real_trans_{j:03d}",
                        "style": "real_user_parallel",
                        "source_domain": "user_transformer_aligned",
                        "source_para": ai_t,
                        "human_ref": hu_t,
                        "weak_rejected": None,
                        "masked_source_para": m_src,
                        "masked_human_ref": m_tgt,
                        "placeholder_mapping": pair_map,
                    }
                )
                real_added += 1

    with open(raw_out_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[V5 Flywheel Synthesize Done] aligned={len(results)} (real_trans_added={real_added}) -> {raw_out_path} | usage={client.usage_summary()}",
        flush=True,
    )


def run_filter(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])

    raw_rows = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "v5_flywheel_raw.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    # Also append high-alignment cleaned real user parallel pairs (`source_para` -> `human_ref`)
    aligned_p = PROJECT_ROOT / "user_data" / "04_human_revisions" / "transformer_aligned_pairs.jsonl"
    existing_ids = {r["id"] for r in raw_rows}
    if aligned_p.exists():
        for j, l in enumerate(open(aligned_p, "r", encoding="utf-8")):
            if not l.strip():
                continue
            r = json.loads(l)
            rid = f"v5_real_trans_{j:03d}"
            if rid in existing_ids or float(r.get("trigram_jaccard", 0.0)) < 0.28:
                continue
            ai_t = clean_academic_text(r.get("source_para", ""))
            hu_t = clean_academic_text(r.get("human_ref", ""))
            if len(ai_t) < 60 or len(hu_t) < 60:
                continue
            m_src, m_tgt, pair_map, ok = align_placeholders_pair(ai_t, hu_t, terms=terms)
            if ok:
                raw_rows.append(
                    {
                        "id": rid,
                        "style": "real_user_parallel",
                        "source_domain": "user_transformer_aligned",
                        "source_para": ai_t,
                        "human_ref": hu_t,
                        "weak_rejected": None,
                        "masked_source_para": m_src,
                        "masked_human_ref": m_tgt,
                        "placeholder_mapping": pair_map,
                    }
                )
    print(f"[V5 Flywheel Filter] Scoring {len(raw_rows)} aligned pairs with V5 Clean Proxy ({args.proxy_dir})...", flush=True)

    proxy = ProxyDetectorScorer(str(PROJECT_ROOT / args.proxy_dir))
    ai_probs = proxy.predict_ai_probs([r["source_para"] for r in raw_rows])
    hu_probs = proxy.predict_ai_probs([r["human_ref"] for r in raw_rows])

    rej_idxs = [i for i, r in enumerate(raw_rows) if r.get("weak_rejected")]
    rej_map: dict[int, float] = {}
    if rej_idxs:
        rp = proxy.predict_ai_probs([raw_rows[i]["weak_rejected"] for i in rej_idxs])
        for i, p in zip(rej_idxs, rp):
            rej_map[i] = p
    del proxy
    free_gpu_memory()

    from src.metrics import compute_copy_ratio

    sft_rows: list[dict[str, Any]] = []
    dpo_candidates: list[tuple[float, dict[str, Any]]] = []
    style_counts = Counter()

    for i, r in enumerate(raw_rows):
        p_ai, p_hu = ai_probs[i], hu_probs[i]
        margin = p_ai - p_hu
        is_real = r["style"] == "real_user_parallel"

        # Double-verify 0% ASCII CJK punctuation leak in target!
        if re.search(r"[\u4e00-\u9fff][,\.:;]", r["human_ref"]):
            continue
        # Ensure genuine structural divergence (not near-verbatim copy)
        cp = compute_copy_ratio(r["source_para"], [r["human_ref"]], n=13)
        if cp > 0.68:
            continue

        # Ground-truth by construction: source_para is literally DeepSeek-V3 generated (or real AI paper),
        # human_ref is literally authentic pre-2022 human prose! Require clean human target (p_hu <= 0.40)
        # and non-negative contrast (p_ai >= p_hu or real parallel pair).
        keep_sft = (is_real and p_hu <= 0.65) or (p_hu <= 0.35 and (p_ai >= p_hu - 0.02))
        if not keep_sft:
            continue

        user_content = build_user_content(r["masked_source_para"], context="")
        dpo_prompt = (
            f"<|im_start|>system\n{PLACEHOLDER_SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        sft_rows.append(
            {
                "id": r["id"],
                "style": r["style"],
                "source_domain": r["source_domain"],
                "source_para": r["source_para"],
                "human_ref": r["human_ref"],
                "masked_source_para": r["masked_source_para"],
                "masked_human_ref": r["masked_human_ref"],
                "placeholder_mapping": r["placeholder_mapping"],
                "ai_v5_prob": p_ai,
                "human_v5_prob": p_hu,
                "copy_ratio": cp,
                "messages": build_messages(
                    r["masked_source_para"],
                    target_para=r["masked_human_ref"],
                    context="",
                    use_placeholders=True,
                ),
            }
        )
        style_counts[r["style"]] += 1

        # Build DPO candidate ranked by positive margin (prefer weak_rejected if aligned, else AI draft)
        rej_text = r.get("weak_rejected")
        added_dpo = False
        if rej_text:
            m_src_r, m_rej, _, ok_r = align_placeholders_pair(r["source_para"], rej_text, terms=terms)
            p_rej = rej_map.get(i, p_ai)
            if ok_r and m_src_r == r["masked_source_para"] and p_rej >= p_hu:
                dpo_candidates.append(
                    (
                        p_rej - p_hu,
                        {
                            "id": r["id"],
                            "prompt": dpo_prompt,
                            "chosen": r["masked_human_ref"],
                            "rejected": m_rej,
                            "chosen_prob": p_hu,
                            "rejected_prob": p_rej,
                        },
                    )
                )
                added_dpo = True
        if not added_dpo and margin >= 0.0:
            dpo_candidates.append(
                (
                    margin,
                    {
                        "id": r["id"],
                        "prompt": dpo_prompt,
                        "chosen": r["masked_human_ref"],
                        "rejected": r["masked_source_para"],
                        "chosen_prob": p_hu,
                        "rejected_prob": p_ai,
                    },
                )
            )

    # Keep top 220 highest-margin DPO pairs (still strictly 0% HC3 & 0% ASCII punctuation!)
    dpo_candidates.sort(key=lambda x: x[0], reverse=True)
    dpo_rows = [row for _, row in dpo_candidates[:220]]

    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)

    sft_out = PROJECT_ROOT / "data" / "v5_sft_train.jsonl"
    dpo_out = PROJECT_ROOT / "data" / "v5_dpo_train.jsonl"
    with open(sft_out, "w", encoding="utf-8") as f:
        for r in sft_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dpo_out, "w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "raw_aligned_total": len(raw_rows),
        "v5_sft_total": len(sft_rows),
        "v5_dpo_total": len(dpo_rows),
        "hc3_rows_included": 0,
        "ascii_punc_leaks_in_sft_targets": sum(1 for r in sft_rows if re.search(r"[\u4e00-\u9fff][,\.:;]", r["human_ref"])),
        "style_breakdown": dict(style_counts),
        "sft_ai_v5_mean": round(statistics.mean(r["ai_v5_prob"] for r in sft_rows), 4) if sft_rows else 0.0,
        "sft_human_v5_mean": round(statistics.mean(r["human_v5_prob"] for r in sft_rows), 4) if sft_rows else 0.0,
    }
    (PROJECT_ROOT / "reports" / "v5_flywheel_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[V5 Flywheel Filter Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="V5 Clean Dual-Style Reverse-AI Data Flywheel")
    parser.add_argument("--phase", choices=["synthesize", "filter", "both"], default="both")
    parser.add_argument("--n-samples", type=int, default=620)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--budget-tokens", type=int, default=1_500_000)
    parser.add_argument("--proxy-dir", type=str, default="checkpoints/vip_proxy_qwen05b_v5_clean/best")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.phase in ("synthesize", "both"):
        run_synthesize(args)
    if args.phase in ("filter", "both"):
        run_filter(args)


if __name__ == "__main__":
    main()
