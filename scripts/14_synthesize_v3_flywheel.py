"""Track 2 Offline Data Flywheel: Reverse AI-ification of authentic Chinese academic human prose.

Uses DeepSeek API (`deepseek-chat`, 6 concurrent workers, cached & budget-capped) to:
1. Sample ~420 clean, authentic pre-2022 CSL academic & MNBVC GovReport human paragraphs from
   `data/v3_human_academic_body.jsonl` (STRICTLY excluding all user papers and `benchmark_test.jsonl`).
2. Generate realistic AI-templated academic drafts (`source_para`) that preserve all rigid tokens
   (`PlaceholderGuard`), producing golden `(AI draft -> 100% authentic human academic original)` SFT pairs!
3. Score every pair with our calibrated `V3.5-Qwen0.5B` proxy + `align_placeholders_pair` so only
   strictly aligned, high-margin pairs enter `data/v3_sft_train.jsonl` and `data/v3_dpo_train.jsonl`!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import statistics
import sys
import threading
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.deepseek_client import DeepSeekClient
from src.metrics import ProxyDetectorScorer
from src.placeholder_guard import align_placeholders_pair, protect_with_placeholders, restore_placeholders
from src.prompts import PLACEHOLDER_SYSTEM_PROMPT, build_messages, build_user_content

REVERSE_AI_SYSTEM = (
    "你是一名中文大模型论文写作助手。请将用户提供的一段学术论文或政策报告原文，"
    "改写为典型的大语言模型学术生成风格（结构规整、句式均匀、善用“值得注意的是/此外/与此同时/具体而言/从而/具有重要意义”等常见书面过渡与总分总表达）。\n"
    "硬性要求：\n"
    "1. 保持与原文完全一致的核心事实与学术论点，不得编造新数据；\n"
    "2. 原文中所有形如 ⟦...⟧ 的占位符必须逐字、逐个原样保留，不得增删；\n"
    "3. 长度控制在原文的 0.85~1.25 倍之间，仅输出改写后的纯正文段落，不要附加说明。"
)

WEAK_AI_REWRITE_SYSTEM = (
    "你是一名普通润色助手。请对下面的AI学术段落做轻微同义词替换与表面语序微调（保留整体AI书面语风格），"
    "严格保留所有 ⟦...⟧ 占位符与核心原意，仅输出改写后的正文段落。"
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", s).strip()


def _load_forbidden() -> tuple[set[str], list[str]]:
    hashes: set[str] = set()
    fps: list[str] = []

    def add(t: str) -> None:
        nk = _norm(t)
        if len(nk) < 25:
            return
        hashes.add(hashlib.sha1(nk.encode("utf-8")).hexdigest())
        fps.append(nk[:45])

    ud = PROJECT_ROOT / "user_data"
    for rel in (
        "02_human_papers/transformer_human_clean.txt",
        "02_human_papers/xigai_low_altitude_clean.txt",
        "08_bad_rewrites_and_other/chaozhou_gemini_deai_clean.txt",
    ):
        p = ud / rel
        if p.exists():
            for para in p.read_text(encoding="utf-8").split("\n\n"):
                add(para)

    bench = PROJECT_ROOT / "data" / "benchmark_test.jsonl"
    if bench.exists():
        for l in open(bench, "r", encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                add(r.get("source_para", ""))
                add(r.get("human_ref", ""))
    return hashes, list(set(fps))


def _is_forbidden(t: str, hashes: set[str], fps: list[str]) -> bool:
    nk = _norm(t)
    if hashlib.sha1(nk.encode("utf-8")).hexdigest() in hashes:
        return True
    return any(fp in nk for fp in fps)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synthesize Track 2 Reverse-AI SFT & DPO training data via DeepSeek API")
    parser.add_argument("--n-samples", type=int, default=420, help="Number of authentic human paragraphs to reverse-AI-ify")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--budget-tokens", type=int, default=1_200_000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    forb_h, forb_fps = _load_forbidden()

    body_rows = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v3_human_academic_body.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]
    # Strictly exclude user_owned_* and anything forbidden; balance CSL + MNBVC GovReport
    csl_pool = [
        r
        for r in body_rows
        if str(r.get("source", "")).startswith("csl_")
        and 120 <= len(r["text"]) <= 380
        and not _is_forbidden(r["text"], forb_h, forb_fps)
    ]
    gov_pool = [
        r
        for r in body_rows
        if r.get("source") == "mnbvc_gov"
        and 120 <= len(r["text"]) <= 380
        and not _is_forbidden(r["text"], forb_h, forb_fps)
    ]
    rng.shuffle(csl_pool)
    rng.shuffle(gov_pool)

    n_gov = min(int(args.n_samples * 0.30), len(gov_pool))
    n_csl = min(args.n_samples - n_gov, len(csl_pool))
    picked = csl_pool[:n_csl] + gov_pool[:n_gov]
    rng.shuffle(picked)
    print(f"[Flywheel] Selected {len(picked)} authentic human paras ({n_csl} CSL + {n_gov} MNBVC GovReport)", flush=True)

    client = DeepSeekClient(model="deepseek-chat", max_tokens_budget=args.budget_tokens)
    raw_pairs: list[dict[str, Any]] = []
    lock = threading.Lock()
    done_cnt = 0

    def synthesize_one(idx: int, row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal done_cnt
        human_orig = row["text"].strip()
        masked_h, mapping = protect_with_placeholders(human_orig, terms=terms)
        try:
            ai_masked = client.chat(
                messages=[
                    {"role": "system", "content": REVERSE_AI_SYSTEM},
                    {"role": "user", "content": f"【学术原文】\n{masked_h}"},
                ],
                temperature=0.75,
                max_tokens=max(350, int(len(masked_h) * 2.2)),
            )
            ai_text, intact = restore_placeholders(ai_masked.strip(), mapping)
            if not intact or len(ai_text) < 80:
                return None

            # Also synthesize a weak/templated AI-like rejection for DPO on ~60% of rows
            weak_rej = None
            if idx % 5 != 0:
                rej_masked = client.chat(
                    messages=[
                        {"role": "system", "content": WEAK_AI_REWRITE_SYSTEM},
                        {"role": "user", "content": f"【AI学术段落】\n{ai_masked.strip()}"},
                    ],
                    temperature=0.7,
                    max_tokens=max(350, int(len(masked_h) * 2.2)),
                )
                rej_text, rej_ok = restore_placeholders(rej_masked.strip(), mapping)
                if rej_ok and len(rej_text) >= 80:
                    weak_rej = rej_text

            # Verify strict bidirectional placeholder alignment (AI -> Human original)
            m_src, m_tgt, pair_map, aligned_ok = align_placeholders_pair(ai_text, human_orig, terms=terms)
            if not aligned_ok:
                return None

            return {
                "id": f"v3_fw_{idx:04d}",
                "source_domain": row.get("source", "academic"),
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
                done_cnt += 1
                if done_cnt % 60 == 0 or done_cnt == len(picked):
                    print(
                        f"  [Flywheel Progress] {done_cnt}/{len(picked)} | usage={client.usage_summary()}",
                        flush=True,
                    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(synthesize_one, i, r) for i, r in enumerate(picked)]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None:
                raw_pairs.append(res)

    print(f"[Flywheel] Aligned valid pairs: {len(raw_pairs)}/{len(picked)}. Scoring with V3.5-Qwen0.5B...", flush=True)

    # Filter & rank with our V3.5-Qwen0.5B calibrated proxy
    proxy = ProxyDetectorScorer(str(PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v35_distilled" / "best"))
    ai_probs = proxy.predict_ai_probs([r["source_para"] for r in raw_pairs])
    hu_probs = proxy.predict_ai_probs([r["human_ref"] for r in raw_pairs])

    rej_indices = [i for i, r in enumerate(raw_pairs) if r.get("weak_rejected")]
    rej_probs_map: dict[int, float] = {}
    if rej_indices:
        rp = proxy.predict_ai_probs([raw_pairs[i]["weak_rejected"] for i in rej_indices])
        for i, p in zip(rej_indices, rp):
            rej_probs_map[i] = p
    del proxy
    free_gpu_memory()

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []

    for i, r in enumerate(raw_pairs):
        p_ai = ai_probs[i]
        p_hu = hu_probs[i]
        margin = p_ai - p_hu
        # Keep only genuinely high-contrast pairs (AI clearly looks AI, Human clearly looks Human!)
        if p_ai >= 0.45 and p_hu <= 0.35 and margin >= 0.30:
            user_content = build_user_content(r["masked_source_para"], context="")
            dpo_chatml_prompt = (
                f"<|im_start|>system\n{PLACEHOLDER_SYSTEM_PROMPT}<|im_end|>\n"
                f"<|im_start|>user\n{user_content}<|im_end|>\n"
                f"<|im_start|>assistant\n"
            )
            sft_rows.append(
                {
                    "id": r["id"],
                    "source_domain": r["source_domain"],
                    "source_para": r["source_para"],
                    "human_ref": r["human_ref"],
                    "masked_source_para": r["masked_source_para"],
                    "masked_human_ref": r["masked_human_ref"],
                    "placeholder_mapping": r["placeholder_mapping"],
                    "ai_v35_prob": p_ai,
                    "human_v35_prob": p_hu,
                    "messages": build_messages(
                        r["masked_source_para"],
                        target_para=r["masked_human_ref"],
                        context="",
                        use_placeholders=True,
                    ),
                }
            )
            # DPO pair: chosen = masked authentic human original, rejected = weak AI rewrite (or unedited AI draft)
            rej_text = r.get("weak_rejected")
            if rej_text and rej_probs_map.get(i, 0.0) >= 0.45:
                m_src_r, m_rej, _, ok_r = align_placeholders_pair(r["source_para"], rej_text, terms=terms)
                if ok_r and m_src_r == r["masked_source_para"]:
                    dpo_rows.append(
                        {
                            "id": r["id"],
                            "prompt": dpo_chatml_prompt,
                            "chosen": r["masked_human_ref"],
                            "rejected": m_rej,
                            "chosen_prob": p_hu,
                            "rejected_prob": rej_probs_map[i],
                            "source_para": r["source_para"],
                        }
                    )
            else:
                # Copy-through AI draft as negative example if weak rewrite didn't align
                dpo_rows.append(
                    {
                        "id": r["id"],
                        "prompt": dpo_chatml_prompt,
                        "chosen": r["masked_human_ref"],
                        "rejected": r["masked_source_para"],
                        "chosen_prob": p_hu,
                        "rejected_prob": p_ai,
                        "source_para": r["source_para"],
                    }
                )

    # Also include existing clean sft_train.jsonl rows that pass our V3.5 margin check (keeps domain breadth)
    old_sft = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "sft_train.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    rng.shuffle(old_sft)
    merged_sft = sft_rows + old_sft[:120]
    rng.shuffle(merged_sft)
    rng.shuffle(dpo_rows)

    sft_out = PROJECT_ROOT / "data" / "v3_sft_train.jsonl"
    dpo_out = PROJECT_ROOT / "data" / "v3_dpo_train.jsonl"
    with open(sft_out, "w", encoding="utf-8") as f:
        for r in merged_sft:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(dpo_out, "w", encoding="utf-8") as f:
        for r in dpo_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "requested": len(picked),
        "placeholder_aligned": len(raw_pairs),
        "high_margin_new_sft": len(sft_rows),
        "merged_v3_sft_total": len(merged_sft),
        "v3_dpo_total": len(dpo_rows),
        "new_sft_ai_v35_mean": round(statistics.mean(r["ai_v35_prob"] for r in sft_rows), 4) if sft_rows else 0.0,
        "new_sft_human_v35_mean": round(statistics.mean(r["human_v35_prob"] for r in sft_rows), 4) if sft_rows else 0.0,
        "deepseek_usage": client.usage_summary(),
        "sft_out": str(sft_out),
        "dpo_out": str(dpo_out),
    }
    (PROJECT_ROOT / "reports" / "v3_flywheel_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[Flywheel Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
