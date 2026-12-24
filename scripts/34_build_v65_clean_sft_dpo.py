"""V6.5 Clean SFT & Fidelity-Hardened DPO Dataset Builder (Zero P2-2 Data Leftovers).

Directly closes V6.4 data audit leftovers (`P2-2`) without touching historical `data/v64` archives:
1. Strict length & structure floor on EVERY SFT and DPO sample:
   - `len(human/chosen) >= 140` chars (0 short rows; eliminates V6.4's 69 `<140`-char rows)
   - `sentence_count(human/chosen) >= 3` (0 2-sentence chunks; eliminates V6.4's 95 2-sentence rows)
   - Zero word stutter / broken syntax / typography leak on all chosen targets
   - Tight SFT NLI contradiction ceiling (`<= 0.08`)
2. Complete document coverage & zero non-strict DPO negatives:
   - Covers ALL `33 / 33` sealed train documents in both SFT and DPO (fixes V6.4's 32/33 DPO gap)
   - Enforces `v6_strict_fail == True` on every `v6_real_failure` DPO sample (0 non-strict negatives)
3. Fidelity/fluency hard-negative DPO bucket (`fidelity_defect`, prioritized on non-CS disciplines):
   - Pairs clean `>=140c & >=3-sent` human chosen outputs against realistic academic defects
     (modality/degree overclaiming, word stutters, broken hybrid syntax) so DPO explicitly penalizes
     the exact local-4B error modes exposed by independent `deepseek-reasoner` auditing while
     preserving full anti-AI contrast (`raw_strong_ai`, `conservative_mild`, `v6_real_failure`).
4. Runs fail-closed zero-leakage verification (`overlaps == 0` on blind + val exact & 30-gram).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auto_deaigc_engine import (
    has_cjk_typography_leak,
    has_word_stutter_or_broken_syntax,
)
from src.prompts import build_messages, build_user_content, get_system_prompt


def _format_chatml_dpo_prompt(source_para: str) -> str:
    sys_msg = get_system_prompt(use_placeholders=True)
    user_msg = build_user_content(source_para)
    return f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

V6_DIR = PROJECT_ROOT / "data" / "v6"
V64_DIR = PROJECT_ROOT / "data" / "v64"
V65_DIR = PROJECT_ROOT / "data" / "v65"
NON_CS_DISCIPLINES = {"data_mining", "finance_esg", "mgmt_mkt_ecom", "psychology"}

_MODALITY_OVERCLAIM_SUBS: tuple[tuple[str, str, str], ...] = (
    ("缓解", "彻底解决", "modality_overclaim"),
    ("改善", "彻底解决", "modality_overclaim"),
    ("有助于", "必然能够", "modality_overclaim"),
    ("有望", "必将", "modality_overclaim"),
    ("可能", "必然", "modality_overclaim"),
    ("可应用于", "已广泛应用于", "modality_overclaim"),
    ("在一定程度上", "全面彻底地", "modality_overclaim"),
    ("一定程度", "极大程度", "modality_overclaim"),
    ("部分", "全部", "scope_overclaim"),
    ("大多", "全部", "scope_overclaim"),
    ("大多数", "全部", "scope_overclaim"),
    ("主要", "唯一", "scope_overclaim"),
    ("往往", "", "qualifier_drop"),
    ("通常", "", "qualifier_drop"),
    ("相对有限", "微乎其微", "degree_exaggeration"),
    ("较为", "极其", "degree_exaggeration"),
    ("逐步", "彻底", "degree_exaggeration"),
    ("较早", "最早", "degree_exaggeration"),
)
_STUTTER_NOUN_RE = re.compile(r"(系统|模型|方法|研究|网络|特征|数据|分析|因素|机制|结构|技术|过程|指标|算法|领域|策略)")
_PLACEHOLDER_RE = re.compile(r"⟦[^⟦⟧]+⟧")


def _has_masked_cjk_typography_leak(masked_text: str) -> bool:
    """Check CJK typography leaks on placeholder-masked text without flagging valid ⟦...⟧ tokens."""
    unmasked_proxy = _PLACEHOLDER_RE.sub("占位", masked_text or "")
    return has_cjk_typography_leak(unmasked_proxy)


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"[。！？!?]+", (text or "").strip()) if len(s.strip()) >= 4])


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _synthesize_fidelity_defect(
    clean_chosen: str,
    rng: random.Random,
    *,
    allow_stutter: bool = True,
) -> tuple[str, str] | None:
    """Create a realistic local-4B academic defect negative from a clean chosen target (placeholders preserved)."""
    orig_phs = _PLACEHOLDER_RE.findall(clean_chosen)
    semantic_defects: list[tuple[str, str]] = []
    syntax_defects: list[tuple[str, str]] = []
    stutter_defects: list[tuple[str, str]] = []

    # 1. Modality/scope/degree overclaiming or qualifier drop (highest priority: #1 real error mode!)
    for old, new, defect_kind in _MODALITY_OVERCLAIM_SUBS:
        if old in clean_chosen:
            mutated = clean_chosen.replace(old, new, 1)
            if mutated != clean_chosen and len(mutated) >= 100 and _PLACEHOLDER_RE.findall(mutated) == orig_phs:
                semantic_defects.append((mutated, defect_kind))

    # 2. Broken academic hybrid syntax / missing-subject phrasing
    if "旨在" in clean_chosen and "得到" not in clean_chosen:
        m_z = re.search(r"旨在([\u4e00-\u9fff]{3,16})[，。]", clean_chosen)
        if m_z:
            mutated = clean_chosen[: m_z.start()] + f"旨在将{m_z.group(1)}得到" + clean_chosen[m_z.end() - 1 :]
            if _PLACEHOLDER_RE.findall(mutated) == orig_phs:
                syntax_defects.append((mutated, "broken_hybrid_syntax"))
    if "随着" in clean_chosen:
        m_s = re.search(r"随着([\u4e00-\u9fff]{2,14})(?:的)?(?:发展|兴起|推进)[，,]", clean_chosen)
        if m_s:
            mutated = clean_chosen[: m_s.start()] + f"随着{m_s.group(1)}的发展，为" + clean_chosen[m_s.end() :]
            if _PLACEHOLDER_RE.findall(mutated) == orig_phs:
                syntax_defects.append((mutated, "broken_hybrid_syntax"))

    # 3. Local 4B word stutter (e.g. "模型" -> "模型模型", "系统" -> "系统系统")
    if allow_stutter:
        matches = list(_STUTTER_NOUN_RE.finditer(clean_chosen))
        if matches:
            m = rng.choice(matches)
            word = m.group(1)
            stuttered = clean_chosen[: m.start()] + word + word + clean_chosen[m.end() :]
            if stuttered != clean_chosen and _PLACEHOLDER_RE.findall(stuttered) == orig_phs:
                stutter_defects.append((stuttered, "word_stutter"))

    # Prioritize semantic & syntax defects over stutter so DPO learns nuanced fidelity, not just stutter avoidance
    if syntax_defects and rng.random() < 0.7:
        return rng.choice(syntax_defects)
    if semantic_defects:
        return rng.choice(semantic_defects)
    if syntax_defects:
        return rng.choice(syntax_defects)
    if stutter_defects:
        return rng.choice(stutter_defects)
    return None


def _load_eval30_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "eval30_v65_mod", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py")
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load scripts/30_eval_v6_blind_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_v65_datasets(
    *,
    v64_dir: Path = V64_DIR,
    v6_dir: Path = V6_DIR,
    out_dir: Path = V65_DIR,
    seed: int = 42,
    max_sft_rows: int = 860,
    target_fidelity_dpo: int = 100,
) -> dict[str, Any]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    pool = _read_jsonl(v64_dir / "v64_sft_accepted_pool.jsonl")
    old_dpo = _read_jsonl(v64_dir / "v64_dpo_train.jsonl")

    # 1. Build ultra-clean SFT dataset (strictly >=140 chars, >=3 sents, nli_contra <= 0.08, 0 stutters/typos, 33/33 docs)
    clean_pool: list[dict[str, Any]] = []
    seen_sft_pairs: set[tuple[str, str]] = set()
    for r in pool:
        ht = (r.get("human_text") or "").strip()
        mh = (r.get("masked_human") or ht).strip()
        ma = (r.get("masked_ai") or r.get("ai_text") or "").strip()
        if not ht or not mh or not ma:
            continue
        if len(ht) < 140 or len(mh) < 140:
            continue
        if count_sentences(ht) < 3 or count_sentences(mh) < 3:
            continue
        if float(r.get("nli_contra", 0.0) or 0.0) > 0.08:
            continue
        if has_cjk_typography_leak(ht) or has_word_stutter_or_broken_syntax(ht):
            continue
        key = (ma, mh)
        if key in seen_sft_pairs:
            continue
        seen_sft_pairs.add(key)
        clean_pool.append(r)

    # Keep ALL non-CS clean rows + balanced CS rows up to max_sft_rows while guaranteeing 33/33 docs
    non_cs_rows = [r for r in clean_pool if r.get("discipline") in NON_CS_DISCIPLINES]
    cs_rows = [r for r in clean_pool if r.get("discipline") not in NON_CS_DISCIPLINES]
    rng.shuffle(cs_rows)

    # Guarantee every CS doc has at least 1 row before capping
    selected_sft_raw: list[dict[str, Any]] = list(non_cs_rows)
    seen_tids = {r["task_id"] for r in selected_sft_raw}
    cs_docs_covered: set[str] = set()
    for r in cs_rows:
        if r["doc_id"] not in cs_docs_covered:
            selected_sft_raw.append(r)
            seen_tids.add(r["task_id"])
            cs_docs_covered.add(r["doc_id"])
    for r in cs_rows:
        if len(selected_sft_raw) >= max_sft_rows:
            break
        if r["task_id"] not in seen_tids:
            selected_sft_raw.append(r)
            seen_tids.add(r["task_id"])
    rng.shuffle(selected_sft_raw)

    sft_rows: list[dict[str, Any]] = []
    for r in selected_sft_raw:
        ma = (r.get("masked_ai") or r.get("ai_text") or "").strip()
        mh = (r.get("masked_human") or r.get("human_text") or "").strip()
        sft_rows.append(
            {
                "task_id": r["task_id"],
                "chunk_id": r.get("chunk_id", ""),
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r.get("style", ""),
                "bge_sim": r.get("bge_sim"),
                "nli_entail": r.get("nli_entail"),
                "nli_contra": r.get("nli_contra"),
                "human_chars": len(r["human_text"]),
                "human_sents": count_sentences(r["human_text"]),
                "messages": build_messages(ma, mh, use_placeholders=True),
            }
        )

    # 2. Build ultra-clean DPO dataset (strictly >=140 chars, >=3 sents, 0 non-strict negatives, 33/33 docs + fidelity_defect)
    dpo_rows: list[dict[str, Any]] = []
    seen_dpo: set[tuple[str, str, str]] = set()
    for r in old_dpo:
        chosen = (r.get("chosen") or "").strip()
        rejected = (r.get("rejected") or "").strip()
        prompt = (r.get("prompt") or "").strip()
        if not prompt or not chosen or not rejected or chosen == rejected:
            continue
        if len(chosen) < 140 or count_sentences(chosen) < 3:
            continue
        if _has_masked_cjk_typography_leak(chosen) or has_word_stutter_or_broken_syntax(chosen):
            continue
        nt = str(r.get("neg_type") or "")
        if nt == "v6_real_failure" and r.get("v6_strict_fail") is not True:
            # Drop ALL non-strict low-AI negatives (closes P2-2 non-strict finding completely!)
            continue
        if nt == "raw_strong_ai" and float(r.get("p_margin", 0.0) or 0.0) <= 0.25:
            continue
        sig = (prompt, chosen, rejected)
        if sig in seen_dpo:
            continue
        seen_dpo.add(sig)
        dpo_rows.append(dict(r))

    # Ensure ALL 33/33 docs appear in DPO (specifically closes missing cs_app_65e78c11c0!)
    all_sft_docs = {r["doc_id"] for r in sft_rows}
    cur_dpo_docs = {r["doc_id"] for r in dpo_rows}
    missing_docs = sorted(all_sft_docs - cur_dpo_docs)
    for md in missing_docs:
        cands = [r for r in clean_pool if r["doc_id"] == md]
        if not cands:
            continue
        c = cands[0]
        ma = (c.get("masked_ai") or c.get("ai_text") or "").strip()
        mh = (c.get("masked_human") or c.get("human_text") or "").strip()
        pr = _format_chatml_dpo_prompt(ma)
        sig = (pr, mh, ma)
        if sig not in seen_dpo and mh != ma:
            seen_dpo.add(sig)
            dpo_rows.append(
                {
                    "task_id": c["task_id"],
                    "doc_id": c["doc_id"],
                    "discipline": c["discipline"],
                    "style": c.get("style", ""),
                    "neg_type": "raw_strong_ai",
                    "prompt": pr,
                    "chosen": mh,
                    "rejected": ma,
                    "p_ai_ai": float(c.get("p_ai_ai", 0.80) or 0.80),
                    "p_margin": max(0.30, float(c.get("p_margin", 0.50) or 0.50)),
                }
            )

    # Add targeted fidelity_defect hard-negative DPO pairs (prioritizing non-CS disciplines, capping word_stutter <= 25%)
    non_cs_shuf = list(non_cs_rows)
    rng.shuffle(non_cs_shuf)
    defect_candidates = non_cs_shuf + cs_rows[:350]
    fidelity_added = 0
    stutter_cap = max(1, int(target_fidelity_dpo * 0.25))
    defect_subtypes: Counter[str] = Counter()
    for c in defect_candidates:
        if fidelity_added >= target_fidelity_dpo:
            break
        ma = (c.get("masked_ai") or c.get("ai_text") or "").strip()
        mh = (c.get("masked_human") or c.get("human_text") or "").strip()
        if len(mh) < 140 or count_sentences(mh) < 3:
            continue
        mut = _synthesize_fidelity_defect(
            mh,
            rng,
            allow_stutter=(defect_subtypes["word_stutter"] < stutter_cap),
        )
        if not mut:
            continue
        rej, sub = mut
        pr = _format_chatml_dpo_prompt(ma)
        sig = (pr, mh, rej)
        if sig in seen_dpo or rej == mh:
            continue
        seen_dpo.add(sig)
        dpo_rows.append(
            {
                "task_id": c["task_id"] + f"__fid_{sub}",
                "doc_id": c["doc_id"],
                "discipline": c["discipline"],
                "style": c.get("style", ""),
                "neg_type": "fidelity_defect",
                "defect_subtype": sub,
                "prompt": pr,
                "chosen": mh,
                "rejected": rej,
            }
        )
        fidelity_added += 1
        defect_subtypes[sub] += 1

    rng.shuffle(dpo_rows)

    sft_out = out_dir / "v65_sft_train.jsonl"
    dpo_out = out_dir / "v65_dpo_train.jsonl"
    _write_jsonl(sft_out, sft_rows)
    _write_jsonl(dpo_out, dpo_rows)

    # Hard quality & zero-leakage assertions!
    sft_lt140 = sum(1 for r in sft_rows if len(r["messages"][-1]["content"]) < 140)
    sft_lt3s = sum(1 for r in sft_rows if count_sentences(r["messages"][-1]["content"]) < 3)
    dpo_lt140 = sum(1 for r in dpo_rows if len(r["chosen"]) < 140)
    dpo_lt3s = sum(1 for r in dpo_rows if count_sentences(r["chosen"]) < 3)
    dpo_nonstrict = sum(1 for r in dpo_rows if r.get("neg_type") == "v6_real_failure" and r.get("v6_strict_fail") is not True)
    assert sft_lt140 == 0 and sft_lt3s == 0, f"SFT length/sent violation: <140={sft_lt140}, <3s={sft_lt3s}"
    assert dpo_lt140 == 0 and dpo_lt3s == 0, f"DPO length/sent violation: <140={dpo_lt140}, <3s={dpo_lt3s}"
    assert dpo_nonstrict == 0, f"DPO non-strict violation: {dpo_nonstrict}"
    assert len({r["doc_id"] for r in sft_rows}) == 33, "SFT must cover all 33 train docs"
    assert len({r["doc_id"] for r in dpo_rows}) == 33, "DPO must cover all 33 train docs"

    ev30 = _load_eval30_module()
    blind_docs = _read_jsonl(v6_dir / "v6_blind_test_docs.jsonl")
    val_rows = _read_jsonl(v6_dir / "v6_val_human.jsonl")
    manifest_val_hashes = ev30._load_manifest_val_hashes(v6_dir)
    leak_audit = ev30.verify_candidate_zero_blind_leakage(
        out_dir,
        blind_docs,
        val_rows=val_rows,
        extra_val_hashes=manifest_val_hashes,
    )
    assert int(leak_audit.get("overlaps", -1)) == 0, f"CRITICAL LEAKAGE in data/v65: {leak_audit}"

    stats = {
        "sft_rows": len(sft_rows),
        "sft_docs": len({r["doc_id"] for r in sft_rows}),
        "sft_lt140": sft_lt140,
        "sft_lt3sents": sft_lt3s,
        "sft_by_discipline": dict(sorted(Counter(r["discipline"] for r in sft_rows).items())),
        "sft_unique_chunks_by_discipline": {
            d: len({r["chunk_id"] for r in sft_rows if r["discipline"] == d})
            for d in sorted({r["discipline"] for r in sft_rows})
        },
        "dpo_rows": len(dpo_rows),
        "dpo_docs": len({r["doc_id"] for r in dpo_rows}),
        "dpo_lt140": dpo_lt140,
        "dpo_lt3sents": dpo_lt3s,
        "dpo_nonstrict_v6_failures": dpo_nonstrict,
        "dpo_by_neg_type": dict(sorted(Counter(r["neg_type"] for r in dpo_rows).items())),
        "dpo_fidelity_defect_subtypes": dict(sorted(defect_subtypes.items())),
        "dpo_by_discipline": dict(sorted(Counter(r["discipline"] for r in dpo_rows).items())),
        "zero_leakage_audit": leak_audit,
    }
    (out_dir / "v65_build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V6.5 zero-leftover SFT & fidelity-hardened DPO datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-sft-rows", type=int, default=860)
    parser.add_argument("--target-fidelity-dpo", type=int, default=100)
    args = parser.parse_args()
    stats = build_v65_datasets(
        seed=int(args.seed),
        max_sft_rows=int(args.max_sft_rows),
        target_fidelity_dpo=int(args.target_fidelity_dpo),
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
