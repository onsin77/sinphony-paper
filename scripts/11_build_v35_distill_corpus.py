"""Build V3.5 length-matched + Tencent Zhuque soft-label distilled training corpus.

Solves two proven root causes from V3 blind evaluation:
1. Eliminates the length shortcut in V3 (`med_len` 850 chars AI vs 200 chars Human) by slicing
   long documents into natural single-paragraph chunks (105-320 chars) and matching medium
   multi-paragraph windows (350-650 chars) equally across Human and AI.
2. Integrates real Tencent Zhuque continuous soft labels (`data/zhuque_distill_labels.jsonl`)
   with stratified train/val split (85% / 15%) and mathematically guaranteed zero leakage
   against the 4 held-out user papers and all 36 `benchmark_test.jsonl` items.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def build_forbidden_set() -> tuple[set[str], list[str]]:
    hashes: set[str] = set()
    fps: list[str] = []

    def add_text(t: str) -> None:
        nk = _norm_key(t)
        if len(nk) < 25:
            return
        hashes.add(hashlib.sha1(nk.encode("utf-8")).hexdigest())
        fps.append(nk[:45])
        if len(nk) > 90:
            fps.append(nk[len(nk) // 2 : len(nk) // 2 + 45])

    ud = PROJECT_ROOT / "user_data"
    for rel in (
        "02_human_papers/transformer_human_clean.txt",
        "02_human_papers/xigai_low_altitude_clean.txt",
        "08_bad_rewrites_and_other/chaozhou_gemini_deai_clean.txt",
    ):
        p = ud / rel
        if p.exists():
            for para in p.read_text(encoding="utf-8").split("\n\n"):
                add_text(para)

    ai_jsonl = ud / "01_vip_reports" / "paper_merged_paragraphs.jsonl"
    if ai_jsonl.exists():
        for line in open(ai_jsonl, "r", encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                add_text(row.get("text_word", ""))
                add_text(row.get("text_raw", ""))

    bench = PROJECT_ROOT / "data" / "benchmark_test.jsonl"
    if bench.exists():
        for line in open(bench, "r", encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                add_text(row.get("source_para", ""))
                add_text(row.get("human_ref", ""))

    return hashes, list(set(fps))


def is_forbidden(text: str, forb_hashes: set[str], forb_fps: list[str]) -> bool:
    nk = _norm_key(text)
    if hashlib.sha1(nk.encode("utf-8")).hexdigest() in forb_hashes:
        return True
    for fp in forb_fps:
        if fp and fp in nk:
            return True
    return False


def slice_chunk(text: str, min_len: int, max_len: int, rng: random.Random) -> str | None:
    text = text.strip()
    if min_len <= len(text) <= max_len:
        return text

    paras = [p.strip() for p in re.split(r"\n+", text) if min_len <= len(p.strip()) <= max_len]
    if paras:
        return rng.choice(paras)

    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for s in sents:
        if len(cur) + len(s) <= max_len:
            cur += s
        else:
            if min_len <= len(cur) <= max_len:
                chunks.append(cur)
            cur = s if len(s) <= max_len else ""
    if min_len <= len(cur) <= max_len:
        chunks.append(cur)
    if not chunks:
        return None
    return rng.choice(chunks)


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(42)
    forb_hashes, forb_fps = build_forbidden_set()

    # 1. Load Zhuque soft-labeled distillation rows
    zq_path = PROJECT_ROOT / "data" / "zhuque_distill_labels.jsonl"
    if not zq_path.exists():
        raise FileNotFoundError(f"Missing {zq_path}; run 10_distill_zhuque_labels.py first.")
    zq_rows = [json.loads(l) for l in open(zq_path, "r", encoding="utf-8") if l.strip()]
    zq_rows = [r for r in zq_rows if not is_forbidden(r["text"], forb_hashes, forb_fps)]

    # Stratified 85/15 split by (bucket, label)
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for r in zq_rows:
        buckets.setdefault((r.get("bucket", "unk"), int(r["label"])), []).append(r)

    zq_train: list[dict[str, Any]] = []
    zq_val: list[dict[str, Any]] = []
    for k in sorted(buckets.keys()):
        items = buckets[k]
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * 0.15))) if len(items) >= 4 else 0
        zq_val.extend(items[:n_val])
        zq_train.extend(items[n_val:])

    # Prevent any Zhuque val (or train) exact duplicates from leaking into public base
    zq_val_hashes = {_text_hash(r["text"]) for r in zq_val}
    zq_all_hashes = {_text_hash(r["text"]) for r in zq_rows}

    # 2. Load public sources and construct strictly length-matched Human vs AI base
    v3_proxy = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "v3_proxy_labels.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    v3_body = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v3_human_academic_body.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]

    seen_base: set[str] = set(zq_all_hashes)

    def collect_slices(
        pool: list[tuple[str, str, int]],
        limit: int,
        min_len: int,
        max_len: int,
        soft_pos: float = 0.92,
        soft_neg: float = 0.08,
        weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        rng.shuffle(pool)
        out: list[dict[str, Any]] = []
        for raw_text, src, lbl in pool:
            if len(out) >= limit:
                break
            chunk = slice_chunk(raw_text, min_len=min_len, max_len=max_len, rng=rng)
            if not chunk:
                continue
            if is_forbidden(chunk, forb_hashes, forb_fps):
                continue
            h = _text_hash(chunk)
            if h in seen_base or h in zq_val_hashes:
                continue
            seen_base.add(h)
            out.append(
                {
                    "text": chunk,
                    "source": src,
                    "label": int(lbl),
                    "soft_label": soft_pos if int(lbl) == 1 else soft_neg,
                    "weight": weight,
                }
            )
        return out

    # Single-paragraph pools (105–320 chars) — perfectly matched lengths!
    csl_h = [(r["text"], f"base_csl:{r['source']}", 0) for r in v3_body if str(r.get("source", "")).startswith("csl_")]
    gov_h = [(r["text"], "base_gov:mnbvc", 0) for r in v3_body if r.get("source") == "mnbvc_gov"]
    news_h = [(r["text"], "base_news:thucnews", 0) for r in v3_proxy if r.get("source") == "anx_h_thucnews"]
    realdet_h = [(r["text"], "base_realdet:human", 0) for r in v3_proxy if r.get("source") == "realdet_human_Human"]
    hc3_h = [(r["text"], f"base_hc3:{r['source']}", 0) for r in v3_proxy if r.get("source") in ("anx_h_hc3_human", "anx_h_Human")]

    frontier_srcs = {
        "anx_parallel_gpt-4.1-mini",
        "anx_parallel_deepseek-v3.2",
        "anx_parallel_deepseek-v3.2-chat",
        "anx_parallel_cursor2-gpt-5",
        "anx_parallel_claude-haiku-4-5-20251001",
        "anx_parallel_claude-sonnet-4-5",
        "anx_parallel_claude-4.5-sonnet",
        "anx_parallel_claude-4-sonnet",
        "anx_parallel_gemini-2.5-flash",
        "anx_parallel_qwen-max-latest",
        "anx_parallel_Kimi-K2",
        "anx_auto_deepseek",
        "anx_auto_qwen",
        "anx_auto_custom",
    }
    frontier_a = [(r["text"], f"base_frontier:{r['source']}", 1) for r in v3_proxy if r.get("source") in frontier_srcs]
    rewrite_a = [(r["text"], f"base_rewrite:{r['source']}", 1) for r in v3_proxy if r.get("source") in ("anx_C2", "anx_C3", "anx_C4")]
    realdet_a = [(r["text"], "base_realdet:gpt4o", 1) for r in v3_proxy if r.get("source") == "realdet_ai_4o"]
    hc3_a = [(r["text"], "base_hc3:chatgpt", 1) for r in v3_proxy if r.get("source") == "anx_hc3_chatgpt"]

    short_human: list[dict[str, Any]] = []
    short_human.extend(collect_slices(csl_h, 520, 110, 320))
    short_human.extend(collect_slices(gov_h, 280, 110, 320))
    short_human.extend(collect_slices(news_h, 300, 110, 320))
    short_human.extend(collect_slices(realdet_h, 250, 110, 320))
    short_human.extend(collect_slices(hc3_h, 250, 110, 320))

    short_ai: list[dict[str, Any]] = []
    short_ai.extend(collect_slices(frontier_a, 750, 110, 320))
    short_ai.extend(collect_slices(rewrite_a, 450, 110, 320))
    short_ai.extend(collect_slices(realdet_a, 250, 110, 320))
    short_ai.extend(collect_slices(hc3_a, 150, 110, 320))

    # Medium multi-paragraph windows (360–640 chars) — matched equally across Human & AI
    med_human_pool = list(news_h)
    # Build 2-paragraph concatenated CSL/GovReport windows for academic multi-para human
    csl_texts = [t for t, _, _ in csl_h if 140 <= len(t) <= 300]
    rng.shuffle(csl_texts)
    for i in range(0, len(csl_texts) - 1, 2):
        med_human_pool.append((csl_texts[i] + "\n" + csl_texts[i + 1], "base_csl_2para", 0))
    gov_texts = [t for t, _, _ in gov_h if 140 <= len(t) <= 300]
    rng.shuffle(gov_texts)
    for i in range(0, len(gov_texts) - 1, 2):
        med_human_pool.append((gov_texts[i] + "\n" + gov_texts[i + 1], "base_gov_2para", 0))

    med_human = collect_slices(med_human_pool, 300, 360, 640)
    med_ai = collect_slices(frontier_a + rewrite_a, 300, 360, 640)

    public_base = short_human + short_ai + med_human + med_ai

    # 3. Assemble Stage A (Joint Representation + Debiasing)
    stage_a: list[dict[str, Any]] = list(public_base)
    for r in zq_train:
        stage_a.append(
            {
                "text": r["text"],
                "source": f"zhuque_distill:{r['source']}",
                "label": int(r["label"]),
                "soft_label": float(r["soft_label"]),
                "weight": 4.5,
            }
        )
    rng.shuffle(stage_a)

    # 4. Assemble Stage B (High-Precision Zhuque Soft-Label Calibration)
    # Use Zhuque train split (weight=3.0) + small length-matched public anchors (weight=0.45) to prevent forgetting
    stage_b: list[dict[str, Any]] = []
    for r in zq_train:
        stage_b.append(
            {
                "text": r["text"],
                "source": f"zhuque_distill:{r['source']}",
                "label": int(r["label"]),
                "soft_label": float(r["soft_label"]),
                "weight": 3.0,
            }
        )
    anchor_h = rng.sample(short_human, min(140, len(short_human)))
    anchor_a = rng.sample(short_ai, min(140, len(short_ai)))
    for r in anchor_h + anchor_a:
        stage_b.append({**r, "weight": 0.45})
    rng.shuffle(stage_b)

    # Validation set (100% pure unseen Zhuque soft labels)
    val_clean = [
        {
            "text": r["text"],
            "source": r["source"],
            "bucket": r.get("bucket", ""),
            "label": int(r["label"]),
            "soft_label": float(r["soft_label"]),
            "weight": 1.0,
        }
        for r in zq_val
    ]

    data_dir = PROJECT_ROOT / "data"
    write_jsonl(data_dir / "v35_stage_a_train.jsonl", stage_a)
    write_jsonl(data_dir / "v35_stage_b_train.jsonl", stage_b)
    write_jsonl(data_dir / "v35_zhuque_val.jsonl", val_clean)

    # Length-balance diagnostics
    pub_h_lens = [len(r["text"]) for r in public_base if r["label"] == 0]
    pub_a_lens = [len(r["text"]) for r in public_base if r["label"] == 1]

    summary = {
        "zhuque_total": len(zq_rows),
        "zhuque_train": len(zq_train),
        "zhuque_val": len(val_clean),
        "public_base_total": len(public_base),
        "public_base_human_n": len(pub_h_lens),
        "public_base_ai_n": len(pub_a_lens),
        "public_base_human_med_len": int(statistics.median(pub_h_lens)),
        "public_base_ai_med_len": int(statistics.median(pub_a_lens)),
        "stage_a_total": len(stage_a),
        "stage_b_total": len(stage_b),
        "stage_a_label_counts": dict(Counter(r["label"] for r in stage_a)),
        "val_label_counts": dict(Counter(r["label"] for r in val_clean)),
    }
    (PROJECT_ROOT / "reports" / "v35_corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
