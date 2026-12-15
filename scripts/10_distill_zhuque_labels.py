"""Collect length-matched Tencent Zhuque soft labels for proxy detector distillation.

Design:
- Strict zero-leakage guard: excludes ALL 4 user held-out papers AND all 36 benchmark_test.jsonl items.
- Length-matched sampling (100–320 chars per paragraph, plus a small batch of 2-para merged windows)
  to directly eliminate the length shortcut discovered in V3 public-only RoBERTa.
- Hard Makers token budget cap (`--budget`, default 155,000 tokens) + SHA-1 disk cache (`reports/zhuque_cache.jsonl`).
- Writes incremental distillation dataset to `data/zhuque_distill_labels.jsonl`.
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
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.zhuque_client import ZhuqueBudgetExceededError, ZhuqueClient

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])")


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def build_forbidden_set() -> tuple[set[str], list[str]]:
    """Collect hashes & 40-char fingerprints of all held-out user papers + benchmark_test."""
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


def slice_natural_paragraph(text: str, min_len: int = 105, max_len: int = 310, rng: random.Random | None = None) -> str | None:
    """Extract a clean natural paragraph or contiguous sentence span inside [min_len, max_len]."""
    text = text.strip()
    if min_len <= len(text) <= max_len:
        return text

    # First try existing newline-separated paragraphs
    paras = [p.strip() for p in re.split(r"\n+", text) if min_len <= len(p.strip()) <= max_len]
    if paras:
        return (rng.choice(paras) if rng else paras[0])

    # Fallback: build contiguous sentence chunk
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    if not sents:
        return None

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
    return rng.choice(chunks) if rng else chunks[0]


def select_candidates(seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    forb_hashes, forb_fps = build_forbidden_set()
    seen_hashes: set[str] = set()

    v3_proxy = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "v3_proxy_labels.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    v3_body = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v3_human_academic_body.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]
    sft_rows = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "sft_train.jsonl", "r", encoding="utf-8") if l.strip()
    ]

    def try_take(items: list[tuple[str, str, int]], limit: int, min_len: int = 105, max_len: int = 310) -> list[dict[str, Any]]:
        rng.shuffle(items)
        out: list[dict[str, Any]] = []
        for raw_text, src, orig_lbl in items:
            if len(out) >= limit:
                break
            cand = slice_natural_paragraph(raw_text, min_len=min_len, max_len=max_len, rng=rng)
            if not cand:
                continue
            if is_forbidden(cand, forb_hashes, forb_fps):
                continue
            h = _text_hash(cand)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            out.append({"text": cand, "source": src, "orig_label": orig_lbl, "bucket": src.split(":")[0]})
        return out

    # Bucket 1: CSL Pre-2022 academic human (STEM + Humanities/Social Science)
    csl_items = [
        (r["text"], f"csl_human:{r.get('source', 'csl')}", 0)
        for r in v3_body
        if str(r.get("source", "")).startswith("csl_")
    ]
    # Bucket 2: MNBVC GovReport formal policy human (closest to 习概/思政 essays)
    gov_items = [(r["text"], "gov_human:mnbvc_gov", 0) for r in v3_body if r.get("source") == "mnbvc_gov"]
    # Bucket 3: Human news/essays from Anx & RealDet
    gen_human_items = [
        (r["text"], f"gen_human:{r['source']}", 0)
        for r in v3_proxy
        if int(r["label"]) == 0 and r["source"] in ("anx_h_thucnews", "realdet_human_Human", "anx_h_Human", "anx_h_hc3_human")
    ]
    # Bucket 4: Frontier LLM 2025-2026 paragraph slices (GPT-5, GPT-4.1, DeepSeek-V3.2, Claude-4.5, Gemini-2.5, Qwen-Max, Kimi-K2)
    frontier_sources = {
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
    frontier_items = [(r["text"], f"frontier_ai:{r['source']}", 1) for r in v3_proxy if r["source"] in frontier_sources]

    # Bucket 5: Rewrite / polish / de-AI slices (C2/C3/C4) + RealDet GPT-4o
    rewrite_ai_items = [
        (r["text"], f"rewrite_ai:{r['source']}", 1)
        for r in v3_proxy
        if r["source"] in ("anx_C2", "anx_C3", "anx_C4", "realdet_ai_4o")
    ]

    # Bucket 6: SFT train academic pairs (both AI source & human ref, strictly non-benchmark)
    sft_ai_items = [(r["source_para"], "sft_train_ai:source", 1) for r in sft_rows if r.get("source_para")]
    sft_human_items = [(r["human_ref"], "sft_train_human:ref", 0) for r in sft_rows if r.get("human_ref")]

    # Balanced selection (~510 total single paragraphs, mean ~190 chars -> ~160k tokens)
    selected: list[dict[str, Any]] = []
    selected.extend(try_take(csl_items, 110, min_len=120, max_len=300))
    selected.extend(try_take(gov_items, 65, min_len=110, max_len=310))
    selected.extend(try_take(gen_human_items, 55, min_len=110, max_len=300))
    selected.extend(try_take(frontier_items, 130, min_len=115, max_len=300))
    selected.extend(try_take(rewrite_ai_items, 90, min_len=115, max_len=300))
    selected.extend(try_take(sft_ai_items, 35, min_len=105, max_len=310))
    selected.extend(try_take(sft_human_items, 25, min_len=105, max_len=310))

    # Interleave deterministically so even if budget stops early, every bucket is evenly represented!
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for row in selected:
        by_bucket.setdefault(row["bucket"], []).append(row)
    interleaved: list[dict[str, Any]] = []
    keys = sorted(by_bucket.keys())
    idx = 0
    while True:
        added = False
        for k in keys:
            if idx < len(by_bucket[k]):
                interleaved.append(by_bucket[k][idx])
                added = True
        if not added:
            break
        idx += 1

    return interleaved


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill Tencent Zhuque soft labels within strict token budget")
    parser.add_argument("--budget", type=int, default=155_000, help="Hard max new billable tokens for this run")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent HTTP worker threads")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = PROJECT_ROOT / "data" / "zhuque_distill_labels.jsonl"
    rep_path = PROJECT_ROOT / "reports" / "zhuque_distill_summary.json"

    candidates = select_candidates(seed=args.seed)
    print(
        f"[Distill] Selected {len(candidates)} length-matched zero-leakage candidates "
        f"(med_len={int(statistics.median(len(c['text']) for c in candidates))}, "
        f"total_chars={sum(len(c['text']) for c in candidates)}, workers={args.workers})",
        flush=True,
    )

    client = ZhuqueClient(max_tokens_budget=args.budget, min_interval_sec=0.05)
    labeled: list[dict[str, Any]] = []

    # Load any already-written rows in out_path to avoid duplicates if resumed
    existing_map: dict[str, dict[str, Any]] = {}
    if out_path.exists():
        for line in open(out_path, "r", encoding="utf-8"):
            if line.strip():
                try:
                    r = json.loads(line)
                    existing_map[_text_hash(r["text"])] = r
                except Exception:
                    continue

    pending: list[dict[str, Any]] = []
    for item in candidates:
        h = _text_hash(item["text"])
        if h in existing_map:
            labeled.append(existing_map[h])
        else:
            pending.append(item)

    print(f"[Distill] Already labeled={len(labeled)}, pending={len(pending)}", flush=True)

    file_lock = threading.Lock()
    stop_event = threading.Event()
    budget_hit = False

    def score_one(item: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal budget_hit
        if stop_event.is_set():
            return None
        try:
            resp = client.classify(item["text"], is_merge=False)
        except ZhuqueBudgetExceededError:
            budget_hit = True
            stop_event.set()
            return None

        segs = resp.get("segment_labels") or []
        seg_label = int(max(segs, key=lambda s: float(s.get("conf", 0.0))).get("label", 0)) if segs else 0
        conf = float(resp.get("softmax_confidence", 0.0))
        rec = {
            "text": item["text"],
            "source": item["source"],
            "bucket": item["bucket"],
            "orig_label": int(item["orig_label"]),
            "zhuque_label": seg_label,
            "zhuque_conf": round(conf, 4),
            "label": 1 if conf >= 0.5 else 0,
            "soft_label": round(conf, 4),
            "char_len": len(item["text"]),
        }
        with file_lock:
            labeled.append(rec)
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (len(labeled) % 50) == 0:
                print(
                    f"  [Progress] labeled={len(labeled)}/{len(candidates)} | "
                    f"billed={client.session_billed_tokens}/{args.budget} | cache_hits={client.session_cache_hits}",
                    flush=True,
                )
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(score_one, it) for it in pending]
        for fut in concurrent.futures.as_completed(futs):
            fut.result()

    # Rewrite deduplicated clean output file
    dedup: dict[str, dict[str, Any]] = {}
    for r in labeled:
        dedup[_text_hash(r["text"])] = r
    final_rows = list(dedup.values())
    with open(out_path, "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Summary stats
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for r in final_rows:
        by_bucket.setdefault(r["bucket"], []).append(r)

    bucket_stats = {}
    for b, rows in sorted(by_bucket.items()):
        confs = [r["zhuque_conf"] for r in rows]
        lens = [r["char_len"] for r in rows]
        bucket_stats[b] = {
            "n": len(rows),
            "med_len": int(statistics.median(lens)),
            "zhuque_mean": round(statistics.mean(confs), 4),
            "zhuque_median": round(statistics.median(confs), 4),
            "ai_ge_0.5_rate": round(sum(c >= 0.5 for c in confs) / len(confs), 4),
            "orig_ai_rate": round(sum(r["orig_label"] == 1 for r in rows) / len(rows), 4),
        }

    summary = {
        "total_labeled": len(final_rows),
        "budget_hit": budget_hit,
        "usage": client.usage_summary(),
        "label_counts_at_0.5": dict(Counter(r["label"] for r in final_rows)),
        "bucket_stats": bucket_stats,
        "output_file": str(out_path),
    }
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
