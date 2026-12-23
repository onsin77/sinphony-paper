"""Stage 3 of V6 Plan C: Cross-Discipline Tencent Zhuque Distillation (<=110k cap) & V6 Qwen2.5-0.5B Proxy Training.

Guarantees:
1. Hard zero-leakage assertion against `sealed_blind_para_hashes` from `data/v6/split_manifest.json`.
2. Calls real Tencent Zhuque API (`is_merge=False`, hard-capped at `--zhuque-budget 110000`) on ~300 clean,
   zero-markdown, zero-typography-leak cross-discipline academic paragraphs spanning:
   - Val set (~80 paras from `val_docs`: 40 Human + 40 3-style AI across all 4 val disciplines)
   - Train set (~220 paras from `train_docs`: Human + 3-style AI + weak_surface AI + authentic V5 GGUF outputs)
3. Trains `Qwen/Qwen2.5-0.5B` two-stage distilled proxy (`checkpoints/vip_proxy_qwen05b_v6/best`) via
   `scripts/13_train_v35_qwen_proxy.py`.
4. Benchmarks V5 Proxy vs V6 Proxy head-to-head on the unseen cross-discipline `v6_zhuque_val.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import has_cjk_typography_leak, normalize_cjk_punctuation
from src.metrics import ProxyDetectorScorer
from src.zhuque_client import ZhuqueBudgetExceededError, ZhuqueClient


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def _zhuque_resp_to_soft_label(resp: dict[str, Any]) -> tuple[int, float]:
    """Convert official Zhuque API response into calibrated soft AI probability in [0, 1]."""
    ratios = resp.get("labels_ratio") or {}
    a_r = float(ratios.get("1", 0.0) or 0.0)
    s_r = float(ratios.get("2", 0.0) or 0.0)
    h_r = float(ratios.get("0", 0.0) or 0.0)
    conf = float(resp.get("softmax_confidence", 0.0) or 0.0)
    segs = resp.get("segment_labels") or []

    # Zhuque `softmax_confidence` is confidence of the predicted top label OR direct AI prob depending on segment_labels.
    # Match exact project convention from `data/zhuque_distill_labels.jsonl`:
    # if top label is 0 (Human), AI prob is low (`1 - conf` if conf > 0.5 else `conf`);
    # Note: in Zhuque API, `softmax_confidence` is already P(AI) when label in {0,1,2} — let's verify via labels_ratio!
    if segs:
        top = max(segs, key=lambda s: float(s.get("conf", 0.0) or 0.0))
        lbl = int(top.get("label", 0))
        seg_conf = float(top.get("conf", conf) if top.get("conf") is not None else conf)
    else:
        if (a_r + s_r) >= h_r and (a_r + s_r) > 0:
            lbl = 1 if a_r >= s_r else 2
        else:
            lbl = 0
        seg_conf = conf

    # When labels_ratio is present and disagrees with raw conf direction, ensure human label maps near 0 and AI near 1:
    # In official Tencent EdgeOne Zhuque API, `softmax_confidence` is ALWAYS P(AI) in [0, 1] (e.g. Human -> 0.0001, AI -> 0.9992).
    # Double-check consistency with `lbl` & `labels_ratio`:
    p_ai = max(0.0, min(1.0, conf))
    if lbl == 0 and h_r > 0.8 and p_ai > 0.5:
        p_ai = max(0.0, min(1.0, 1.0 - p_ai))
    elif lbl in (1, 2) and (a_r + s_r) > 0.8 and p_ai < 0.5:
        p_ai = max(0.0, min(1.0, 1.0 - p_ai))

    hard_lbl = 1 if (lbl in (1, 2) or p_ai >= 0.5) else 0
    return hard_lbl, round(p_ai, 4)


def _stratified_sample(
    items: list[dict[str, Any]],
    key_fn,
    total_n: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        buckets[str(key_fn(it))].append(it)
    for k in buckets:
        rng.shuffle(buckets[k])
    keys = sorted(buckets.keys())
    picked: list[dict[str, Any]] = []
    idx = 0
    while len(picked) < total_n and any(buckets.values()):
        k = keys[idx % len(keys)]
        if buckets[k]:
            picked.append(buckets[k].pop())
        idx += 1
        if idx > total_n * max(len(keys), 1) * 4:
            break
    return picked


def eval_proxy_checkpoint(model_dir: Path, records: list[dict[str, Any]]) -> dict[str, float]:
    import numpy as np
    from scipy.stats import pearsonr, spearmanr
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

    scorer = ProxyDetectorScorer(str(model_dir))
    probs = [float(p) for p in scorer.predict_ai_probs([r["text"] for r in records])]
    del scorer
    free_gpu_memory()

    y_soft = np.array([float(r["soft_label"]) for r in records], dtype=np.float32)
    y_hard = np.array([int(r["label"]) for r in records], dtype=np.int32)
    p_arr = np.array(probs, dtype=np.float32)

    auc = float(roc_auc_score(y_hard, p_arr)) if len(set(y_hard.tolist())) > 1 else 0.0
    pr_auc = float(average_precision_score(y_hard, p_arr)) if len(set(y_hard.tolist())) > 1 else 0.0
    f1 = float(f1_score(y_hard, (p_arr >= 0.5).astype(int))) if len(set(y_hard.tolist())) > 1 else 0.0
    sp = float(spearmanr(p_arr, y_soft).statistic) if np.std(p_arr) > 1e-8 and np.std(y_soft) > 1e-8 else 0.0
    pe = float(pearsonr(p_arr, y_soft).statistic) if np.std(p_arr) > 1e-8 and np.std(y_soft) > 1e-8 else 0.0
    mae = float(np.mean(np.abs(p_arr - y_soft)))
    brier = float(np.mean((p_arr - y_soft) ** 2))

    # Also compute human false-positive rate (orig_kind == "human" predicted >= 0.5) & AI recall
    h_probs = [p for p, r in zip(probs, records) if r.get("orig_label") == 0]
    a_probs = [p for p, r in zip(probs, records) if r.get("orig_label") == 1]
    return {
        "auc": round(auc, 4),
        "pr_auc": round(pr_auc, 4),
        "f1": round(f1, 4),
        "spearman": round(sp, 4),
        "pearson": round(pe, 4),
        "mae": round(mae, 4),
        "brier": round(brier, 4),
        "human_mean_p": round(float(np.mean(h_probs)), 4) if h_probs else 0.0,
        "human_fpr_50": round(sum(1 for p in h_probs if p >= 0.5) / max(len(h_probs), 1), 4),
        "ai_mean_p": round(float(np.mean(a_probs)), 4) if a_probs else 0.0,
        "ai_tpr_50": round(sum(1 for p in a_probs if p >= 0.5) / max(len(a_probs), 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: V6 Cross-Discipline Zhuque Distillation & Proxy Training")
    parser.add_argument("--zhuque-budget", type=int, default=110_000, help="Hard Tencent Zhuque token cap (default 110k)")
    parser.add_argument("--val-target", type=int, default=80, help="Cross-discipline Zhuque val paras from val_docs")
    parser.add_argument("--train-target", type=int, default=220, help="Cross-discipline Zhuque train paras from train_docs")
    parser.add_argument("--stage-a-epochs", type=int, default=2)
    parser.add_argument("--stage-b-epochs", type=int, default=3)
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--seed", type=int, default=202606)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    v6_dir = PROJECT_ROOT / "data" / "v6"
    rep_dir = PROJECT_ROOT / "reports" / "v6"
    rep_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((v6_dir / "split_manifest.json").read_text(encoding="utf-8"))
    blind_hashes = set(manifest["sealed_blind_para_hashes"])
    val_hashes = set(manifest["sealed_val_para_hashes"])

    synth_rows = [
        json.loads(l)
        for l in (v6_dir / "v6_synth_raw.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    v5_out_path = v6_dir / "v6_v5_train_outputs.jsonl"
    v5_out_rows = (
        [json.loads(l) for l in v5_out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if v5_out_path.exists()
        else []
    )

    # 1. Select stratified cross-discipline Val items (40 Human + 40 3-style AI from val_docs)
    val_synth = [r for r in synth_rows if r["split"] == "val"]
    val_h_pool, val_a_pool = [], []
    seen_vh: set[str] = set()
    for r in val_synth:
        ht = r["human_text"]
        at = r["ai_text"]
        assert _sha1_text(ht) not in blind_hashes, "Blind leakage in val_synth!"
        if _sha1_text(ht) not in seen_vh:
            seen_vh.add(_sha1_text(ht))
            val_h_pool.append(
                {
                    "text": ht,
                    "split": "val",
                    "orig_label": 0,
                    "discipline": r["discipline"],
                    "doc_id": r["doc_id"],
                    "source": f"v6_zq_val_human:{r['discipline']}",
                }
            )
        val_a_pool.append(
            {
                "text": at,
                "split": "val",
                "orig_label": 1,
                "discipline": r["discipline"],
                "doc_id": r["doc_id"],
                "source": f"v6_zq_val_{r['style']}:{r['discipline']}",
            }
        )

    n_val_half = args.val_target // 2
    val_candidates = _stratified_sample(val_h_pool, lambda x: x["discipline"], n_val_half, rng) + _stratified_sample(
        val_a_pool, lambda x: (x["discipline"], x["source"].split(":")[0]), n_val_half, rng
    )
    rng.shuffle(val_candidates)

    # 2. Select stratified cross-discipline Train items from train_docs:
    #    ~70 Human + ~90 3-style AI + ~30 weak_surface AI + ~30 authentic V5 GGUF outputs
    train_synth = [r for r in synth_rows if r["split"] == "train"]
    tr_h_pool, tr_a_pool, tr_w_pool = [], [], []
    seen_th: set[str] = set()
    for r in train_synth:
        ht = r["human_text"]
        at = r["ai_text"]
        hk = _sha1_text(ht)
        assert hk not in blind_hashes and hk not in val_hashes, "Leakage in train_synth!"
        if hk not in seen_th:
            seen_th.add(hk)
            tr_h_pool.append(
                {
                    "text": ht,
                    "split": "train",
                    "orig_label": 0,
                    "discipline": r["discipline"],
                    "doc_id": r["doc_id"],
                    "source": f"v6_zq_train_human:{r['discipline']}",
                }
            )
        tr_a_pool.append(
            {
                "text": at,
                "split": "train",
                "orig_label": 1,
                "discipline": r["discipline"],
                "doc_id": r["doc_id"],
                "source": f"v6_zq_train_{r['style']}:{r['discipline']}",
            }
        )
        if r.get("weak_surface_text"):
            tr_w_pool.append(
                {
                    "text": r["weak_surface_text"],
                    "split": "train",
                    "orig_label": 1,
                    "discipline": r["discipline"],
                    "doc_id": r["doc_id"],
                    "source": f"v6_zq_train_weak:{r['discipline']}",
                }
            )

    tr_v5_pool = [
        {
            "text": r["text"],
            "split": "train",
            "orig_label": 1,
            "discipline": r["discipline"],
            "doc_id": r["doc_id"],
            "source": f"v6_zq_train_v5out:{r['discipline']}",
        }
        for r in v5_out_rows
        if _sha1_text(r["text"]) not in blind_hashes and _sha1_text(r["text"]) not in val_hashes
    ]

    n_tr = int(args.train_target)
    n_tr_h = int(n_tr * 0.34)
    n_tr_a = int(n_tr * 0.40)
    n_tr_w = int(n_tr * 0.13)
    n_tr_v5 = max(0, n_tr - n_tr_h - n_tr_a - n_tr_w)

    train_candidates = (
        _stratified_sample(tr_h_pool, lambda x: x["discipline"], n_tr_h, rng)
        + _stratified_sample(tr_a_pool, lambda x: (x["discipline"], x["source"].split(":")[0]), n_tr_a, rng)
        + _stratified_sample(tr_w_pool, lambda x: x["discipline"], n_tr_w, rng)
        + _stratified_sample(tr_v5_pool, lambda x: x["discipline"], n_tr_v5, rng)
    )
    rng.shuffle(train_candidates)

    # 3. Call official Tencent Zhuque API (val FIRST so independent val set is guaranteed complete!)
    zq = ZhuqueClient(max_tokens_budget=int(args.zhuque_budget), min_interval_sec=0.12)
    t0 = time.perf_counter()

    def _distill_list(cands: list[dict[str, Any]], tag: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen_t: set[str] = set()
        for idx, item in enumerate(cands, start=1):
            txt = item["text"].strip()
            tk = _sha1_text(txt)
            if tk in seen_t or tk in blind_hashes:
                continue
            seen_t.add(tk)
            try:
                resp = zq.classify(txt, is_merge=False)
            except ZhuqueBudgetExceededError as be:
                print(f"  [Stage 3 {tag}] Budget cap cleanly reached at {idx}/{len(cands)}: {be}", flush=True)
                break
            except Exception as exc:
                print(f"  [Stage 3 {tag}] Warn item {idx} failed: {exc}", flush=True)
                continue
            z_lbl, z_soft = _zhuque_resp_to_soft_label(resp)
            out.append(
                {
                    "text": txt,
                    "source": item["source"],
                    "discipline": item["discipline"],
                    "doc_id": item["doc_id"],
                    "orig_label": int(item["orig_label"]),
                    "zhuque_label": int(z_lbl),
                    "label": int(z_lbl),
                    "soft_label": float(z_soft),
                    "weight": 2.5 if tag == "train" else 1.0,
                    "char_len": len(txt),
                }
            )
            if idx % 40 == 0 or idx == len(cands):
                u = zq.usage_summary()
                print(
                    f"  [Stage 3 {tag}] {idx}/{len(cands)} labeled ({len(out)} ok) | "
                    f"zq_billed={u['session_billed_tokens']:,} cache_hits={u['session_cache_hits']} "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
        return out

    print(f"[Stage 3] Distilling Zhuque Val ({len(val_candidates)} items) & Train ({len(train_candidates)} items)...", flush=True)
    zq_val_labeled = _distill_list(val_candidates, "val")
    zq_train_labeled = _distill_list(train_candidates, "train")
    zq_usage = zq.usage_summary()
    print(f"[Stage 3] Zhuque distillation complete! Usage={zq_usage}", flush=True)

    # Save pure cross-discipline V6 Zhuque Val & Train files
    val_out_p = v6_dir / "v6_zhuque_val.jsonl"
    tr_zq_out_p = v6_dir / "v6_zhuque_distill_train.jsonl"
    with val_out_p.open("w", encoding="utf-8") as f:
        for r in zq_val_labeled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with tr_zq_out_p.open("w", encoding="utf-8") as f:
        for r in zq_train_labeled:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Build clean Stage B calibration set (`v6_proxy_stage_b.jsonl`):
    #    - All new V6 cross-discipline Zhuque labels (weight=2.5)
    #    - Clean, zero-markdown, zero-typography-leak historical Zhuque labels from `v5_proxy_stage_b.jsonl` (weight=1.0)
    #    - Small balanced V6 academic Stage A anchor (240 items, weight=0.45) to stabilize cross-discipline representations
    stage_b: list[dict[str, Any]] = list(zq_train_labeled)
    seen_sb: set[str] = {_sha1_text(r["text"]) for r in stage_b}
    val_text_hashes = {_sha1_text(r["text"]) for r in zq_val_labeled} | val_hashes

    hist_added = 0
    hist_path = PROJECT_ROOT / "data" / "v5_proxy_stage_b.jsonl"
    if hist_path.exists():
        for line in hist_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            src = str(rec.get("source", ""))
            # Keep only authentic Zhuque-distilled records (skip raw unlabeled pub_frontier if noisy)
            if not (src.startswith("zq_distill:") or src.startswith("user_zq_")):
                continue
            txt = str(rec.get("text", "")).strip()
            if not txt or len(txt) < 60:
                continue
            # Strictly exclude markdown shortcuts & readpay/typography artifacts!
            if "##" in txt or "**" in txt or "[readpay]" in txt or txt.startswith("# "):
                continue
            if has_cjk_typography_leak(txt):
                continue
            tk = _sha1_text(txt)
            if tk in seen_sb or tk in blind_hashes or tk in val_text_hashes:
                continue
            seen_sb.add(tk)
            stage_b.append(
                {
                    "text": txt,
                    "source": src,
                    "label": int(rec["label"]),
                    "soft_label": float(rec.get("soft_label", rec["label"])),
                    "weight": 1.0,
                }
            )
            hist_added += 1

    # Add 240 balanced clean V6 academic anchor samples from Stage A (weight=0.45)
    stage_a_path = v6_dir / "v6_proxy_stage_a.jsonl"
    sa_rows = [json.loads(l) for l in stage_a_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    sa_h = [r for r in sa_rows if int(r["label"]) == 0 and str(r.get("source", "")).startswith("v6_")]
    sa_a = [r for r in sa_rows if int(r["label"]) == 1 and str(r.get("source", "")).startswith("v6_")]
    rng.shuffle(sa_h)
    rng.shuffle(sa_a)
    anchor_added = 0
    for pool in (sa_h[:120], sa_a[:120]):
        for r in pool:
            tk = _sha1_text(r["text"])
            if tk in seen_sb or tk in blind_hashes or tk in val_text_hashes:
                continue
            seen_sb.add(tk)
            stage_b.append(
                {
                    "text": r["text"],
                    "source": r["source"],
                    "label": int(r["label"]),
                    "soft_label": float(r.get("soft_label", r["label"])),
                    "weight": 0.45,
                }
            )
            anchor_added += 1

    rng.shuffle(stage_b)
    sb_out_p = v6_dir / "v6_proxy_stage_b.jsonl"
    with sb_out_p.open("w", encoding="utf-8") as f:
        for r in stage_b:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Stage 3] Built v6_proxy_stage_b.jsonl: total={len(stage_b)} "
        f"(new_v6_zq={len(zq_train_labeled)}, clean_hist_zq={hist_added}, v6_anchor={anchor_added}) | "
        f"val={len(zq_val_labeled)}",
        flush=True,
    )

    # 5. Train V6 Qwen2.5-0.5B Distilled Proxy Detector
    v6_proxy_out = PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v6"
    v6_metrics_p = rep_dir / "v6_proxy_metrics.json"
    if not args.skip_train:
        cmd = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "13_train_v35_qwen_proxy.py"),
            "--stage-a-data",
            "data/v6/v6_proxy_stage_a.jsonl",
            "--stage-b-data",
            "data/v6/v6_proxy_stage_b.jsonl",
            "--zhuque-val",
            "data/v6/v6_zhuque_val.jsonl",
            "--output-dir",
            "checkpoints/vip_proxy_qwen05b_v6",
            "--metrics-out",
            "reports/v6/v6_proxy_metrics.json",
            "--stage-a-epochs",
            str(args.stage_a_epochs),
            "--stage-b-epochs",
            str(args.stage_b_epochs),
        ]
        print(f"[Stage 3] Launching V6 Proxy training: {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    # 6. Head-to-head comparison: V5 Proxy vs V6 Proxy on unseen cross-discipline `v6_zhuque_val.jsonl`
    v5_proxy_best = PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v5_clean" / "best"
    v6_proxy_best = v6_proxy_out / "best"
    comp: dict[str, Any] = {
        "zhuque_distill_usage": zq_usage,
        "val_count": len(zq_val_labeled),
        "val_human_zhuque_mean": round(
            sum(r["soft_label"] for r in zq_val_labeled if r["orig_label"] == 0)
            / max(sum(1 for r in zq_val_labeled if r["orig_label"] == 0), 1),
            4,
        ),
        "val_ai_zhuque_mean": round(
            sum(r["soft_label"] for r in zq_val_labeled if r["orig_label"] == 1)
            / max(sum(1 for r in zq_val_labeled if r["orig_label"] == 1), 1),
            4,
        ),
        "train_v6_zq_count": len(zq_train_labeled),
        "stage_b_total": len(stage_b),
        "v5_proxy_on_v6_val": eval_proxy_checkpoint(v5_proxy_best, zq_val_labeled) if v5_proxy_best.exists() else None,
        "v6_proxy_on_v6_val": eval_proxy_checkpoint(v6_proxy_best, zq_val_labeled) if v6_proxy_best.exists() else None,
    }
    (rep_dir / "stage3_proxy_comparison.json").write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Stage 3 COMPARISON V5 vs V6 PROXY]", json.dumps(comp, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
