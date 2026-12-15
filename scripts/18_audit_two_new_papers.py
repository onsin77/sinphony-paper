"""Audit two user-provided AI papers before & after V4 Dual-Engine de-AI on Tencent Zhuque (para + whole-doc) & V4 Proxy."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory

configure_environment(PROJECT_ROOT)

from src.metrics import ProxyDetectorScorer, compute_burstiness, compute_cliche_stats
from src.zhuque_client import ZhuqueClient


def extract_body_paragraphs(docx_path: Path) -> list[str]:
    doc = Document(str(docx_path))
    out: list[str] = []
    for p in doc.paragraphs:
        txt = (p.text or "").strip()
        if len(txt) < 55:
            continue
        st = (p.style.name if p.style else "") or ""
        if any(k in st for k in ("Heading", "Title", "Caption")):
            continue
        if txt.startswith(("参考文献", "致谢", "关键词：")) and len(txt) < 80:
            continue
        if txt.startswith("[") and "]" in txt[:6]:
            continue
        out.append(txt)
    return out


def score_docx_zhuque_and_v4(
    label: str,
    docx_path: Path,
    zq: ZhuqueClient,
    v4_proxy: ProxyDetectorScorer,
) -> dict[str, Any]:
    paras = extract_body_paragraphs(docx_path)
    full_doc_text = "\n".join(paras)

    # 1. Per-paragraph Zhuque (4-worker concurrent, is_merge=False)
    p_confs = [0.0] * len(paras)
    p_lbls = [0] * len(paras)

    def _one(it: tuple[int, str]) -> tuple[int, float, int]:
        i, txt = it
        r = zq.classify(txt, is_merge=False)
        segs = r.get("segment_labels") or []
        l = int(max(segs, key=lambda s: float(s.get("conf", 0.0))).get("label", 0)) if segs else 0
        return i, float(r.get("softmax_confidence", 0.0)), l

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i, c, l in pool.map(_one, enumerate(paras)):
            p_confs[i] = c
            p_lbls[i] = l

    # 2. Whole-document merged Zhuque (is_merge=True, mimics web UI whole-doc detection!)
    whole_resp = zq.classify(full_doc_text, is_merge=True)
    whole_ratio = whole_resp.get("labels_ratio") or {}

    # 3. Local V4 Dual Proxy (single para + 2-para windows)
    v4_p = v4_proxy.predict_ai_probs(paras)
    wins = [paras[i] + "\n" + paras[i + 1] for i in range(len(paras) - 1)]
    v4_w = v4_proxy.predict_ai_probs(wins) if wins else []

    bursts = [compute_burstiness(t)["burstiness_cv"] for t in paras]
    cliches = [compute_cliche_stats(t)["cliche_per_100chars"] for t in paras]
    n = max(len(paras), 1)

    return {
        "label": label,
        "file": str(docx_path),
        "n_paras": len(paras),
        "total_chars": sum(len(t) for t in paras),
        "zq_para_mean": round(statistics.mean(p_confs), 4),
        "zq_para_median": round(statistics.median(p_confs), 4),
        "zq_para_human_rate(0)": round(sum(l == 0 for l in p_lbls) / n, 4),
        "zq_para_suspected_rate(2)": round(sum(l == 2 for l in p_lbls) / n, 4),
        "zq_para_ai_rate(1)": round(sum(l == 1 for l in p_lbls) / n, 4),
        "zq_para_pass_rate(<0.5)": round(sum(c < 0.5 for c in p_confs) / n, 4),
        "zq_whole_softmax_conf": round(float(whole_resp.get("softmax_confidence", 0.0)), 4),
        "zq_whole_human_ratio(0)": round(float(whole_ratio.get("0", 0.0)), 4),
        "zq_whole_suspected_ratio(2)": round(float(whole_ratio.get("2", 0.0)), 4),
        "zq_whole_ai_ratio(1)": round(float(whole_ratio.get("1", 0.0)), 4),
        "v4_para_mean": round(statistics.mean(v4_p), 4),
        "v4_2para_win_mean": round(statistics.mean(v4_w), 4) if v4_w else 0.0,
        "burstiness_cv": round(statistics.mean(bursts), 3),
        "cliche_per_100c": round(statistics.mean(cliches), 3),
        "per_para_zq": [round(x, 4) for x in p_confs],
        "per_para_v4": [round(x, 4) for x in v4_p],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Zhuque + V4 audit on two user AI docx papers")
    parser.add_argument("--mode", choices=["baseline", "compare"], default="baseline")
    parser.add_argument("--budget", type=int, default=40_000)
    args = parser.parse_args()

    raw_dir = Path(os.environ.get("SINPHONY_EVAL_DIR", str(PROJECT_ROOT / "user_data" / "eval_papers")))
    src_llm = raw_dir / "大语言模型综述_课程论文_v4.docx"
    src_lychee = raw_dir / "乡村产业振兴_高州荔枝_课程论文_终稿.docx"
    out_llm = PROJECT_ROOT / "exports" / "大语言模型综述_V4双引擎降AI版.docx"
    out_lychee = PROJECT_ROOT / "exports" / "乡村产业振兴_高州荔枝_V4双引擎降AI版.docx"

    zq = ZhuqueClient(max_tokens_budget=args.budget, min_interval_sec=0.05)
    v4 = ProxyDetectorScorer(str(PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v4_dual" / "best"))

    rows = []
    pairs = [("论文A_LLM综述_原稿", src_llm), ("论文B_高州荔枝_原稿", src_lychee)]
    if args.mode == "compare":
        pairs = [
            ("论文A_LLM综述_原稿", src_llm),
            ("论文A_LLM综述_V4降AI后", out_llm),
            ("论文B_高州荔枝_原稿", src_lychee),
            ("论文B_高州荔枝_V4降AI后", out_lychee),
        ]

    for lbl, fp in pairs:
        print(f"[Audit] Scoring {lbl} ({fp.name})...", flush=True)
        res = score_docx_zhuque_and_v4(lbl, fp, zq, v4)
        rows.append(res)
        brief = {k: v for k, v in res.items() if not k.startswith("per_para_")}
        print("  ->", json.dumps(brief, ensure_ascii=False), flush=True)

    del v4
    free_gpu_memory()

    rep_dir = PROJECT_ROOT / "reports"
    out_json = rep_dir / f"two_new_papers_{args.mode}.json"
    out_json.write_text(
        json.dumps({"mode": args.mode, "usage": zq.usage_summary(), "results": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.mode == "compare":
        md = [
            "# 两篇新 AI 课程论文：腾讯朱雀降 AI 前后对比实测报告（逐段 + 整篇合并双视角）",
            "",
            f"- 本轮实耗朱雀额度：`{zq.session_billed_tokens}` tokens（缓存命中 `{zq.session_cache_hits}` 次）",
            "",
            "## 1. 逐段检测（`is_merge=false`）与整篇合并检测（`is_merge=true`，模拟网页端整篇报告）总表",
            "",
            "| 论文与版本 | 正文段数 | 逐段朱雀均值↓ | 逐段中位数↓ | 逐段通过率(`<0.5`)↑ | 逐段明确AI↓ | **整篇朱雀置信度↓** | **整篇人工占比↑** | **整篇疑似AI** | **整篇明确AI↓** | 本地V4均值↓ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            md.append(
                f"| {r['label']} | {r['n_paras']} | {r['zq_para_mean']:.4f} | {r['zq_para_median']:.4f} | "
                f"**{r['zq_para_pass_rate(<0.5)']:.1%}** | {r['zq_para_ai_rate(1)']:.1%} | "
                f"**{r['zq_whole_softmax_conf']:.4f}** | **{r['zq_whole_human_ratio(0)']:.1%}** | "
                f"{r['zq_whole_suspected_ratio(2)']:.1%} | **{r['zq_whole_ai_ratio(1)']:.1%}** | {r['v4_para_mean']:.4f} |"
            )
        md_text = "\n".join(md) + "\n"
        (rep_dir / "two_new_papers_zhuque_before_after.md").write_text(md_text, encoding="utf-8")
        print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
