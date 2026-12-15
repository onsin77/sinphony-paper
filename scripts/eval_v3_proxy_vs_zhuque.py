"""Evaluate held-out V2 Proxy vs V3 Proxy vs Live Tencent Zhuque API (0 extra API tokens).

Compares:
- Old V2 proxy (`checkpoints/vip_proxy_roberta/best`, HC3-based)
- New V3 proxy (`checkpoints/vip_proxy_roberta_v3/best`, 8,178 multi-LLM + CSL/GovReport samples)
- External Tencent Zhuque (`@makers/zhuque-text`, read strictly from `reports/zhuque_cache.jsonl`)

Across:
- 4 held-out user papers (124 paragraphs, strictly excluded from V3 proxy training)
- 4 fixed 36-item benchmark sets (144 paragraphs)
"""

from __future__ import annotations

import json
import shutil
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory

configure_environment(PROJECT_ROOT)

from src.metrics import ProxyDetectorScorer
from src.zhuque_client import ZhuqueClient


def load_txt_paras(path: Path) -> list[str]:
    return [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if len(p.strip()) >= 45]


def summarize(probs: list[float]) -> dict[str, float]:
    n = max(len(probs), 1)
    return {
        "mean": round(statistics.mean(probs), 4),
        "median": round(statistics.median(probs), 4),
        "pass_rate": round(sum(p < 0.5 for p in probs) / n, 4),
    }


def safe_corr(x: list[float], y: list[float]) -> dict[str, float]:
    if len(x) < 3 or np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return {"spearman": 0.0, "pearson": 0.0}
    sp = float(spearmanr(x, y).statistic)
    pe = float(pearsonr(x, y).statistic)
    return {"spearman": round(sp, 4), "pearson": round(pe, 4)}


def main() -> None:
    rep_dir = PROJECT_ROOT / "reports"
    ud = PROJECT_ROOT / "user_data"

    # Archive V3 metrics clearly without losing V2 metrics
    latest_metrics = rep_dir / "proxy_detector_metrics.json"
    v3_metrics = rep_dir / "v3_proxy_detector_metrics.json"
    if latest_metrics.exists():
        meta = json.loads(latest_metrics.read_text(encoding="utf-8"))
        if "vip_proxy_roberta_v3" in str(meta.get("output_dir", "")):
            shutil.copy2(latest_metrics, v3_metrics)

    # Load exact same 8 datasets as run_zhuque_audit.py
    paper_ai_rows = [
        json.loads(l)
        for l in open(ud / "01_vip_reports" / "paper_merged_paragraphs.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]
    user_datasets: list[tuple[str, list[str]]] = [
        ("User_Human_Transformer (手写)", load_txt_paras(ud / "02_human_papers" / "transformer_human_clean.txt")),
        ("User_AI_Transformer (基于手写AI生成)", [r["text_word"] for r in paper_ai_rows]),
        ("User_Human_习概低空经济 (纯手写)", load_txt_paras(ud / "02_human_papers" / "xigai_low_altitude_clean.txt")),
        ("User_Gemini+降AI_潮州两创 (AI+skill)", load_txt_paras(ud / "08_bad_rewrites_and_other" / "chaozhou_gemini_deai_clean.txt")),
    ]

    bench_items = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "benchmark_test.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    eval_cache = json.loads((rep_dir / "eval_outputs_cache.json").read_text(encoding="utf-8"))
    bench_datasets: list[tuple[str, list[str]]] = [
        ("Bench_Original_AI", [it["source_para"] for it in bench_items]),
        ("Bench_Human_Ref", [it["human_ref"] for it in bench_items]),
        ("Bench_V1_DPO_Qwen2.5_3B(raw)", eval_cache["V1_DPO_Qwen2.5_3B(raw)"]),
        ("Bench_V2_GRPO_Qwen3_4B", eval_cache["V2_GRPO_Qwen3_4B"]),
    ]

    all_datasets = user_datasets + bench_datasets

    # 1. Read cached Zhuque scores (budget=1 prevents any accidental live API call)
    zq_client = ZhuqueClient(max_tokens_budget=1)
    zq_scores: dict[str, list[float]] = {}
    for name, paras in all_datasets:
        res = zq_client.classify_paragraphs(paras, is_merge=False)
        zq_scores[name] = [float(r["softmax_confidence"]) for r in res]
    assert zq_client.session_api_calls == 0, f"Unexpected live API calls: {zq_client.session_api_calls}"

    # 2. Score with V2 proxy
    print("[Eval] Scoring with V2 proxy (checkpoints/vip_proxy_roberta/best)...", flush=True)
    v2_scorer = ProxyDetectorScorer(str(PROJECT_ROOT / "checkpoints" / "vip_proxy_roberta" / "best"))
    v2_scores: dict[str, list[float]] = {name: v2_scorer.predict_ai_probs(paras) for name, paras in all_datasets}
    del v2_scorer
    free_gpu_memory()

    # 3. Score with V3 proxy
    print("[Eval] Scoring with V3 proxy (checkpoints/vip_proxy_roberta_v3/best)...", flush=True)
    v3_scorer = ProxyDetectorScorer(str(PROJECT_ROOT / "checkpoints" / "vip_proxy_roberta_v3" / "best"))
    v3_scores: dict[str, list[float]] = {name: v3_scorer.predict_ai_probs(paras) for name, paras in all_datasets}
    del v3_scorer
    free_gpu_memory()

    # 4. Aggregate per-dataset summaries
    rows: list[dict[str, Any]] = []
    for group_tag, dlist in (("user_heldout", user_datasets), ("benchmark", bench_datasets)):
        for name, paras in dlist:
            rows.append(
                {
                    "group": group_tag,
                    "name": name,
                    "n_paras": len(paras),
                    "zhuque": summarize(zq_scores[name]),
                    "v2_proxy": summarize(v2_scores[name]),
                    "v3_proxy": summarize(v3_scores[name]),
                }
            )

    # 5. Held-out discrimination metrics (strict zero overlap with V3 training data)
    h_trans = "User_Human_Transformer (手写)"
    a_trans = "User_AI_Transformer (基于手写AI生成)"
    h_xigai = "User_Human_习概低空经济 (纯手写)"

    y_pair = [0] * len(zq_scores[h_trans]) + [1] * len(zq_scores[a_trans])
    y_pure = [0] * len(zq_scores[h_xigai]) + [1] * len(zq_scores[a_trans])

    discrimination = {
        "transformer_ai_vs_human": {
            "zhuque_auc": round(float(roc_auc_score(y_pair, zq_scores[h_trans] + zq_scores[a_trans])), 4),
            "v2_proxy_auc": round(float(roc_auc_score(y_pair, v2_scores[h_trans] + v2_scores[a_trans])), 4),
            "v3_proxy_auc": round(float(roc_auc_score(y_pair, v3_scores[h_trans] + v3_scores[a_trans])), 4),
            "zhuque_delta": round(statistics.mean(zq_scores[a_trans]) - statistics.mean(zq_scores[h_trans]), 4),
            "v2_proxy_delta": round(statistics.mean(v2_scores[a_trans]) - statistics.mean(v2_scores[h_trans]), 4),
            "v3_proxy_delta": round(statistics.mean(v3_scores[a_trans]) - statistics.mean(v3_scores[h_trans]), 4),
        },
        "transformer_ai_vs_xigai_pure_human": {
            "zhuque_auc": round(float(roc_auc_score(y_pure, zq_scores[h_xigai] + zq_scores[a_trans])), 4),
            "v2_proxy_auc": round(float(roc_auc_score(y_pure, v2_scores[h_xigai] + v2_scores[a_trans])), 4),
            "v3_proxy_auc": round(float(roc_auc_score(y_pure, v3_scores[h_xigai] + v3_scores[a_trans])), 4),
            "zhuque_delta": round(statistics.mean(zq_scores[a_trans]) - statistics.mean(zq_scores[h_xigai]), 4),
            "v2_proxy_delta": round(statistics.mean(v2_scores[a_trans]) - statistics.mean(v2_scores[h_xigai]), 4),
            "v3_proxy_delta": round(statistics.mean(v3_scores[a_trans]) - statistics.mean(v3_scores[h_xigai]), 4),
        },
    }

    # 6. Agreement / correlation with Live Zhuque
    u_zq = [x for name, _ in user_datasets for x in zq_scores[name]]
    u_v2 = [x for name, _ in user_datasets for x in v2_scores[name]]
    u_v3 = [x for name, _ in user_datasets for x in v3_scores[name]]

    b_zq = [x for name, _ in bench_datasets for x in zq_scores[name]]
    b_v2 = [x for name, _ in bench_datasets for x in v2_scores[name]]
    b_v3 = [x for name, _ in bench_datasets for x in v3_scores[name]]

    correlations = {
        "user_4_papers_124_paras": {
            "v2_vs_zhuque": safe_corr(u_v2, u_zq),
            "v3_vs_zhuque": safe_corr(u_v3, u_zq),
        },
        "benchmark_144_paras": {
            "v2_vs_zhuque": safe_corr(b_v2, b_zq),
            "v3_vs_zhuque": safe_corr(b_v3, b_zq),
        },
        "all_268_paras": {
            "v2_vs_zhuque": safe_corr(u_v2 + b_v2, u_zq + b_zq),
            "v3_vs_zhuque": safe_corr(u_v3 + b_v3, u_zq + b_zq),
        },
    }

    payload = {
        "zhuque_live_calls_used": zq_client.session_api_calls,
        "zhuque_cache_hits": zq_client.session_cache_hits,
        "datasets": rows,
        "discrimination": discrimination,
        "correlations_vs_zhuque": correlations,
    }
    (rep_dir / "v3_proxy_vs_zhuque_comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Write Markdown report
    md: list[str] = [
        "# V2 代理检测器 vs V3 代理检测器 vs 腾讯朱雀 API 盲测对比报告",
        "",
        "> 评测严格无泄露：用户 4 篇论文（124 段）均未进入 `vip_proxy_roberta_v3` 训练集；本次对比 100% 命中 `reports/zhuque_cache.jsonl`，额外消耗 API 额度 `0` tokens。",
        "",
        "## 1. 留出盲测：4 篇用户真实论文 + 36 条基准系统",
        "",
        "| 数据集 | 段数 | 腾讯朱雀 均值 (通过率) | 旧 V2 Proxy 均值 (通过率) | 新 V3 Proxy 均值 (通过率) |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['name']} | {r['n_paras']} | "
            f"{r['zhuque']['mean']:.4f} ({r['zhuque']['pass_rate']:.1%}) | "
            f"{r['v2_proxy']['mean']:.4f} ({r['v2_proxy']['pass_rate']:.1%}) | "
            f"{r['v3_proxy']['mean']:.4f} ({r['v3_proxy']['pass_rate']:.1%}) |"
        )

    d1 = discrimination["transformer_ai_vs_human"]
    d2 = discrimination["transformer_ai_vs_xigai_pure_human"]
    md.extend(
        [
            "",
            "## 2. 留出盲测判别力（ROC-AUC 与 AI-Human 均值差）",
            "",
            "| 盲测对照 | 腾讯朱雀 (AUC / Δ) | 旧 V2 Proxy (AUC / Δ) | 新 V3 Proxy (AUC / Δ) |",
            "|---|---:|---:|---:|",
            f"| 同主题对照：Transformer AI (41段) vs 手写 (47段) | **{d1['zhuque_auc']:.4f}** / {d1['zhuque_delta']:+.4f} | {d1['v2_proxy_auc']:.4f} / {d1['v2_proxy_delta']:+.4f} | **{d1['v3_proxy_auc']:.4f}** / {d1['v3_proxy_delta']:+.4f} |",
            f"| 跨体裁对照：Transformer AI (41段) vs 习概纯手写 (20段) | **{d2['zhuque_auc']:.4f}** / {d2['zhuque_delta']:+.4f} | {d2['v2_proxy_auc']:.4f} / {d2['v2_proxy_delta']:+.4f} | **{d2['v3_proxy_auc']:.4f}** / {d2['v3_proxy_delta']:+.4f} |",
            "",
            "## 3. 与真实第三方商业检测器（腾讯朱雀）的一致性（段落级相关性）",
            "",
            "| 评测范围 | 旧 V2 Proxy vs 朱雀 (Spearman / Pearson) | 新 V3 Proxy vs 朱雀 (Spearman / Pearson) |",
            "|---|---:|---:|",
            f"| 用户 4 篇盲测论文（124 段） | {correlations['user_4_papers_124_paras']['v2_vs_zhuque']['spearman']:+.4f} / {correlations['user_4_papers_124_paras']['v2_vs_zhuque']['pearson']:+.4f} | **{correlations['user_4_papers_124_paras']['v3_vs_zhuque']['spearman']:+.4f} / {correlations['user_4_papers_124_paras']['v3_vs_zhuque']['pearson']:+.4f}** |",
            f"| 36 条基准 4 系统（144 段） | {correlations['benchmark_144_paras']['v2_vs_zhuque']['spearman']:+.4f} / {correlations['benchmark_144_paras']['v2_vs_zhuque']['pearson']:+.4f} | **{correlations['benchmark_144_paras']['v3_vs_zhuque']['spearman']:+.4f} / {correlations['benchmark_144_paras']['v3_vs_zhuque']['pearson']:+.4f}** |",
            f"| 全部 268 段合并 | {correlations['all_268_paras']['v2_vs_zhuque']['spearman']:+.4f} / {correlations['all_268_paras']['v2_vs_zhuque']['pearson']:+.4f} | **{correlations['all_268_paras']['v3_vs_zhuque']['spearman']:+.4f} / {correlations['all_268_paras']['v3_vs_zhuque']['pearson']:+.4f}** |",
        ]
    )

    md_text = "\n".join(md) + "\n"
    (rep_dir / "v3_proxy_vs_zhuque_comparison.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
