"""Blind comparison: V2 RoBERTa vs V3 RoBERTa vs V3.5 RoBERTa vs V3.5 Qwen0.5B vs Live Zhuque.

Zero leakage: All 4 user papers (124 paras) and all 4 benchmark sets (144 paras) were strictly
excluded from both Zhuque distillation sampling and V3.5 training.
Uses 0 extra Zhuque API tokens (100% cache hit from `reports/zhuque_cache.jsonl`).
"""

from __future__ import annotations

import json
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
    return {
        "spearman": round(float(spearmanr(x, y).statistic), 4),
        "pearson": round(float(pearsonr(x, y).statistic), 4),
    }


def score_model(model_dir: Path, datasets: list[tuple[str, list[str]]]) -> dict[str, list[float]]:
    scorer = ProxyDetectorScorer(str(model_dir))
    out = {name: scorer.predict_ai_probs(paras) for name, paras in datasets}
    del scorer
    free_gpu_memory()
    return out


def main() -> None:
    rep_dir = PROJECT_ROOT / "reports"
    ud = PROJECT_ROOT / "user_data"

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

    # Cached Zhuque (0 live API tokens)
    zq_client = ZhuqueClient(max_tokens_budget=1)
    zq_scores: dict[str, list[float]] = {
        name: [float(r["softmax_confidence"]) for r in zq_client.classify_paragraphs(paras, is_merge=False)]
        for name, paras in all_datasets
    }
    assert zq_client.session_api_calls == 0

    print("[Blind Eval] Scoring V2, V3, V3.5-RoBERTa, and V3.5-Qwen0.5B...", flush=True)
    v2_scores = score_model(PROJECT_ROOT / "checkpoints" / "vip_proxy_roberta" / "best", all_datasets)
    v3_scores = score_model(PROJECT_ROOT / "checkpoints" / "vip_proxy_roberta_v3" / "best", all_datasets)
    v35_rob = score_model(PROJECT_ROOT / "checkpoints" / "vip_proxy_roberta_v35_distilled" / "best", all_datasets)
    v35_qwen = score_model(PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v35_distilled" / "best", all_datasets)

    models_map = {
        "zhuque": zq_scores,
        "v2": v2_scores,
        "v3": v3_scores,
        "v35_rob": v35_rob,
        "v35_qwen": v35_qwen,
    }

    rows = []
    for grp, dlist in (("user_heldout", user_datasets), ("benchmark", bench_datasets)):
        for name, paras in dlist:
            row = {"group": grp, "name": name, "n_paras": len(paras)}
            for tag, sc in models_map.items():
                row[tag] = summarize(sc[name])
            rows.append(row)

    h_trans = "User_Human_Transformer (手写)"
    a_trans = "User_AI_Transformer (基于手写AI生成)"
    h_xigai = "User_Human_习概低空经济 (纯手写)"
    y_pair = [0] * len(zq_scores[h_trans]) + [1] * len(zq_scores[a_trans])
    y_pure = [0] * len(zq_scores[h_xigai]) + [1] * len(zq_scores[a_trans])

    def disc_block(y: list[int], h_key: str, a_key: str) -> dict[str, Any]:
        return {
            tag: {
                "auc": round(float(roc_auc_score(y, sc[h_key] + sc[a_key])), 4),
                "delta": round(statistics.mean(sc[a_key]) - statistics.mean(sc[h_key]), 4),
            }
            for tag, sc in models_map.items()
        }

    discrimination = {
        "transformer_ai_vs_human": disc_block(y_pair, h_trans, a_trans),
        "transformer_ai_vs_xigai_pure_human": disc_block(y_pure, h_xigai, a_trans),
    }

    def flat(sc: dict[str, list[float]], dlist: list[tuple[str, list[str]]]) -> list[float]:
        return [x for name, _ in dlist for x in sc[name]]

    correlations: dict[str, Any] = {}
    for scope_name, dlist in (
        ("user_4_papers_124_paras", user_datasets),
        ("benchmark_144_paras", bench_datasets),
        ("all_268_paras", all_datasets),
    ):
        fz = flat(zq_scores, dlist)
        correlations[scope_name] = {}
        for tag in ("v2", "v3", "v35_rob", "v35_qwen"):
            fp = flat(models_map[tag], dlist)
            c = safe_corr(fp, fz)
            c["mae"] = round(float(np.mean(np.abs(np.array(fp) - np.array(fz)))), 4)
            correlations[scope_name][tag] = c

    payload = {
        "datasets": rows,
        "discrimination": discrimination,
        "correlations_vs_zhuque": correlations,
    }
    (rep_dir / "v35_blind_comparison.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 四代本地代理检测器（V2 / V3 / V3.5-RoBERTa / V3.5-Qwen0.5B）vs 腾讯朱雀 零泄露盲测报告",
        "",
        "> 严格零泄露：用户 4 篇论文（124 段）与 36 条基准集（144 段）均未参与朱雀蒸馏采样或任何训练；本评测 100% 命中本地缓存，额外耗 `0` token。",
        "",
        "## 1. 各数据集均分与通过率（`<0.5`）对比",
        "",
        "| 数据集 | 段数 | 腾讯朱雀 | V2 RoBERTa | V3 RoBERTa | V3.5 RoBERTa | **V3.5 Qwen0.5B** |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['name']} | {r['n_paras']} | "
            f"{r['zhuque']['mean']:.4f} ({r['zhuque']['pass_rate']:.1%}) | "
            f"{r['v2']['mean']:.4f} ({r['v2']['pass_rate']:.1%}) | "
            f"{r['v3']['mean']:.4f} ({r['v3']['pass_rate']:.1%}) | "
            f"{r['v35_rob']['mean']:.4f} ({r['v35_rob']['pass_rate']:.1%}) | "
            f"**{r['v35_qwen']['mean']:.4f} ({r['v35_qwen']['pass_rate']:.1%})** |"
        )

    d1 = discrimination["transformer_ai_vs_human"]
    d2 = discrimination["transformer_ai_vs_xigai_pure_human"]
    md.extend(
        [
            "",
            "## 2. 留出盲测判别力（ROC-AUC / AI-Human 均值差）",
            "",
            "| 盲测对照 | 腾讯朱雀 | V2 RoBERTa | V3 RoBERTa | V3.5 RoBERTa | **V3.5 Qwen0.5B** |",
            "|---|---:|---:|---:|---:|---:|",
            f"| 同主题：Transformer AI (41段) vs 手写 (47段) | {d1['zhuque']['auc']:.4f} ({d1['zhuque']['delta']:+.4f}) | {d1['v2']['auc']:.4f} ({d1['v2']['delta']:+.4f}) | {d1['v3']['auc']:.4f} ({d1['v3']['delta']:+.4f}) | {d1['v35_rob']['auc']:.4f} ({d1['v35_rob']['delta']:+.4f}) | **{d1['v35_qwen']['auc']:.4f} ({d1['v35_qwen']['delta']:+.4f})** |",
            f"| 跨体裁：Transformer AI (41段) vs 习概纯手写 (20段) | {d2['zhuque']['auc']:.4f} ({d2['zhuque']['delta']:+.4f}) | {d2['v2']['auc']:.4f} ({d2['v2']['delta']:+.4f}) | {d2['v3']['auc']:.4f} ({d2['v3']['delta']:+.4f}) | {d2['v35_rob']['auc']:.4f} ({d2['v35_rob']['delta']:+.4f}) | **{d2['v35_qwen']['auc']:.4f} ({d2['v35_qwen']['delta']:+.4f})** |",
            "",
            "## 3. 与真实腾讯朱雀的一致性（段落级 Spearman / Pearson / MAE↓）",
            "",
            "| 评测范围 | V2 RoBERTa | V3 RoBERTa | V3.5 RoBERTa | **V3.5 Qwen0.5B** |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for label, key in (
        ("用户 4 篇盲测论文（124 段）", "user_4_papers_124_paras"),
        ("36 条基准 4 系统（144 段）", "benchmark_144_paras"),
        ("全部 268 段合并", "all_268_paras"),
    ):
        c = correlations[key]
        md.append(
            f"| {label} | "
            f"{c['v2']['spearman']:+.4f} / {c['v2']['pearson']:+.4f} ({c['v2']['mae']:.3f}) | "
            f"{c['v3']['spearman']:+.4f} / {c['v3']['pearson']:+.4f} ({c['v3']['mae']:.3f}) | "
            f"{c['v35_rob']['spearman']:+.4f} / {c['v35_rob']['pearson']:+.4f} ({c['v35_rob']['mae']:.3f}) | "
            f"**{c['v35_qwen']['spearman']:+.4f} / {c['v35_qwen']['pearson']:+.4f} ({c['v35_qwen']['mae']:.3f})** |"
        )

    md_text = "\n".join(md) + "\n"
    (rep_dir / "v35_blind_comparison.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)


if __name__ == "__main__":
    main()
