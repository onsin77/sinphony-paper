"""Run Tencent Zhuque API baseline audit across the 4 user papers and our 36-item V1/V2 benchmark.

Budget-safe & cached:
- Enforces a strict hard budget cap (`--budget`, default 65,000 tokens = 13% of 500k monthly free tier).
- Reuses `reports/zhuque_cache.jsonl` so repeated runs cost 0 tokens.
- Outputs `reports/zhuque_audit_summary.json` and `reports/zhuque_audit_report.md`.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.zhuque_client import ZhuqueClient


def load_txt_paras(path: Path) -> list[str]:
    return [p.strip() for p in path.read_text(encoding="utf-8").split("\n\n") if len(p.strip()) >= 45]


def summarize_zhuque_scores(name: str, paras: list[str], scores: list[dict[str, Any]]) -> dict[str, Any]:
    confs = [s["softmax_confidence"] for s in scores]
    labels = [s["label"] for s in scores]
    n = max(len(scores), 1)
    return {
        "name": name,
        "n_paras": len(scores),
        "total_chars": sum(len(p) for p in paras),
        "softmax_conf_mean": round(statistics.mean(confs), 4) if confs else 0.0,
        "softmax_conf_median": round(statistics.median(confs), 4) if confs else 0.0,
        "human_label_rate(0)": round(sum(l == 0 for l in labels) / n, 4),
        "suspected_label_rate(2)": round(sum(l == 2 for l in labels) / n, 4),
        "ai_label_rate(1)": round(sum(l == 1 for l in labels) / n, 4),
        "pass_rate(conf<0.5)": round(sum(c < 0.5 for c in confs) / n, 4),
        "billed_tokens_sum": sum(s["billed_tokens"] for s in scores),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit user papers and V1/V2 benchmark with Tencent Zhuque API")
    parser.add_argument("--budget", type=int, default=65_000, help="Hard max billable tokens for this run")
    parser.add_argument("--skip-benchmark", action="store_true")
    args = parser.parse_args()

    client = ZhuqueClient(max_tokens_budget=args.budget)
    ud = PROJECT_ROOT / "user_data"
    rep_dir = PROJECT_ROOT / "reports"
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. User 4 papers (clean paragraph lists)
    paper_ai_rows = [
        json.loads(l) for l in open(ud / "01_vip_reports" / "paper_merged_paragraphs.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    user_corpora: list[tuple[str, list[str]]] = [
        ("User_Human_Transformer (手写)", load_txt_paras(ud / "02_human_papers" / "transformer_human_clean.txt")),
        ("User_AI_Transformer (基于手写AI生成)", [r["text_word"] for r in paper_ai_rows]),
        ("User_Human_习概低空经济 (纯手写)", load_txt_paras(ud / "02_human_papers" / "xigai_low_altitude_clean.txt")),
        ("User_Gemini+降AI_潮州两创 (AI+skill)", load_txt_paras(ud / "08_bad_rewrites_and_other" / "chaozhou_gemini_deai_clean.txt")),
    ]

    user_summaries: list[dict[str, Any]] = []
    per_para_details: dict[str, list[dict[str, Any]]] = {}

    for name, paras in user_corpora:
        print(f"[Zhuque] Scoring {name} ({len(paras)} paras)...", flush=True)
        scores = client.classify_paragraphs(paras, is_merge=False)
        summ = summarize_zhuque_scores(name, paras, scores)
        user_summaries.append(summ)
        per_para_details[name] = [
            {"idx": s["idx"], "label": s["label"], "conf": s["softmax_confidence"], "preview": paras[s["idx"]][:100]}
            for s in scores
        ]
        print(f"  -> {json.dumps(summ, ensure_ascii=False)} | usage={client.usage_summary()}", flush=True)

    # 2. Fixed 36-item V1/V2 benchmark systems
    bench_summaries: list[dict[str, Any]] = []
    if not args.skip_benchmark:
        bench_items = [
            json.loads(l) for l in open(PROJECT_ROOT / "data" / "benchmark_test.jsonl", "r", encoding="utf-8") if l.strip()
        ]
        eval_cache_p = rep_dir / "eval_outputs_cache.json"
        eval_cache = json.loads(eval_cache_p.read_text(encoding="utf-8")) if eval_cache_p.exists() else {}

        bench_sets: list[tuple[str, list[str]]] = [
            ("Bench_Original_AI", [it["source_para"] for it in bench_items]),
            ("Bench_Human_Ref", [it["human_ref"] for it in bench_items]),
        ]
        for key in ("V1_DPO_Qwen2.5_3B(raw)", "V2_GRPO_Qwen3_4B"):
            if key in eval_cache:
                bench_sets.append((f"Bench_{key}", eval_cache[key]))

        for name, paras in bench_sets:
            print(f"[Zhuque] Scoring {name} ({len(paras)} paras)...", flush=True)
            scores = client.classify_paragraphs(paras, is_merge=False)
            summ = summarize_zhuque_scores(name, paras, scores)
            bench_summaries.append(summ)
            print(f"  -> {json.dumps(summ, ensure_ascii=False)} | usage={client.usage_summary()}", flush=True)

    full_out = {
        "usage": client.usage_summary(),
        "user_papers": user_summaries,
        "benchmark_systems": bench_summaries,
        "user_paper_details": per_para_details,
    }
    (rep_dir / "zhuque_audit_summary.json").write_text(json.dumps(full_out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write clean Markdown report
    lines = [
        "# 腾讯朱雀 AI 检测 API 基线体检报告（`@makers/zhuque-text`）",
        "",
        f"- 本次实耗 Makers 免费额度：`{client.session_billed_tokens}` tokens（上限 `{client.max_tokens_budget}`，月免额度 500,000 tokens；API 调用 `{client.session_api_calls}` 次，本地缓存命中 `{client.session_cache_hits}` 次）",
        "",
        "## 1. 用户提供的 4 篇真实论文逐段朱雀检测结果（`is_merge=false`）",
        "",
        "| 论文 | 有效段数 | 字符数 | 朱雀置信度均值↓ | 中位数↓ | 人工占比(0)↑ | 疑似AI占比(2) | 明确AI占比(1)↓ | 通过率(conf<0.5)↑ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in user_summaries:
        lines.append(
            f"| {r['name']} | {r['n_paras']} | {r['total_chars']} | {r['softmax_conf_mean']:.4f} | "
            f"{r['softmax_conf_median']:.4f} | {r['human_label_rate(0)']:.1%} | {r['suspected_label_rate(2)']:.1%} | "
            f"{r['ai_label_rate(1)']:.1%} | {r['pass_rate(conf<0.5)']:.1%} |"
        )

    if bench_summaries:
        lines.extend(
            [
                "",
                "## 2. 固定 36 条基准测试集（V1 vs V2）第三方朱雀外部评测",
                "",
                "| 系统 | 样本数 | 朱雀置信度均值↓ | 中位数↓ | 人工占比(0)↑ | 疑似AI占比(2) | 明确AI占比(1)↓ | 通过率(conf<0.5)↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in bench_summaries:
            lines.append(
                f"| {r['name']} | {r['n_paras']} | {r['softmax_conf_mean']:.4f} | {r['softmax_conf_median']:.4f} | "
                f"{r['human_label_rate(0)']:.1%} | {r['suspected_label_rate(2)']:.1%} | "
                f"{r['ai_label_rate(1)']:.1%} | {r['pass_rate(conf<0.5)']:.1%} |"
            )

    md_txt = "\n".join(lines) + "\n"
    (rep_dir / "zhuque_audit_report.md").write_text(md_txt, encoding="utf-8")
    print("\n" + md_txt)


if __name__ == "__main__":
    main()
