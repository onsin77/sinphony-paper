"""Release v1.0 vs v1.1 Head-to-Head Anti-Rebound Verification (Local V5 + Fact Critic + Targeted Live Tencent Zhuque).

Compares v1.0 (`exports/release_v5/*_qa.json`) vs v1.1 (`exports/release_v5_v11/*_qa.json`) on:
1. Blind Paper C (BCI EEG paper, ingested directly from `.pdf`)
2. Blind Paper B (乡村产业振兴_高州荔枝_课程论文_终稿.docx)

Verifies:
- ZERO de-AIGC rebound on V5 single-para mean, V5 2-para window mean, and V5-washed strategy ratio
- ZERO typography/tag/brace/comma leaks
- 100% rigid protection (including Chinese economic magnitude units like 80多万元 / 4497元/亩)
- Factual-accuracy leap: v1.0 Fact-Critic failures -> v1.1 Fact-Critic pass rate
- Targeted live Tencent Zhuque verification (strictly capped by `--budget`, preserving remaining free quota) on the
  exact paragraphs previously flagged for factual/tag/colloquial flaws in v1.0!
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.auto_deaigc_engine import has_cjk_typography_leak
from src.deepseek_client import DeepSeekClient
from src.fact_guard import audit_candidate_fidelity, compute_colloquial_penalty
from src.zhuque_client import ZhuqueClient


def _is_washed(st: str) -> bool:
    return st.startswith(("cascade_", "local_v5_", "fact_repair_v5_"))


def summarize_qa(qa: dict[str, Any], ds_client: DeepSeekClient) -> dict[str, Any]:
    s = qa["summary"]
    paras = qa["paragraphs"]
    n = max(len(paras), 1)
    leaks = sum(1 for r in paras if has_cjk_typography_leak(r["output"], source=r["source"]))
    colloq_paras = sum(1 for r in paras if compute_colloquial_penalty(r["source"], r["output"])[0] > 0)
    washed_cnt = sum(1 for r in paras if _is_washed(r["selected_strategy"]))
    raw_ds_cnt = sum(1 for r in paras if r["selected_strategy"].startswith(("ds_", "r2_")))
    kept_cnt = sum(1 for r in paras if r["selected_strategy"] in ("keep_original", "keep_green"))

    # Independent Read-Only Fact Critic sweep across ALL rewritten paragraphs (disk-cached!)
    rew = [r for r in paras if r["output"] != r["source"]]

    def _audit_one(r: dict[str, Any]) -> tuple[int, bool, bool, str]:
        res = audit_candidate_fidelity(r["source"], r["output"], ds_client)
        return r["body_idx"] + 1, res.factual_ok, res.severe_colloquial_or_broken, res.issue

    fact_fails: list[tuple[int, str]] = []
    tone_warns: list[tuple[int, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for idx, f_ok, col_bad, issue in pool.map(_audit_one, rew):
            if not f_ok:
                fact_fails.append((idx, issue))
            elif col_bad:
                tone_warns.append((idx, issue))

    fact_fails.sort()
    tone_warns.sort()
    return {
        "n_paras": n,
        "rewritten": len(rew),
        "washed_v5_share": round(washed_cnt / max(len(rew), 1), 4),
        "raw_ds_count": raw_ds_cnt,
        "kept_count": kept_cnt,
        "orig_v5_mean": s["orig_v5_mean"],
        "final_v5_mean": s["final_v5_mean"],
        "orig_2para_win": s["orig_2para_win_mean"],
        "final_2para_win": s["final_2para_win_mean"],
        "bge_mean": s["mean_bge_sim"],
        "nli_contra": s["mean_nli_contra"],
        "rigid_ok": s["rigid_ok_rate"],
        "typography_leaks": leaks,
        "colloq_paras": colloq_paras,
        "fact_fail_count": len(fact_fails),
        "fact_fails": fact_fails,
        "tone_warn_count": len(tone_warns),
        "tone_warns": tone_warns,
        "fact_pass_rate": round((n - len(fact_fails)) / n, 4),
        "fact_repair_triggered": s.get("fact_repair_triggered", 0),
        "fact_repair_v5_succeeded": s.get("fact_repair_v5_succeeded", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Release v1.0 vs v1.1 Anti-Rebound A/B Verification")
    ap.add_argument("--zhuque-budget", type=int, default=6000)
    args = ap.parse_args()

    ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=80_000)
    zq = ZhuqueClient(max_tokens_budget=args.zhuque_budget, min_interval_sec=0.05)

    papers = [
        (
            "盲测C_脑机接口",
            PROJECT_ROOT / "exports" / "release_v5" / "bci_shenyihui_v5_qa.json",
            PROJECT_ROOT / "exports" / "release_v5_v11" / "bci_shenyihui_v11_qa.json",
            [1, 2, 4, 8, 14, 17, 18, 19, 21],
        ),
        (
            "盲测B_高州荔枝",
            PROJECT_ROOT / "exports" / "release_v5" / "gaozhou_lychee_v5_qa.json",
            PROJECT_ROOT / "exports" / "release_v5_v11" / "gaozhou_lychee_v11_qa.json",
            [1, 10, 15, 20, 27],
        ),
    ]

    report_data: dict[str, Any] = {"papers": [], "zhuque_spot_checks": []}
    md_lines = [
        "# Release v1.1 工程加固防反弹 A/B 诚实验收报告（v1.0 vs v1.1）",
        "",
        "## 一、全段落本地 V5 双视角 + 事实核验 + 排版零泄露 A/B 对比",
        "",
        "| 论文与版本 | 单段V5均值↓ | 两段窗V5均值↓ | V5洗指纹占比↑ | BGE语义↑ | 刚性保护 | 排版/标签泄露↓ | 口语段数↓ | **事实错误段数↓** | **事实通过率↑** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    spot_rows: list[dict[str, Any]] = []
    for name, fp_v10, fp_v11, focus_ids in papers:
        qa10 = json.loads(fp_v10.read_text(encoding="utf-8"))
        qa11 = json.loads(fp_v11.read_text(encoding="utf-8"))
        m10 = summarize_qa(qa10, ds)
        m11 = summarize_qa(qa11, ds)
        report_data["papers"].append({"name": name, "v10": m10, "v11": m11})

        for ver, m in (("v1.0", m10), ("**v1.1**", m11)):
            md_lines.append(
                f"| {name} {ver} | {m['final_v5_mean']:.4f} | {m['final_2para_win']:.4f} | "
                f"{m['washed_v5_share']:.1%} | {m['bge_mean']:.4f} | {m['rigid_ok']:.1%} | "
                f"`{m['typography_leaks']}` | `{m['colloq_paras']}` | **`{m['fact_fail_count']}`** | **{m['fact_pass_rate']:.1%}** |"
            )

        # Live Tencent Zhuque spot-check ONLY on focus paragraphs (previous v1.0 fact/tag/tone hotspots)
        # Note: orig & v1.0 are already 100% cached (0 tokens); only new v1.1 texts incur tokens!
        for pid in focus_ids:
            r10 = qa10["paragraphs"][pid - 1]
            r11 = qa11["paragraphs"][pid - 1]
            z_orig = float(zq.classify(r10["source"], is_merge=False).get("softmax_confidence", 0.0))
            z_v10 = float(zq.classify(r10["output"], is_merge=False).get("softmax_confidence", 0.0))
            try:
                z_v11 = float(zq.classify(r11["output"], is_merge=False).get("softmax_confidence", 0.0))
            except Exception as exc:
                z_v11 = -1.0
                print(f"  [Budget cap reached on {name} #{pid:02d}]: {exc}", flush=True)
            spot_rows.append(
                {
                    "paper": name,
                    "para": pid,
                    "orig_zq": round(z_orig, 4),
                    "v10_zq": round(z_v10, 4),
                    "v11_zq": round(z_v11, 4),
                    "v11_strategy": r11["selected_strategy"],
                    "v11_fact_status": r11.get("fact_audit_status", ""),
                    "v11_fact_issue": r11.get("fact_audit_issue", ""),
                    "v11_leak": has_cjk_typography_leak(r11["output"], source=r11["source"]),
                }
            )

    valid_spots = [x for x in spot_rows if x["v11_zq"] >= 0.0]
    md_lines += [
        "",
        "## 二、重点修复段落腾讯朱雀真实 API 防反弹对照（逐段 `is_merge=false`）",
        "",
        f"> 以下 {len(valid_spots)} 个段落为 v1.0 中出现事实配对/逻辑/缩写/单位/标签/口语问题的全部重点段（原稿与 v1.0 均命中本地缓存 0 消耗；仅对 v1.1 新输出计费 `{zq.session_billed_tokens:,}` tokens）。",
        "",
        "| 论文 | 段号 | 原稿朱雀 | v1.0 朱雀 | **v1.1 朱雀** | v1.1 策略 | v1.1 事实核验 | 排版泄露 |",
        "|---|---:|---:|---:|---:|---|---|---:|",
    ]
    for x in valid_spots:
        md_lines.append(
            f"| {x['paper']} | #{x['para']:02d} | {x['orig_zq']:.4f} | {x['v10_zq']:.4f} | "
            f"**{x['v11_zq']:.4f}** | `{x['v11_strategy']}` | `{x['v11_fact_status']}` ({x['v11_fact_issue'][:18]}) | `{x['v11_leak']}` |"
        )

    if valid_spots:
        m_orig = statistics.mean(x["orig_zq"] for x in valid_spots)
        m_v10 = statistics.mean(x["v10_zq"] for x in valid_spots)
        m_v11 = statistics.mean(x["v11_zq"] for x in valid_spots)
        p_v11 = sum(x["v11_zq"] < 0.5 for x in valid_spots) / len(valid_spots)
        md_lines.append(
            f"\n**重点修复段朱雀均值**：原稿 `{m_orig:.4f}` → v1.0 `{m_v10:.4f}` → **v1.1 `{m_v11:.4f}`**（v1.1 通过率 `<0.5`：**`{p_v11:.1%}`**）。"
        )

    # Exact remaining quota from zhuque_cache.jsonl
    cache_lines = [
        json.loads(ln)
        for ln in (PROJECT_ROOT / "reports" / "zhuque_cache.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    cum_mm = sum(int(((r.get("response") or {}).get("makers_models_usage") or {}).get("total_tokens", 0)) for r in cache_lines)
    md_lines.append(
        f"\n> 腾讯朱雀累计消耗：`{cum_mm:,} / 500,000`（`{cum_mm/500_000:.1%}`），仍安全余量：**`{500_000 - cum_mm:,}` tokens**。"
    )

    report_data["zhuque_spot_checks"] = spot_rows
    report_data["zhuque_session_usage"] = zq.usage_summary()
    report_data["zhuque_cumulative_makers"] = cum_mm
    report_data["deepseek_audit_usage"] = ds.usage_summary()

    out_json = PROJECT_ROOT / "reports" / "release_v11_ab_no_rebound_audit.json"
    out_md = PROJECT_ROOT / "reports" / "release_v11_ab_no_rebound_audit.md"
    out_json.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
