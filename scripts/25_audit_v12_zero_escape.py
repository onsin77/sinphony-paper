"""Release v1.2 Zero-Escape & High-Risk Data Alignment A/B Verification.

Compares baseline (v1.1 on Gaozhou Lychee, v1.0 on LLM Survey) vs Release v1.2 (`exports/release_v5_v12/*_qa.json`):
- High-risk `keep_original` escape count (`orig_v5 >= 0.45` left unrewritten)
- Unwashed API winner count (`ds_*` / `r2_*` in cascade mode)
- V5-washed coverage ratio, single-para V5 mean, 2-para window V5 mean
- Independent DeepSeek Strict Data Alignment Audit (`strict_high_risk=True` on all high-risk & short paras)
- Zero typography/tag/brace leaks & 100% rigid protection (including atomic GPT-3 / o1 / R1 IDs)
- Targeted live Tencent Zhuque A/B verification on newly-rescued high-risk & newly-washed R2/API paragraphs
  (strictly capped within remaining free quota below 500,000 tokens).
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
from src.zhuque_client import ZhuqueClient, _cache_key


def _is_washed(st: str) -> bool:
    return st.startswith(("cascade_", "local_v5_", "fact_repair_v5_", "rescue_v5_", "wash_r2_v5_"))


def summarize_qa(qa: dict[str, Any], ds_client: DeepSeekClient) -> dict[str, Any]:
    s = qa["summary"]
    paras = qa["paragraphs"]
    n = max(len(paras), 1)
    leaks = sum(1 for r in paras if has_cjk_typography_leak(r["output"], source=r["source"]))
    colloq_paras = sum(1 for r in paras if compute_colloquial_penalty(r["source"], r["output"])[0] > 0)
    rew = [r for r in paras if r["output"] != r["source"]]
    washed_cnt = sum(1 for r in rew if _is_washed(r["selected_strategy"]))
    raw_ds_cnt = sum(1 for r in rew if not _is_washed(r["selected_strategy"]))
    hi_paras = [r for r in paras if r["orig_v5_prob"] >= 0.45]
    hi_escaped = [r["body_idx"] + 1 for r in hi_paras if r["output"] == r["source"]]

    def _audit_one(r: dict[str, Any]) -> tuple[int, bool, bool, bool, str]:
        strict = bool(r["orig_v5_prob"] >= 0.45 or len(r["source"].strip()) < 115)
        res = audit_candidate_fidelity(r["source"], r["output"], ds_client, strict_high_risk=strict)
        return r["body_idx"] + 1, res.factual_ok, res.severe_colloquial_or_broken, strict, res.issue

    fact_fails: list[tuple[int, str]] = []
    tone_warns: list[tuple[int, str]] = []
    strict_checked = 0
    strict_passed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for idx, f_ok, col_bad, strict, issue in pool.map(_audit_one, rew):
            if strict:
                strict_checked += 1
                if f_ok:
                    strict_passed += 1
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
        "high_risk_total": len(hi_paras),
        "high_risk_escaped_count": len(hi_escaped),
        "high_risk_escaped_ids": hi_escaped,
        "orig_v5_mean": s["orig_v5_mean"],
        "final_v5_mean": s["final_v5_mean"],
        "orig_2para_win": s["orig_2para_win_mean"],
        "final_2para_win": s["final_2para_win_mean"],
        "bge_mean": s["mean_bge_sim"],
        "nli_contra": s["mean_nli_contra"],
        "rigid_ok": s["rigid_ok_rate"],
        "typography_leaks": leaks,
        "colloq_paras": colloq_paras,
        "strict_checked": strict_checked,
        "strict_passed": strict_passed,
        "fact_fail_count": len(fact_fails),
        "fact_fails": fact_fails,
        "tone_warn_count": len(tone_warns),
        "tone_warns": tone_warns,
        "fact_pass_rate": round((n - len(fact_fails)) / n, 4),
        "phase4b_triggered": s.get("phase4b_triggered", s.get("fact_repair_triggered", 0)),
        "phase4b_breakdown": s.get("phase4b_breakdown", {}),
        "phase4b_v5_succeeded": s.get("phase4b_v5_succeeded", s.get("fact_repair_v5_succeeded", 0)),
    }


def _load_zhuque_cache_map() -> tuple[dict[str, dict[str, Any]], int]:
    p = PROJECT_ROOT / "reports" / "zhuque_cache.jsonl"
    cmap: dict[str, dict[str, Any]] = {}
    cum = 0
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            resp = rec.get("response") or {}
            cmap[rec["key"]] = resp
            cum += int((resp.get("makers_models_usage") or {}).get("total_tokens", 0))
    return cmap, cum


def main() -> None:
    ap = argparse.ArgumentParser(description="Release v1.2 Zero-Escape & High-Risk Data Alignment A/B Audit")
    ap.add_argument("--zhuque-budget", type=int, default=2600, help="Hard cap on new Tencent Zhuque tokens")
    args = ap.parse_args()

    ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=120_000)
    cmap, cum_before = _load_zhuque_cache_map()
    safe_budget = max(0, min(args.zhuque_budget, 499_500 - cum_before))
    zq = ZhuqueClient(max_tokens_budget=safe_budget, min_interval_sec=0.05)

    papers = [
        (
            "盲测B_高州荔枝",
            "v1.1",
            PROJECT_ROOT / "exports" / "release_v5_v11" / "gaozhou_lychee_v11_qa.json",
            PROJECT_ROOT / "exports" / "release_v5_v12" / "gaozhou_lychee_v12_qa.json",
            [11, 17, 18, 25, 26],
        ),
        (
            "盲测A_LLM综述",
            "v1.0",
            PROJECT_ROOT / "exports" / "release_v5" / "llm_survey_v5_qa.json",
            PROJECT_ROOT / "exports" / "release_v5_v12" / "llm_survey_v12_qa.json",
            [2, 13, 17, 37, 43, 45, 7, 22, 25, 27],
        ),
    ]

    md_lines = [
        "# Release v1.2 零逃逸与高风险数据严格核验 A/B 验收报告",
        "",
        "## 一、全段落综合指标对比（防漏改 × 强制洗指纹 × 高风险 DeepSeek 数据核验）",
        "",
        "| 论文与版本 | 单段 V5↓ | 两段窗 V5↓ | 高风险逃逸段↓ | 未洗指纹 API 段↓ | V5 洗指纹占比↑ | BGE↑ / NLI矛盾↓ | 排版泄露↓ | 事实错误段↓ | 高风险数据核验 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    report_data: dict[str, Any] = {"papers": [], "zhuque_spot_checks": []}
    spot_rows: list[dict[str, Any]] = []

    for name, base_ver, p_base, p_v12, focus_ids in papers:
        qa_b = json.loads(p_base.read_text(encoding="utf-8"))
        qa_12 = json.loads(p_v12.read_text(encoding="utf-8"))
        mb = summarize_qa(qa_b, ds)
        m12 = summarize_qa(qa_12, ds)
        report_data["papers"].append({"name": name, "base_ver": base_ver, "base": mb, "v12": m12})

        for ver, m in ((base_ver, mb), ("**v1.2**", m12)):
            md_lines.append(
                f"| {name} {ver} | {m['final_v5_mean']:.4f} | {m['final_2para_win']:.4f} | "
                f"**`{m['high_risk_escaped_count']}/{m['high_risk_total']}`** | **`{m['raw_ds_count']}`** | "
                f"{m['washed_v5_share']:.1%} | {m['bge_mean']:.4f} / {m['nli_contra']:.4f} | "
                f"`{m['typography_leaks']}` | **`{m['fact_fail_count']}`** | `{m['strict_passed']}/{m['strict_checked']}` |"
            )

        for pid in focus_ids:
            rb = qa_b["paragraphs"][pid - 1]
            r12 = qa_12["paragraphs"][pid - 1]
            # Look up cached baseline Zhuque scores without spending tokens if already cached
            resp_orig = cmap.get(_cache_key(rb["source"].strip(), False))
            resp_base = cmap.get(_cache_key(rb["output"].strip(), False))
            z_orig = float(resp_orig.get("softmax_confidence", -1.0)) if resp_orig else -1.0
            z_base = float(resp_base.get("softmax_confidence", -1.0)) if resp_base else -1.0

            # Live check v1.2 output within strict safe token budget
            z_v12 = -1.0
            try:
                if r12["output"].strip() == rb["output"].strip() and z_base >= 0.0:
                    z_v12 = z_base
                else:
                    r_zq = zq.classify(r12["output"], is_merge=False)
                    z_v12 = float(r_zq.get("softmax_confidence", 0.0))
            except Exception as exc:
                print(f"  [Zhuque budget cap reached on {name} #{pid:02d}]: {exc}", flush=True)

            spot_rows.append(
                {
                    "paper": name,
                    "para": pid,
                    "base_strategy": rb["selected_strategy"],
                    "v12_strategy": r12["selected_strategy"],
                    "v12_status": r12["status"],
                    "orig_v5": round(rb["orig_v5_prob"], 4),
                    "base_v5": round(rb["final_v5_prob"], 4),
                    "v12_v5": round(r12["final_v5_prob"], 4),
                    "orig_zq": round(z_orig, 4),
                    "base_zq": round(z_base, 4),
                    "v12_zq": round(z_v12, 4),
                    "strict_data_verified": bool(r12.get("strict_data_verified", False)),
                    "v12_fact_status": r12.get("fact_audit_status", ""),
                    "v12_fact_issue": r12.get("fact_audit_issue", ""),
                }
            )

    valid_spots = [x for x in spot_rows if x["v12_zq"] >= 0.0 and x["base_zq"] >= 0.0]
    md_lines += [
        "",
        "## 二、历史逃逸高风险段与未洗指纹段真实腾讯朱雀 A/B 对照（`is_merge=false`）",
        "",
        f"> 聚焦此前全部高风险 `keep_original` 逃逸段与未洗指纹 `r2_diag_clean`/`ds_*` 热点段；本次实测仅消耗 `{zq.session_billed_tokens:,}` tokens（安全限额 `{safe_budget:,}`）。",
        "",
        "| 论文 | 段号 | 原策略 → **v1.2 策略** | 本地 V5 (原→v1.2) | 原稿朱雀 | 升级前朱雀 | **v1.2 朱雀** | 高风险数据核验 |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for x in spot_rows:
        z_o = f"{x['orig_zq']:.4f}" if x["orig_zq"] >= 0 else "—"
        z_b = f"{x['base_zq']:.4f}" if x["base_zq"] >= 0 else "—"
        z_n = f"**{x['v12_zq']:.4f}**" if x["v12_zq"] >= 0 else "*(额度保留未测)*"
        ver_str = f"`{x['v12_fact_status']}`" + (" ✓strict" if x["strict_data_verified"] else "")
        md_lines.append(
            f"| {x['paper']} | #{x['para']:02d} | `{x['base_strategy']}` → **`{x['v12_strategy']}`** | "
            f"{x['base_v5']:.3f}→**{x['v12_v5']:.3f}** | {z_o} | {z_b} | {z_n} | {ver_str} |"
        )

    if valid_spots:
        m_b = statistics.mean(x["base_zq"] for x in valid_spots)
        m_n = statistics.mean(x["v12_zq"] for x in valid_spots)
        p_b = sum(x["base_zq"] < 0.5 for x in valid_spots) / len(valid_spots)
        p_n = sum(x["v12_zq"] < 0.5 for x in valid_spots) / len(valid_spots)
        md_lines.append(
            f"\n**热点逃逸/未洗段腾讯朱雀对比（n={len(valid_spots)}）**："
            f"均值 `{m_b:.4f}` → **`{m_n:.4f}`**（通过率 `<0.5`：`{p_b:.1%}` → **`{p_n:.1%}`**）。"
        )

    _, cum_after = _load_zhuque_cache_map()
    md_lines.append(
        f"\n> 腾讯朱雀累计消耗：`{cum_after:,} / 500,000`（`{cum_after/500_000:.1%}`），仍安全余量：**`{500_000 - cum_after:,}` tokens**。"
    )

    report_data["zhuque_spot_checks"] = spot_rows
    report_data["zhuque_session_usage"] = zq.usage_summary()
    report_data["zhuque_cumulative_makers"] = cum_after
    report_data["deepseek_audit_usage"] = ds.usage_summary()

    out_json = PROJECT_ROOT / "reports" / "release_v12_zero_escape_audit.json"
    out_md = PROJECT_ROOT / "reports" / "release_v12_zero_escape_audit.md"
    out_json.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
