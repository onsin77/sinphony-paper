"""Release v1.3 Multi-Seed Zero-Rebound & Full-Stack Hardening A/B Verification.

Compares v1.0/v1.1 -> v1.2 -> v1.3 on Blind Paper B (Gaozhou Lychee) and Blind Paper A (LLM Survey):
- Single-para V5 mean & 2-para window V5 mean (anti-rebound & progressive reduction check)
- High-risk escape count (`orig_v5 >= 0.45` left unrewritten)
- Unwashed API winner count (`ds_*`/`r2_*`) & V5-washed coverage %
- Independent DeepSeek Strict High-Risk Data Alignment Audit (`strict_high_risk=True`, fail-closed)
- Zero typography/tag/brace/hallucinated-heading leaks & 100% rigid token preservation (with full `protected_terms`)
- Targeted live Tencent Zhuque verification on newly rescued / newly washed paragraphs (strictly capped under 500k total).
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
from src.placeholder_guard import check_rigid_tokens
from src.runtime import load_config
from src.zhuque_client import ZhuqueClient, _cache_key


def _is_washed(st: str) -> bool:
    return st.startswith(("cascade_", "local_v5_", "fact_repair_v5_", "rescue_v5_", "wash_r2_v5_"))


def summarize_qa(qa: dict[str, Any], ds_client: DeepSeekClient, terms: list[str]) -> dict[str, Any]:
    s = qa["summary"]
    paras = qa["paragraphs"]
    n = max(len(paras), 1)
    leaks = sum(1 for r in paras if has_cjk_typography_leak(r["output"], source=r["source"]))
    colloq_paras = sum(1 for r in paras if compute_colloquial_penalty(r["source"], r["output"])[0] > 0)
    rigid_ok_cnt = sum(1 for r in paras if check_rigid_tokens(r["source"], r["output"], terms=terms).passed)
    rew = [r for r in paras if r["output"] != r["source"]]
    washed_cnt = sum(1 for r in rew if _is_washed(r["selected_strategy"]))
    raw_ds_cnt = sum(1 for r in rew if not _is_washed(r["selected_strategy"]))
    hi_paras = [r for r in paras if r["orig_v5_prob"] >= 0.45]
    hi_escaped = [r["body_idx"] + 1 for r in hi_paras if r["output"] == r["source"]]

    def _audit_one(r: dict[str, Any]) -> tuple[int, bool, bool, bool, str]:
        strict = bool(r["orig_v5_prob"] >= 0.45 or len(r["source"].strip()) < 115)
        res = audit_candidate_fidelity(r["source"], r["output"], ds_client, strict_high_risk=strict)
        ok = (res.audited and res.factual_ok) if strict else res.factual_ok
        return r["body_idx"] + 1, ok, res.severe_colloquial_or_broken, strict, res.issue

    fact_fails: list[tuple[int, str]] = []
    tone_warns: list[tuple[int, str]] = []
    strict_checked = 0
    strict_passed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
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
        "rigid_ok_strict_v13": round(rigid_ok_cnt / n, 4),
        "typography_and_heading_leaks": leaks,
        "colloq_paras": colloq_paras,
        "strict_checked": strict_checked,
        "strict_passed": strict_passed,
        "fact_fail_count": len(fact_fails),
        "fact_fails": fact_fails,
        "tone_warn_count": len(tone_warns),
        "tone_warns": tone_warns,
        "elapsed_sec": s.get("elapsed_sec", 0.0),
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
    ap = argparse.ArgumentParser(description="Release v1.3 Multi-Seed Zero-Rebound A/B Audit")
    ap.add_argument("--zhuque-budget", type=int, default=1500, help="Hard cap on new Tencent Zhuque tokens")
    args = ap.parse_args()

    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=500_000)
    cmap, cum_before = _load_zhuque_cache_map()
    safe_budget = max(0, min(args.zhuque_budget, 499_800 - cum_before))
    zq = ZhuqueClient(max_tokens_budget=safe_budget, min_interval_sec=0.05)

    papers = [
        (
            "盲测B_高州荔枝",
            [
                ("v1.1", PROJECT_ROOT / "exports" / "release_v5_v11" / "gaozhou_lychee_v11_qa.json"),
                ("v1.2", PROJECT_ROOT / "exports" / "release_v5_v12" / "gaozhou_lychee_v12_qa.json"),
                ("**v1.3**", PROJECT_ROOT / "exports" / "release_v5_v13" / "gaozhou_lychee_v13_qa.json"),
            ],
            [11, 17, 25, 26],
        ),
        (
            "盲测A_LLM综述",
            [
                ("v1.0", PROJECT_ROOT / "exports" / "release_v5" / "llm_survey_v5_qa.json"),
                ("v1.2", PROJECT_ROOT / "exports" / "release_v5_v12" / "llm_survey_v12_qa.json"),
                ("**v1.3**", PROJECT_ROOT / "exports" / "release_v5_v13" / "llm_survey_v13_qa.json"),
            ],
            [2, 25, 26, 27, 37, 43, 45],
        ),
    ]

    md_lines = [
        "# Release v1.3 多路级联防反弹与全栈加固 A/B 验收报告",
        "",
        "## 一、版本演进总览（v1.0/v1.1 → v1.2 → **v1.3**）",
        "",
        "| 论文与版本 | 单段 V5↓ | 两段窗 V5↓ | 高风险逃逸↓ | 未洗 API 段↓ | V5 洗指纹占比↑ | BGE↑ / NLI矛盾↓ | 新刚性↑ | 排版/伪标题泄露↓ | 事实错误段↓ | 高风险核验 | 耗时(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    report_data: dict[str, Any] = {"papers": [], "zhuque_spot_checks": []}
    spot_rows: list[dict[str, Any]] = []

    for name, versions, focus_ids in papers:
        p_rec: dict[str, Any] = {"name": name, "versions": {}}
        qas: dict[str, dict[str, Any]] = {}
        for ver_lbl, path in versions:
            qa = json.loads(path.read_text(encoding="utf-8"))
            qas[ver_lbl] = qa
            m = summarize_qa(qa, ds, terms)
            p_rec["versions"][ver_lbl.strip("*")] = m
            md_lines.append(
                f"| {name} {ver_lbl} | {m['final_v5_mean']:.4f} | {m['final_2para_win']:.4f} | "
                f"**`{m['high_risk_escaped_count']}/{m['high_risk_total']}`** | **`{m['raw_ds_count']}`** | "
                f"{m['washed_v5_share']:.1%} | {m['bge_mean']:.4f} / {m['nli_contra']:.4f} | "
                f"{m['rigid_ok_strict_v13']:.1%} | `{m['typography_and_heading_leaks']}` | "
                f"**`{m['fact_fail_count']}`** | `{m['strict_passed']}/{m['strict_checked']}` | {m['elapsed_sec']:.0f} |"
            )
        report_data["papers"].append(p_rec)

        qa12 = qas["v1.2"]
        qa13 = qas["**v1.3**"]
        map13_by_doc = {r["doc_para_idx"]: r for r in qa13["paragraphs"]}
        for pid in focus_ids:
            r12 = qa12["paragraphs"][pid - 1]
            r13 = map13_by_doc.get(r12["doc_para_idx"])
            if r13 is None:
                continue
            resp_orig = cmap.get(_cache_key(r13["source"].strip(), False))
            resp_12 = cmap.get(_cache_key(r12["output"].strip(), False))
            z_orig = float(resp_orig.get("softmax_confidence", -1.0)) if resp_orig else -1.0
            z_12 = float(resp_12.get("softmax_confidence", -1.0)) if resp_12 else -1.0
            z_13 = -1.0
            # Only spend Zhuque tokens on paragraphs that IMPROVED or CHANGED from v1.2!
            if r13["output"].strip() == r12["output"].strip() and z_12 >= 0.0:
                z_13 = z_12
            elif r13["output"].strip() == r13["source"].strip() and z_orig >= 0.0:
                z_13 = z_orig
            else:
                try:
                    z_13 = float(zq.classify(r13["output"], is_merge=False).get("softmax_confidence", 0.0))
                except Exception as exc:
                    print(f"  [Zhuque budget cap on {name} #{pid:02d}]: {exc}", flush=True)
            spot_rows.append(
                {
                    "paper": name,
                    "para": pid,
                    "v12_strategy": r12["selected_strategy"],
                    "v13_strategy": r13["selected_strategy"],
                    "v12_v5": round(r12["final_v5_prob"], 4),
                    "v13_v5": round(r13["final_v5_prob"], 4),
                    "orig_zq": round(z_orig, 4),
                    "v12_zq": round(z_12, 4),
                    "v13_zq": round(z_13, 4),
                    "strict_data_verified": bool(r13.get("strict_data_verified", False)),
                    "v13_fact_status": r13.get("fact_audit_status", ""),
                }
            )

    md_lines += [
        "",
        "## 二、v1.2 残余顽固段在 v1.3 的突破对照（含实时腾讯朱雀防反弹复检）",
        "",
        f"> 聚焦 v1.2 中仍残留的顽固高风险段与未洗 API 段；本次新消耗 `{zq.session_billed_tokens:,}` tokens（安全限额 `{safe_budget:,}`）。",
        "",
        "| 论文 | 段号 | v1.2 策略 → **v1.3 策略** | 本地 V5 (v1.2→v1.3) | 原稿朱雀 | v1.2 朱雀 | **v1.3 朱雀** | 高风险数据核验 |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for x in spot_rows:
        z_o = f"{x['orig_zq']:.4f}" if x["orig_zq"] >= 0 else "—"
        z_12 = f"{x['v12_zq']:.4f}" if x["v12_zq"] >= 0 else "—"
        z_13 = f"**{x['v13_zq']:.4f}**" if x["v13_zq"] >= 0 else "*(额度保留未测)*"
        ver = f"`{x['v13_fact_status']}`" + (" ✓strict" if x["strict_data_verified"] else "")
        md_lines.append(
            f"| {x['paper']} | #{x['para']:02d} | `{x['v12_strategy']}` → **`{x['v13_strategy']}`** | "
            f"{x['v12_v5']:.3f}→**{x['v13_v5']:.3f}** | {z_o} | {z_12} | {z_13} | {ver} |"
        )

    valid_changed = [x for x in spot_rows if x["v13_zq"] >= 0 and x["v12_zq"] >= 0 and x["v13_strategy"] != x["v12_strategy"]]
    if valid_changed:
        m12 = statistics.mean(x["v12_zq"] for x in valid_changed)
        m13 = statistics.mean(x["v13_zq"] for x in valid_changed)
        p13 = sum(x["v13_zq"] < 0.5 for x in valid_changed) / len(valid_changed)
        md_lines.append(
            f"\n**v1.3 新突破段腾讯朱雀实测（n={len(valid_changed)}）**：v1.2 均值 `{m12:.4f}` → **v1.3 `{m13:.4f}`**（通过率 `<0.5`：**`{p13:.1%}`**）。"
        )

    _, cum_after = _load_zhuque_cache_map()
    md_lines.append(
        f"\n> 腾讯朱雀累计消耗：`{cum_after:,} / 500,000`（`{cum_after/500_000:.1%}`），仍安全余量：**`{500_000 - cum_after:,}` tokens**。"
    )

    report_data["zhuque_spot_checks"] = spot_rows
    report_data["zhuque_session_usage"] = zq.usage_summary()
    report_data["zhuque_cumulative_makers"] = cum_after
    report_data["deepseek_audit_usage"] = ds.usage_summary()

    out_json = PROJECT_ROOT / "reports" / "release_v13_multiseed_audit.json"
    out_md = PROJECT_ROOT / "reports" / "release_v13_multiseed_audit.md"
    out_json.write_text(json.dumps(report_data, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines), flush=True)


if __name__ == "__main__":
    main()
