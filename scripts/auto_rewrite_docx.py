"""Production CLI for Track 1: Hybrid Automated `.docx` De-AIGC Tool.

Uses `DeepSeekClient` (or local backend) + `LocalAuxiliaryVerifier` (`V3.5-Qwen0.5B` +
`PlaceholderGuard` + `BGE-large-zh` + `Erlangshen-NLI` + `Qwen2.5-0.5B PPL`) to:
- Preserve all Word styles, headings, tables, footnotes, and OMML equations (`<m:oMath>`)
- Skip already-green paragraphs (`--skip-threshold`)
- Apply Best-of-3 multi-strategy generation + diagnostic Round-2 repair
- Emit both a clean rewritten `.docx` AND a full paragraph + adjacent-window QA report (.md & .json).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import HybridDeAigcEngine, LocalAuxiliaryVerifier
from src.deepseek_client import DeepSeekClient

_OMML_TAG = "oMath"


def _has_omml_or_drawing(paragraph: Any) -> bool:
    for elem in paragraph._p.iter():
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if tag in (_OMML_TAG, "oMathPara", "drawing", "pict"):
            return True
    return False


def _is_heading_or_nonbody(paragraph: Any, min_chars: int = 55) -> bool:
    txt = (paragraph.text or "").strip()
    if len(txt) < min_chars:
        return True
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    if "Heading" in style_name or "Title" in style_name or "Caption" in style_name:
        return True
    if txt.startswith(("参考文献", "致谢", "摘要：", "关键词：")) and len(txt) < 80:
        return True
    if txt.startswith("[") and "]" in txt[:6]:
        return True
    return False


def _replace_paragraph_preserving_style(paragraph: Any, new_text: str) -> None:
    """Replace paragraph text while preserving the first run's font styling."""
    if not paragraph.runs:
        paragraph.text = new_text
        return
    paragraph.runs[0].text = new_text
    for r in paragraph.runs[1:]:
        r.text = ""


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Automated .docx De-AIGC Rewriter (DeepSeek + Local V3.5-Qwen0.5B Referee)")
    parser.add_argument("--input", type=str, required=True, help="Input .docx path")
    parser.add_argument("--output", type=str, required=True, help="Output rewritten .docx path")
    parser.add_argument("--report-prefix", type=str, default="", help="Output prefix for QA report (.md / .json)")
    parser.add_argument("--model", type=str, default="deepseek-chat")
    parser.add_argument("--skip-threshold", type=float, default=0.28, help="Skip paragraphs with V3.5 prob < threshold")
    parser.add_argument("--target-prob", type=float, default=0.25, help="Trigger Round 2 diagnostic repair if prob >= target")
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--budget-tokens", type=int, default=800_000)
    parser.add_argument("--force-all", action="store_true", help="Rewrite all body paragraphs even if green")
    args = parser.parse_args()

    from docx import Document

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_prefix = Path(args.report_prefix) if args.report_prefix else out_path.with_suffix("")

    cfg = load_config()
    terms = cfg.get("protected_terms", [])

    t0 = time.perf_counter()
    print(f"[AutoDocx] Loading local auxiliary verifier suite (V3.5-Qwen0.5B + BGE + NLI + PPL)...", flush=True)
    verifier = LocalAuxiliaryVerifier(protected_terms=terms)
    client = DeepSeekClient(model=args.model, max_tokens_budget=args.budget_tokens)
    engine = HybridDeAigcEngine(
        verifier=verifier,
        deepseek_client=client,
        skip_threshold=args.skip_threshold,
        target_prob=args.target_prob,
        max_rounds=args.max_rounds,
    )

    doc = Document(str(in_path))
    target_indices: list[int] = []
    for i, p in enumerate(doc.paragraphs):
        if _has_omml_or_drawing(p):
            continue
        if _is_heading_or_nonbody(p):
            continue
        target_indices.append(i)

    print(f"[AutoDocx] Document={in_path.name} | total_paras={len(doc.paragraphs)} | editable_body={len(target_indices)}", flush=True)

    results: list[dict[str, Any]] = []
    prev_out = ""
    for step_idx, p_idx in enumerate(target_indices, start=1):
        src_text = doc.paragraphs[p_idx].text.strip()
        res = engine.rewrite_paragraph(src_text, prev_context=prev_out, force_rewrite=args.force_all)
        res["doc_para_idx"] = p_idx
        res["body_idx"] = step_idx - 1
        results.append(res)

        if res["output"] != src_text:
            _replace_paragraph_preserving_style(doc.paragraphs[p_idx], res["output"])
        prev_out = res["output"]

        print(
            f"  [{step_idx:02d}/{len(target_indices):02d}] {res['status']:18s} | "
            f"V3.5: {res['orig_v35_prob']:.3f} -> {res['final_v35_prob']:.3f} | "
            f"BGE={res['bge_sim']:.3f} | NLI_con={res['nli_contra']:.3f} | "
            f"CV={res['burstiness_cv']:.2f} | PPL={res['ppl']:.1f} | strat={res['selected_strategy']}",
            flush=True,
        )

    doc.save(str(out_path))

    # Whole-document adjacent 2-paragraph window audit (catches multi-para uniformity!)
    orig_texts = [r["source"] for r in results]
    new_texts = [r["output"] for r in results]
    orig_win = [orig_texts[i] + "\n" + orig_texts[i + 1] for i in range(len(orig_texts) - 1)]
    new_win = [new_texts[i] + "\n" + new_texts[i + 1] for i in range(len(new_texts) - 1)]
    orig_win_probs = verifier.score_proxy(orig_win) if orig_win else []
    new_win_probs = verifier.score_proxy(new_win) if new_win else []

    elapsed = round(time.perf_counter() - t0, 2)
    n = max(len(results), 1)
    summary = {
        "input": str(in_path),
        "output": str(out_path),
        "n_body_paras": len(results),
        "rewritten_count": sum(r["output"] != r["source"] for r in results),
        "skipped_green_count": sum(r["status"] == "skipped_green" for r in results),
        "gate_passed_rate": round(sum(r["gate_passed"] for r in results) / n, 4),
        "rigid_ok_rate": round(sum(r["rigid_ok"] for r in results) / n, 4),
        "orig_v35_mean": round(statistics.mean(r["orig_v35_prob"] for r in results), 4),
        "final_v35_mean": round(statistics.mean(r["final_v35_prob"] for r in results), 4),
        "orig_pass_rate(<0.5)": round(sum(r["orig_v35_prob"] < 0.5 for r in results) / n, 4),
        "final_pass_rate(<0.5)": round(sum(r["final_v35_prob"] < 0.5 for r in results) / n, 4),
        "orig_2para_window_mean": round(statistics.mean(orig_win_probs), 4) if orig_win_probs else 0.0,
        "final_2para_window_mean": round(statistics.mean(new_win_probs), 4) if new_win_probs else 0.0,
        "mean_bge_sim": round(statistics.mean(r["bge_sim"] for r in results), 4),
        "mean_nli_contra": round(statistics.mean(r["nli_contra"] for r in results), 4),
        "mean_burstiness_cv": round(statistics.mean(r["burstiness_cv"] for r in results), 4),
        "mean_ppl": round(statistics.mean(r["ppl"] for r in results), 2),
        "deepseek_usage": client.usage_summary(),
        "elapsed_sec": elapsed,
    }

    json_path = Path(str(rep_prefix) + "_qa.json")
    md_path = Path(str(rep_prefix) + "_qa.md")
    json_path.write_text(json.dumps({"summary": summary, "paragraphs": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        f"# 自动化混合降 AI 质检报告：`{in_path.name}`",
        "",
        "## 1. 全篇总览（本地 V3.5-Qwen0.5B 裁判 + 四维硬门禁）",
        "",
        f"- 正文处理段数：`{summary['n_body_paras']}`（实际改写 `{summary['rewritten_count']}` 段，绿灯直通跳过 `{summary['skipped_green_count']}` 段）",
        f"- **单段 V3.5-Qwen0.5B 风险均值**：`{summary['orig_v35_mean']:.4f}` → **`{summary['final_v35_mean']:.4f}`**",
        f"- **单段通过率（`<0.5`）**：`{summary['orig_pass_rate(<0.5)']:.1%}` → **`{summary['final_pass_rate(<0.5)']:.1%}`**",
        f"- **相邻两段拼接窗口风险均值**：`{summary['orig_2para_window_mean']:.4f}` → **`{summary['final_2para_window_mean']:.4f}`**",
        f"- **保真门禁**：刚性保护通过率 `{summary['rigid_ok_rate']:.1%}` | 综合门禁通过率 `{summary['gate_passed_rate']:.1%}` | BGE 均值 `{summary['mean_bge_sim']:.4f}` | NLI 矛盾均值 `{summary['mean_nli_contra']:.4f}`",
        f"- **节奏与流畅度**：句长 Burstiness CV 均值 `{summary['mean_burstiness_cv']:.3f}` | PPL 均值 `{summary['mean_ppl']:.1f}`",
        f"- **DeepSeek API 消耗**：调用 `{summary['deepseek_usage']['session_api_calls']}` 次（缓存命中 `{summary['deepseek_usage']['session_cache_hits']}` 次），总 token `{summary['deepseek_usage']['session_total_tokens']}`，耗时 `{elapsed}s`",
        "",
        "## 2. 逐段质检明细",
        "",
        "| 段号 | 状态 | 策略 | 原 V3.5 | 改后 V3.5 | BGE | NLI矛盾 | 刚性 | Burstiness | PPL |",
        "|---:|---|---|---:|---:|---:|---:|:---:|---:|---:|",
    ]
    for r in results:
        md_lines.append(
            f"| {r['body_idx']:02d} | {r['status']} | {r['selected_strategy']} | "
            f"{r['orig_v35_prob']:.3f} | **{r['final_v35_prob']:.3f}** | "
            f"{r['bge_sim']:.3f} | {r['nli_contra']:.3f} | {'PASS' if r['rigid_ok'] else 'FAIL'} | "
            f"{r['burstiness_cv']:.2f} | {r['ppl']:.1f} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print("\n[AutoDocx Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    free_gpu_memory()


if __name__ == "__main__":
    main()
