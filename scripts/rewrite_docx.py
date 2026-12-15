"""Layout-preserving Word (.docx) Thesis Rewriter & Side-by-Side Diff Review Generator.

Safely rewrites eligible body paragraphs while strictly preserving:
- Document title, subtitle, headings, TOC, headers/footers, and all tables
- Figure/Table captions and References/Acknowledgements sections
- Paragraphs containing OMML formulas (<m:oMath> / <m:oMathPara>) or embedded images (<w:drawing>)
- Original paragraph spacing/indentation and run font properties (including w:eastAsia)

Produces:
- `<name>_polished.docx`: clean layout-preserved manuscript
- `<name>_diff_review.docx`: paragraph-by-paragraph audit table with BGE/NLI/Rigid status
"""

from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path
from typing import Any, Callable

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.runtime import load_config

_REF_SECTION_RE = re.compile(r"^(?:参考文献|参考资料|references|bibliography|致\s*谢|acknowledgements?)\s*$", re.IGNORECASE)
_CAPTION_OR_SEC_RE = re.compile(
    r"^(?:图\s*\d+|表\s*\d+|fig\.?\s*\d+|figure\s*\d+|table\s*\d+|alg\.?\s*\d+|第[一二三四五六七八九十\d]+[章节条篇])",
    re.IGNORECASE,
)
_PROTECTED_XML_TAGS = {"oMath", "oMathPara", "drawing", "pict", "imagedata", "object"}


def paragraph_has_protected_xml(paragraph: Any) -> bool:
    """Return True if paragraph XML contains OMML equations, drawings, or embedded objects."""
    for elem in paragraph._p.iter():
        local_name = elem.tag.split("}")[-1]
        if local_name in _PROTECTED_XML_TAGS:
            return True
    return False


def classify_paragraph(
    paragraph: Any,
    in_references: bool,
    min_chars: int = 45,
) -> tuple[bool, str, bool]:
    """Decide whether a paragraph should be rewritten, returning (eligible, reason, next_in_refs)."""
    text = (paragraph.text or "").strip()
    if not text:
        return False, "empty", in_references

    clean_no_num = re.sub(r"^\d+(?:\.\d+)*\s*", "", text).strip()
    if _REF_SECTION_RE.match(text) or _REF_SECTION_RE.match(clean_no_num):
        return False, "references_header", True

    if in_references:
        return False, "references_entry", True

    style_name = (paragraph.style.name if paragraph.style else "") or ""
    style_lower = style_name.lower()
    if any(k in style_lower for k in ("heading", "title", "subtitle", "toc", "caption", "header", "footer", "标题")):
        return False, f"style:{style_name}", in_references

    if paragraph_has_protected_xml(paragraph):
        return False, "contains_omml_or_drawing", in_references

    if _CAPTION_OR_SEC_RE.match(text):
        return False, "caption_or_section_prefix", in_references

    if len(text) < min_chars:
        return False, f"short<{min_chars}", in_references

    return True, "eligible", in_references


def replace_paragraph_text_preserving_style(paragraph: Any, new_text: str) -> None:
    """Replace paragraph text while preserving paragraph pPr and first non-empty run's rPr (including w:eastAsia)."""
    template_rpr = None
    for run in paragraph.runs:
        if run.text.strip():
            rpr = run._r.find(qn("w:rPr"))
            if rpr is not None:
                template_rpr = copy.deepcopy(rpr)
            break
    if template_rpr is None and paragraph.runs:
        rpr = paragraph.runs[0]._r.find(qn("w:rPr"))
        if rpr is not None:
            template_rpr = copy.deepcopy(rpr)

    # Remove existing <w:r> elements cleanly without disturbing <w:pPr> or bookmarks
    for r_elem in list(paragraph._p.findall(qn("w:r"))):
        paragraph._p.remove(r_elem)

    new_run = paragraph.add_run(new_text)
    if template_rpr is not None:
        existing_rpr = new_run._r.find(qn("w:rPr"))
        if existing_rpr is not None:
            new_run._r.remove(existing_rpr)
        new_run._r.insert(0, template_rpr)


def _set_cell_font(run: Any, size_pt: float = 9.0, bold: bool = False, color: tuple[int, int, int] = (30, 41, 59)) -> None:
    run.font.name = "Calibri"
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.font.color.rgb = RGBColor(*color)
    r_pr = run._r.get_or_add_rPr()
    r_fonts = r_pr.find(qn("w:rFonts"))
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    r_fonts.set(qn("w:eastAsia"), "微软雅黑")


def build_diff_review_docx(records: list[dict[str, Any]], output_path: Path, source_name: str) -> None:
    """Generate a side-by-side audit Word document summarizing rewrites, skips, and verification metrics."""
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(1.8)
        sec.bottom_margin = Cm(1.8)
        sec.left_margin = Cm(1.6)
        sec.right_margin = Cm(1.6)

    p_title = doc.add_paragraph()
    r_t = p_title.add_run(f"论文逐段降 AIGC 润色审阅对照表 — {source_name}")
    _set_cell_font(r_t, size_pt=14, bold=True, color=(22, 48, 86))

    rewritten_cnt = sum(1 for r in records if r["status"] == "REWRITTEN")
    fallback_cnt = sum(1 for r in records if r["status"] == "FALLBACK")
    skipped_cnt = sum(1 for r in records if r["status"] == "SKIPPED")

    p_sum = doc.add_paragraph()
    r_s = p_sum.add_run(
        f"总段落数：{len(records)} | 已安全改写：{rewritten_cnt} | 校验未通过回退原文：{fallback_cnt} | 自动跳过（标题/公式/图表/参考文献等）：{skipped_cnt}"
    )
    _set_cell_font(r_s, size_pt=10, bold=False, color=(55, 65, 81))

    tbl = doc.add_table(rows=1 + len(records), cols=5)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl._tbl.tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:color="1B4980"/>'
            f'<w:bottom w:val="single" w:sz="6" w:color="1B4980"/>'
            f'<w:insideH w:val="single" w:sz="4" w:color="CBD5E1"/>'
            f'<w:insideV w:val="single" w:sz="4" w:color="E2E8F0"/>'
            f'</w:tblBorders>'
        )
    )

    widths = [1.2, 2.2, 5.8, 5.8, 2.8]
    headers = ["#", "状态 / 原因", "原文", "润色后（含回退）", "保真核验指标"]
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.width = Cm(widths[c_idx])
        cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1B4980"/>'))
        r = cell.paragraphs[0].add_run(h)
        _set_cell_font(r, size_pt=9.0, bold=True, color=(255, 255, 255))

    for r_idx, rec in enumerate(records, start=1):
        bg = "F8FAFC" if r_idx % 2 == 0 else "FFFFFF"
        if rec["status"] == "FALLBACK":
            bg = "FEF2F2"
        vals = [
            str(rec["para_idx"]),
            f"{rec['status']}\n({rec['reason']})",
            rec["source"],
            rec["rewritten"],
            rec.get("metrics", "-"),
        ]
        for c_idx, v in enumerate(vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.width = Cm(widths[c_idx])
            cell._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg}"/>'))
            r = cell.paragraphs[0].add_run(v)
            _set_cell_font(r, size_pt=8.5, bold=(c_idx == 1), color=(30, 41, 59))

    doc.save(str(output_path))


def process_docx(
    input_docx: str | Path,
    output_dir: str | Path | None = None,
    cfg: dict[str, Any] | None = None,
    adapter_dir: Path | None = None,
    best_of_n: int = 4,
    strict_nli: bool = True,
    backend: str = "auto",
    min_chars: int = 45,
    rewriter_fn: Callable[[list[str], list[str]], list[dict[str, Any]]] | None = None,
) -> tuple[Path, Path, dict[str, int]]:
    """Process a Word manuscript end-to-end, preserving headings, tables, OMML, and references."""
    in_path = Path(input_docx)
    out_root = Path(output_dir) if output_dir else in_path.parent
    out_root.mkdir(parents=True, exist_ok=True)
    polished_path = out_root / f"{in_path.stem}_polished.docx"
    diff_path = out_root / f"{in_path.stem}_diff_review.docx"

    doc = Document(str(in_path))
    in_refs = False
    eligible_indices: list[int] = []
    eligible_texts: list[str] = []
    eligible_contexts: list[str] = []
    records: list[dict[str, Any]] = []

    prev_body_tail = ""
    for idx, para in enumerate(doc.paragraphs):
        ok, reason, in_refs = classify_paragraph(para, in_references=in_refs, min_chars=min_chars)
        txt = (para.text or "").strip()
        if ok:
            eligible_indices.append(idx)
            eligible_texts.append(txt)
            eligible_contexts.append(prev_body_tail)
            prev_body_tail = txt[-120:]
            records.append(
                {"para_idx": idx, "status": "PENDING", "reason": "eligible", "source": txt, "rewritten": txt}
            )
        else:
            records.append(
                {
                    "para_idx": idx,
                    "status": "SKIPPED",
                    "reason": reason,
                    "source": txt,
                    "rewritten": txt,
                    "metrics": "保留原样",
                }
            )

    if eligible_texts:
        if rewriter_fn is not None:
            rewrite_results = rewriter_fn(eligible_texts, eligible_contexts)
        else:
            from scripts.infer_rewrite import resolve_best_adapter, rewrite_paragraphs

            use_cfg = cfg or load_config()
            ad_path = adapter_dir if adapter_dir is not None else resolve_best_adapter(use_cfg, "auto")
            rewrite_results = rewrite_paragraphs(
                paragraphs=eligible_texts,
                cfg=use_cfg,
                adapter_dir=ad_path,
                backend=backend,
                best_of_n=best_of_n,
                strict_nli=strict_nli,
                contexts=eligible_contexts,
            )

        rec_by_idx = {r["para_idx"]: r for r in records}
        for p_idx, res in zip(eligible_indices, rewrite_results):
            rec = rec_by_idx[p_idx]
            if res.get("fallback", False):
                rec["status"] = "FALLBACK"
                rec["reason"] = "factual_or_rigid_gate_failed"
                rec["rewritten"] = rec["source"]
                rec["metrics"] = "未通过门控，已保底保留原文"
            else:
                new_txt = res["rewritten"]
                replace_paragraph_text_preserving_style(doc.paragraphs[p_idx], new_txt)
                rec["status"] = "REWRITTEN"
                rec["reason"] = f"valid={res.get('valid_count', 1)}"
                rec["rewritten"] = new_txt
                bge_s = res.get("bge_sim")
                nli_e = res.get("nli_entail")
                nli_c = res.get("nli_contra")
                if bge_s is not None and nli_e is not None:
                    rec["metrics"] = f"BGE={bge_s:.3f}\nNLI_ent={nli_e:.3f}\nNLI_con={nli_c:.3f}"
                else:
                    rec["metrics"] = "Rigid+Placeholder OK"

    doc.save(str(polished_path))
    non_empty_records = [r for r in records if r["source"]]
    build_diff_review_docx(non_empty_records, diff_path, in_path.name)

    stats = {
        "total_non_empty": len(non_empty_records),
        "eligible": len(eligible_texts),
        "rewritten": sum(1 for r in non_empty_records if r["status"] == "REWRITTEN"),
        "fallback": sum(1 for r in non_empty_records if r["status"] == "FALLBACK"),
        "skipped": sum(1 for r in non_empty_records if r["status"] == "SKIPPED"),
    }
    print(f"[RewriteDOCX] Done: {stats} -> {polished_path} & {diff_path}")
    return polished_path, diff_path, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Layout-preserving academic .docx rewriter")
    parser.add_argument("--input", required=True, help="Path to source .docx manuscript")
    parser.add_argument("--output-dir", default=None, help="Output directory (defaults to source parent dir)")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--adapter-dir", default="auto")
    parser.add_argument("--best-of-n", type=int, default=4)
    parser.add_argument("--no-strict-nli", action="store_true")
    parser.add_argument("--min-chars", type=int, default=45)
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    args = parser.parse_args()

    from scripts.infer_rewrite import resolve_best_adapter

    cfg = load_config(args.config)
    ad_path = resolve_best_adapter(cfg, args.adapter_dir)
    process_docx(
        input_docx=args.input,
        output_dir=args.output_dir,
        cfg=cfg,
        adapter_dir=ad_path,
        best_of_n=args.best_of_n,
        strict_nli=not args.no_strict_nli,
        backend=args.backend,
        min_chars=args.min_chars,
    )


if __name__ == "__main__":
    main()
