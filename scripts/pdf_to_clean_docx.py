"""Convert a structured Chinese academic PDF (single-column) to a clean `.docx` for Release V5 De-AIGC.

Preserves:
- Cover page (if Page 1 contains course/student cover table or cover metadata)
- Title, Author, Heading 1 / Heading 2, indented Body paragraphs (merged cleanly across line & page breaks)
- References section
- Strips footer page numbers without losing any text.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pymupdf
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _join_pdf_lines(a: str, b: str) -> str:
    if not a:
        return b
    if not b:
        return a
    if a.endswith("-") and re.match(r"^[A-Za-z]", b):
        return a + b
    if re.search(r"[A-Za-z0-9\.,;]$", a) and re.match(r"^[A-Za-z0-9]", b):
        return a + " " + b
    return a + b


def _set_run_font(run, cn_font: str = "宋体", en_font: str = "Times New Roman", size_pt: float = 12.0, bold: bool = False):
    run.font.name = en_font
    run.font.size = Pt(size_pt)
    run.bold = bold
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        from docx.oxml import OxmlElement

        rfonts = OxmlElement("w:rFonts")
        rpr.insert(0, rfonts)
    rfonts.set(qn("w:eastAsia"), cn_font)


def _is_cover_page(page_text: str) -> bool:
    t = page_text.strip()
    if len(t) > 500:
        return False
    hits = sum(1 for kw in ("课程论文", "学生姓名", "学    号", "学号", "任课教师", "成绩评定", "提交日期") if kw in t)
    return hits >= 3


_CN_HEADING_RE = re.compile(
    r"^(?:第[一二三四五六七八九十\d]+[章节]|"
    r"[一二三四五六七八九十]+、\S+|"
    r"\d+(?:\.\d+)*\s+\S+|"
    r"摘\s*要|引\s*言|绪\s*论|结\s*语|结\s*论|讨\s*论)$"
)
_REF_HEADER_RE = re.compile(r"^(?:参考文献|参考资料|references|bibliography)$", re.IGNORECASE)
_POST_REF_HEADER_RE = re.compile(r"^(?:致\s*谢|鸣\s*谢|附\s*录|acknowledgements?|appendix.*)$", re.IGNORECASE)
_PAGE_NUM_RE = re.compile(r"^[\-\s—–]*\d+[\-\s—–]*$")


def convert_pdf_to_docx(pdf_path: Path, out_docx: Path) -> dict[str, int]:
    doc = Document()

    # Standard A4 page margins
    for sec in doc.sections:
        sec.top_margin = Cm(2.54)
        sec.bottom_margin = Cm(2.54)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)

    with pymupdf.open(str(pdf_path)) as pdf:
        num_pages = len(pdf)
        start_page = 0
        has_cover = False
        if num_pages >= 2 and _is_cover_page(pdf[0].get_text("text")):
            has_cover = True
            start_page = 1
            cover_lines = [ln.strip() for ln in pdf[0].get_text("text").splitlines() if ln.strip()]
            for ln in cover_lines:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ln.startswith(("《", "(")) else WD_ALIGN_PARAGRAPH.LEFT
                r = p.add_run(ln)
                _set_run_font(r, cn_font="黑体" if ln.startswith("《") else "宋体", size_pt=14.0 if ln.startswith("《") else 12.0, bold=ln.startswith("《"))
            doc.add_page_break()

        # Pass 1: Extract lines per page with relative-height header/footer filtering & dynamic left-margin detection
        pages_lines: list[list[tuple[float, float, float, int, str]]] = []
        body_x0_samples: list[float] = []
        for pno in range(start_page, num_pages):
            page = pdf[pno]
            page_h = float(page.rect.height) or 842.0
            d = page.get_text("dict")
            lines: list[tuple[float, float, float, int, str]] = []
            for b in d["blocks"]:
                if b.get("type") != 0:
                    continue
                for ln in b["lines"]:
                    txt = "".join(sp["text"] for sp in ln["spans"]).strip()
                    if not txt:
                        continue
                    x0, y0, x1, y1 = ln["bbox"]
                    sz = round(float(ln["spans"][0]["size"]), 1)
                    fl = int(ln["spans"][0]["flags"])
                    # Skip footer page numbers (relative to page height)
                    if y0 > page_h * 0.90 and sz <= 10.5 and _PAGE_NUM_RE.match(txt):
                        continue
                    # Skip running page headers (top 8% band, small font)
                    if pno > start_page and y1 < page_h * 0.08 and sz <= 10.5 and len(txt) <= 45:
                        continue
                    lines.append((round(y0, 1), round(x0, 1), sz, fl, txt))
                    if len(txt) >= 18 and not txt.startswith("["):
                        body_x0_samples.append(round(x0, 1))
            lines.sort(key=lambda t: (t[0], t[1]))
            pages_lines.append(lines)

    # Dynamically estimate left body margin (works for 2.0cm, 2.5cm, 3.17cm Word default, US Letter, etc.)
    if body_x0_samples:
        body_x0_samples.sort()
        body_left_x0 = body_x0_samples[max(0, int(len(body_x0_samples) * 0.15))]
    else:
        body_left_x0 = 71.0
    indent_x0_thresh = body_left_x0 + 12.0
    heading_x0_max = body_left_x0 + 14.0

    items: list[tuple[str, str]] = []
    cur_kind: str | None = None
    cur_text = ""
    in_refs = False

    def flush() -> None:
        nonlocal cur_kind, cur_text
        if cur_text.strip():
            items.append((cur_kind or "Body", cur_text.strip()))
        cur_kind = None
        cur_text = ""

    for rel_idx, lines in enumerate(pages_lines):
        pno = start_page + rel_idx
        for _y0, x0, sz, _fl, txt in lines:
            if pno == start_page and sz >= 15.0 and len(items) <= 2:
                flush()
                items.append(("Title", txt))
                continue
            if (
                pno == start_page
                and sz >= 13.5
                and len(txt) <= 12
                and len(items) <= 2
                and not _CN_HEADING_RE.match(txt)
                and not _REF_HEADER_RE.match(txt)
                and not _POST_REF_HEADER_RE.match(txt)
            ):
                flush()
                items.append(("Author", txt))
                continue
            if _REF_HEADER_RE.match(txt):
                flush()
                items.append(("Heading 1", txt))
                in_refs = True
                continue
            if _POST_REF_HEADER_RE.match(txt):
                flush()
                items.append(("Heading 1", txt))
                in_refs = False
                continue
            if in_refs:
                if re.match(r"^\[\d+\]", txt):
                    flush()
                    cur_kind = "Ref"
                    cur_text = txt
                elif cur_kind is None:
                    cur_kind = "Ref"
                    cur_text = txt
                else:
                    cur_text = _join_pdf_lines(cur_text, txt)
                continue
            if x0 <= heading_x0_max and len(txt) <= 34 and _CN_HEADING_RE.match(txt) and not txt.endswith(("。", "；", "，", ".")):
                flush()
                first_tok = txt.split()[0]
                kind = "Heading 2" if ("." in first_tok and first_tok[0].isdigit()) else "Heading 1"
                items.append((kind, txt))
                continue
            if x0 >= indent_x0_thresh:
                flush()
                cur_kind = "Body"
                cur_text = txt
            else:
                if cur_kind is None:
                    cur_kind = "Body"
                    cur_text = txt
                else:
                    cur_text = _join_pdf_lines(cur_text, txt)
    flush()

    body_count = 0
    for kind, txt in items:
        if kind == "Title":
            p = doc.add_paragraph(style="Title")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(txt)
            _set_run_font(r, cn_font="黑体", size_pt=16.0, bold=True)
        elif kind == "Author":
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(txt)
            _set_run_font(r, cn_font="宋体", size_pt=14.0, bold=False)
        elif kind == "Heading 1":
            p = doc.add_heading(level=1)
            r = p.add_run(txt)
            _set_run_font(r, cn_font="黑体", size_pt=14.0, bold=True)
        elif kind == "Heading 2":
            p = doc.add_heading(level=2)
            r = p.add_run(txt)
            _set_run_font(r, cn_font="黑体", size_pt=12.5, bold=True)
        elif kind == "Ref":
            p = doc.add_paragraph()
            p.paragraph_format.line_spacing = 1.25
            r = p.add_run(txt)
            _set_run_font(r, cn_font="宋体", size_pt=10.5, bold=False)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.first_line_indent = Pt(24)
            p.paragraph_format.line_spacing = 1.5
            r = p.add_run(txt)
            _set_run_font(r, cn_font="宋体", size_pt=12.0, bold=False)
            body_count += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    return {"pages": num_pages, "has_cover": int(has_cover), "total_items": len(items), "body_paras": body_count}


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Chinese academic PDF to clean .docx")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    stats = convert_pdf_to_docx(Path(args.input), Path(args.output))
    print(f"[OK] Converted {args.input} -> {args.output} | {stats}")


if __name__ == "__main__":
    main()
