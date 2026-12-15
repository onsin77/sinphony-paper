"""Archive & sanitize user-provided papers into user_data/ and export clean .docx.

Actions:
1. Convert `paper_merged(2).md` -> `user_data/01_vip_reports/paper_merged_for_vip_upload.docx`
   (clean Word headings, tables, readable math without raw Markdown `#`/`$$`/`|---|`, `w:eastAsia="宋体"`/`"微软雅黑"`).
2. Align `paper_merged(2).md` (AI) <-> `human_paper_merged(2).md` (Human) into
   `user_data/04_human_revisions/transformer_aligned_pairs.jsonl`.
3. Strip cover PII & normalize converted course paper text ->
   `user_data/02_human_papers/xigai_low_altitude_clean.txt`, and archive clean human Transformer prose ->
   `user_data/02_human_papers/transformer_human_clean.txt`.
4. Strip cover PII in isolated sample -> `user_data/08_bad_rewrites_and_other/chaozhou_gemini_deai_clean.txt`
   (NEVER mixed into human SFT pool).
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

RAW_INPUT_DIR = Path(os.environ.get("SINPHONY_RAW_DATA_DIR", str(PROJECT_ROOT / "user_data" / "raw_imports")))
P_HUMAN_MD = RAW_INPUT_DIR / "human_paper_merged(2).md"
P_AI_MD = RAW_INPUT_DIR / "paper_merged(2).md"
P_CHAOZHOU_DOCX = RAW_INPUT_DIR / "chaozhou_sample.docx"
P_XIGAI_TXT = RAW_INPUT_DIR / "xigai_sample.txt"

USER_DATA = PROJECT_ROOT / "user_data"


def clean_latex_for_word(text: str) -> str:
    """Convert inline/display LaTeX snippets into clean plain Unicode math readable by VIP Word parser."""
    s = text.strip()
    s = re.sub(r"^\$\$\s*|\s*\$\$$", "", s)
    # Remove single inline $ delimiters while preserving inner math
    s = re.sub(r"\$([^$\n]+?)\$", r"\1", s)
    replacements = [
        (r"\text{", ""),
        (r"\mathrm{", ""),
        (r"\mathbf{", ""),
        (r"\mathbb{R}", "R"),
        (r"\top", "^T"),
        (r"\times", "×"),
        (r"\cdot", "·"),
        (r"\approx", "≈"),
        (r"\ll", "≪"),
        (r"\le", "≤"),
        (r"\ge", "≥"),
        (r"\infty", "∞"),
        (r"\sqrt", "√"),
        (r"\sum", "Σ"),
        (r"\theta", "θ"),
        (r"\alpha", "α"),
        (r"\beta", "β"),
        (r"\lambda", "λ"),
        (r"\pi", "π"),
        (r"\left", ""),
        (r"\right", ""),
        (r"\,", ""),
        (r"{,}", ","),
    ]
    for old, new in replacements:
        s = s.replace(old, new)
    # Simplify \frac{a}{b} -> (a)/(b)
    s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    # Remove leftover stray braces around simple identifiers/subscripts
    s = re.sub(r"\{([A-Za-z0-9_,\-\+\^\s·]+)\}", r"\1", s)
    # Strip bold/italic markdown markers
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def set_run_font(run, latin: str = "Times New Roman", ea: str = "宋体", size_pt: float = 11.0, bold: bool = False) -> None:
    run.font.name = latin
    run.font.size = Pt(size_pt)
    run.bold = bold
    rpr = run._r.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    rf.set(qn("w:ascii"), latin)
    rf.set(qn("w:hAnsi"), latin)
    rf.set(qn("w:eastAsia"), ea)
    rf.set(qn("w:cs"), latin)


def export_markdown_paper_to_vip_docx(md_path: Path, out_docx: Path, out_paras_jsonl: Path) -> dict[str, Any]:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Cm(2.5)
        sec.bottom_margin = Cm(2.5)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.5)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    n_rpr = normal._element.get_or_add_rPr()
    n_rf = n_rpr.find(qn("w:rFonts")) or OxmlElement("w:rFonts")
    if n_rpr.find(qn("w:rFonts")) is None:
        n_rpr.insert(0, n_rf)
    n_rf.set(qn("w:eastAsia"), "宋体")

    para_records: list[dict[str, Any]] = []
    i = 0
    first_h1_seen = False
    in_refs = False
    cur_section = "摘要"
    table_count = 0

    while i < len(lines):
        raw = lines[i].strip()
        if not raw:
            i += 1
            continue

        # Markdown pipe table
        if raw.startswith("|") and "|" in raw[1:]:
            tbl_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            rows_data = []
            for tl in tbl_lines:
                cells = [clean_latex_for_word(c.strip()) for c in tl.strip("|").split("|")]
                if all(re.fullmatch(r"[-:\s]+", c) for c in cells):
                    continue
                rows_data.append(cells)
            if rows_data:
                ncols = max(len(r) for r in rows_data)
                tbl = doc.add_table(rows=len(rows_data), cols=ncols)
                tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
                tbl_pr = tbl._tbl.tblPr
                tbl_pr.append(
                    parse_xml(
                        f'<w:tblBorders {nsdecls("w")}>'
                        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
                        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="333333"/>'
                        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
                        f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
                        f'</w:tblBorders>'
                    )
                )
                for r_idx, row in enumerate(rows_data):
                    for c_idx in range(ncols):
                        val = row[c_idx] if c_idx < len(row) else ""
                        cell = tbl.cell(r_idx, c_idx)
                        p = cell.paragraphs[0]
                        p.paragraph_format.space_after = Pt(2)
                        run = p.add_run(val)
                        set_run_font(run, "Times New Roman", "宋体", 9.5, bold=(r_idx == 0))
                table_count += 1
            continue

        # Headings
        if raw.startswith("# "):
            title_txt = raw[2:].strip()
            if not first_h1_seen:
                first_h1_seen = True
                p = doc.add_paragraph(style="Title")
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_after = Pt(12)
                run = p.add_run(title_txt)
                set_run_font(run, "Calibri", "黑体", 16.0, bold=True)
            else:
                cur_section = title_txt
                if "参考文献" in title_txt:
                    in_refs = True
                p = doc.add_paragraph(style="Heading 1")
                p.paragraph_format.space_before = Pt(10)
                p.paragraph_format.space_after = Pt(4)
                run = p.add_run(title_txt)
                set_run_font(run, "Calibri", "黑体", 13.0, bold=True)
            i += 1
            continue

        if raw.startswith("## "):
            h2_txt = raw[3:].strip()
            cur_section = h2_txt
            p = doc.add_paragraph(style="Heading 2")
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(3)
            run = p.add_run(h2_txt)
            set_run_font(run, "Calibri", "黑体", 11.5, bold=True)
            i += 1
            continue

        if raw.startswith("### "):
            h3_txt = raw[4:].strip()
            cur_section = h3_txt
            p = doc.add_paragraph(style="Heading 3")
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(2)
            run = p.add_run(h3_txt)
            set_run_font(run, "Calibri", "黑体", 11.0, bold=True)
            i += 1
            continue

        # Display math block $$...$$ (single or multi-line)
        if raw.startswith("$$"):
            math_buf = [raw]
            if not (len(raw) > 2 and raw.endswith("$$")):
                i += 1
                while i < len(lines):
                    math_buf.append(lines[i].strip())
                    if lines[i].strip().endswith("$$"):
                        break
                    i += 1
            eq_clean = clean_latex_for_word(" ".join(math_buf))
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            run = p.add_run(eq_clean)
            set_run_font(run, "Cambria Math", "宋体", 10.5, bold=False)
            i += 1
            continue

        # Normal body / keyword / reference paragraph
        clean_txt = clean_latex_for_word(raw)
        p = doc.add_paragraph()
        if not in_refs and not clean_txt.startswith("关键词"):
            p.paragraph_format.first_line_indent = Cm(0.74)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(clean_txt)
        set_run_font(run, "Times New Roman", "宋体", 10.5 if not in_refs else 9.5, bold=clean_txt.startswith("关键词"))
        if not in_refs and not clean_txt.startswith("关键词") and len(clean_txt) >= 50:
            para_records.append(
                {
                    "idx": len(para_records),
                    "section": cur_section,
                    "text_word": clean_txt,
                    "text_raw_md": raw,
                }
            )
        i += 1

    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    with open(out_paras_jsonl, "w", encoding="utf-8") as fout:
        for r in para_records:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    return {"out_docx": str(out_docx), "body_paras": len(para_records), "tables": table_count}


def extract_md_section_paras(md_path: Path) -> list[dict[str, str]]:
    res: list[dict[str, str]] = []
    cur_sec = "摘要"
    in_refs = False
    for raw in re.split(r"\r?\n\s*\r?\n", md_path.read_text(encoding="utf-8")):
        s = raw.strip()
        if not s:
            continue
        if s.startswith("#"):
            hdr = s.lstrip("#").strip()
            if "参考文献" in hdr:
                in_refs = True
            else:
                cur_sec = hdr
            continue
        if in_refs or s.startswith("$$") or s.startswith("|") or s.startswith("关键词"):
            continue
        if len(s) >= 60:
            res.append({"section": cur_sec, "text": s})
    return res


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    sa = {a[i : i + n] for i in range(max(0, len(a) - n + 1))}
    sb = {b[i : i + n] for i in range(max(0, len(b) - n + 1))}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(len(sa | sb), 1)


def align_transformer_papers(ai_md: Path, human_md: Path, out_jsonl: Path) -> int:
    ai_paras = extract_md_section_paras(ai_md)
    hm_paras = extract_md_section_paras(human_md)

    # Greedy best-match by trigram Jaccard within same major chapter + minimum similarity 0.16
    used_h: set[int] = set()
    aligned: list[dict[str, Any]] = []
    for a_idx, ap in enumerate(ai_paras):
        best_j = -1
        best_sim = 0.0
        for h_idx, hp in enumerate(hm_paras):
            if h_idx in used_h:
                continue
            sim = char_ngram_jaccard(ap["text"], hp["text"], n=3)
            if sim > best_sim:
                best_sim = sim
                best_j = h_idx
        if best_j >= 0 and best_sim >= 0.16:
            used_h.add(best_j)
            aligned.append(
                {
                    "id": f"transformer_pair_{len(aligned):02d}",
                    "section": ap["section"],
                    "source_para": ap["text"],
                    "human_ref": hm_paras[best_j]["text"],
                    "trigram_jaccard": round(best_sim, 4),
                    "origin": "user_real_ai_vs_human_transformer",
                }
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for rec in aligned:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(aligned)


def clean_xigai_doc(txt_path: Path, out_txt: Path) -> int:
    raw = txt_path.read_text(encoding="utf-8")
    lines = [x.strip() for x in re.split(r"[\r\n]+", raw) if x.strip()]
    # Start right from the abstract (strip cover sheet, student name/ID, college, and formatting instructions)
    start_idx = 0
    for idx, ln in enumerate(lines):
        if ln.startswith("摘要：") or ln.startswith("摘要:"):
            start_idx = idx
            break
    kept: list[str] = []
    typo_fixes = [
        ("更为%-争议", "更为无争议"),
        ("统一的标准9进行", "统一的标准下进行"),
        ("自建固定成本概、", "自建固定成本高、"),
        ("企业按此使用降低了门槛", "企业按次使用降低了门槛"),
        ("把制度性降低了交易成本", "降低了制度性交易成本"),
    ]
    for ln in lines[start_idx:]:
        if re.match(r"^参考文献", ln) or re.match(r"^\[\d+\]", ln):
            break
        if ln.startswith("关键词"):
            continue
        cleaned = ln
        for bad, good in typo_fixes:
            cleaned = cleaned.replace(bad, good)
        if len(cleaned) >= 45:
            kept.append(cleaned)

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n\n".join(kept) + "\n", encoding="utf-8")
    return len(kept)


def clean_chaozhou_docx(docx_path: Path, out_txt: Path) -> int:
    doc = Document(str(docx_path))
    paras = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    start_idx = 0
    for idx, ln in enumerate(paras):
        if ln.startswith("摘要：") or ln.startswith("摘要:"):
            start_idx = idx
            break
    kept: list[str] = []
    for ln in paras[start_idx:]:
        if re.match(r"^参考文献", ln) or re.match(r"^\[\d+\]", ln):
            break
        if ln.startswith("关键词"):
            continue
        if len(ln) >= 45:
            kept.append(ln)
    out_txt.parent.mkdir(parents=True, exist_ok=True)
    out_txt.write_text("\n\n".join(kept) + "\n", encoding="utf-8")
    return len(kept)


def main() -> None:
    for sub in (
        "01_vip_reports",
        "02_human_papers",
        "03_domain_lexicon",
        "04_human_revisions",
        "05_multi_llm_samples",
        "06_vip_false_positives",
        "07_cited_refs_bib",
        "08_bad_rewrites_and_other",
    ):
        (USER_DATA / sub).mkdir(parents=True, exist_ok=True)

    vip_info = export_markdown_paper_to_vip_docx(
        P_AI_MD,
        USER_DATA / "01_vip_reports" / "paper_merged_for_vip_upload.docx",
        USER_DATA / "01_vip_reports" / "paper_merged_paragraphs.jsonl",
    )
    aligned_n = align_transformer_papers(
        P_AI_MD,
        P_HUMAN_MD,
        USER_DATA / "04_human_revisions" / "transformer_aligned_pairs.jsonl",
    )

    # Archive clean human Transformer prose into 02_human_papers
    hm_paras = extract_md_section_paras(P_HUMAN_MD)
    (USER_DATA / "02_human_papers" / "transformer_human_clean.txt").write_text(
        "\n\n".join(p["text"] for p in hm_paras) + "\n", encoding="utf-8"
    )

    xigai_n = clean_xigai_doc(P_XIGAI_TXT, USER_DATA / "02_human_papers" / "xigai_low_altitude_clean.txt")
    chaozhou_n = clean_chaozhou_docx(
        P_CHAOZHOU_DOCX, USER_DATA / "08_bad_rewrites_and_other" / "chaozhou_gemini_deai_clean.txt"
    )

    summary = {
        "vip_upload_docx": vip_info,
        "transformer_aligned_pairs": aligned_n,
        "transformer_human_clean_paras": len(hm_paras),
        "xigai_clean_paras": xigai_n,
        "chaozhou_adversarial_paras": chaozhou_n,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
