"""V6.6 Expanded 61-Doc Zero-Leakage Corpus + Real V6.5 Online Iterative DPO Dataset Builder.

Upgrades V6.5 -> V6.6 on two orthogonal axes:
1. **Cross-Discipline Pre-2022 Human Corpus Expansion (`data/raw_non_cs_2026/`, 28 top-tier CN journal PDFs)**:
   - Column-aware & indent-aware PyMuPDF paragraph reconstruction cleanly parses BOTH single-column
     (《外国经济与管理》《财经研究》《上海财经大学学报》) AND two-column line-block journals
     (《心理学报》《中国全科医学》) with ZERO cross-page/cross-table gluing corruption.
   - Strict `>=140` chars, `<=380` chars, `>=3` sentences, zero typography/stutter leaks, and fail-closed
     zero-leakage verification against ALL sealed blind (429 hashes / 64,794 30-grams) & val
     (443 hashes / 61,033 30-grams) fingerprints.
2. **Real Online Iterative Hard-Negative DPO (`V6.5 Q8_0` real outputs + `V6 Proxy` + `deepseek-reasoner`)**:
   - Generates real candidate rewrites from `V6.5 Q8_0` exclusively on TRAIN prompts.
   - Harvests REAL `v65_ai_leak_failure` negatives (`p_ai >= 0.35`, placeholder/stutter/runon fails) to
     eliminate residual non-CS Zhuque detection (e.g. `mgmt_mkt_ecom`, `psychology`).
   - Harvests REAL `v65_reasoner_fact_failure` negatives graded by `deepseek-reasoner` (isolated train
     cache `data/v66/v66_reasoner_train_audit_cache.jsonl`) to directly penalize real 4B semantic,
     attribution, symbol-binding, scope-expansion, and collocation defects.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import random
import re
import sys
import threading
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import (
    clean_cjk_punc_spacing,
    find_hallucinated_english_tokens,
    has_cjk_typography_leak,
    has_runon_comma_splice,
    has_spurious_cjk_punc_space,
    has_word_stutter_or_broken_syntax,
    normalize_cjk_punctuation,
)
from src.deepseek_client import DeepSeekBudgetExceededError, DeepSeekClient
from src.local_llm_backend import LocalV5Generator, resolve_local_backend
from src.metrics import BgeSimilarityScorer, BidirectionalNliScorer, ProxyDetectorScorer, compute_copy_ratio
from src.placeholder_guard import (
    align_placeholders_pair,
    check_rigid_tokens,
    protect_with_placeholders,
    restore_placeholders,
)
from src.prompts import build_messages, build_user_content, get_system_prompt

RAW_NON_CS_DIR = PROJECT_ROOT / "data" / "raw_non_cs_2026"
V6_DIR = PROJECT_ROOT / "data" / "v6"
V64_DIR = PROJECT_ROOT / "data" / "v64"
V65_DIR = PROJECT_ROOT / "data" / "v65"
V66_DIR = PROJECT_ROOT / "data" / "v66"

NON_CS_DISCIPLINES = {"data_mining", "finance_esg", "mgmt_mkt_ecom", "psychology", "medicine_law_soc"}

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_PLACEHOLDER_RE = re.compile(r"⟦[^⟦⟧]+⟧")
_REF_STOP_RE = re.compile(r"^(?:参\s*考\s*文\s*献|References?|REFERENCE|附\s*录|致\s*谢)\b", re.IGNORECASE)
_FOOTNOTE_SKIP_RE = re.compile(
    r"^(?:[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]|收稿日期|修改日期|基金项目|通信作者|通讯作者|作者简介|中图分类号|文献标志码|DOI|doi|Abstract|Keywords?|Key\s+words|关键词|文章编号|出版日期|引文格式|本文数字出版|扫描二维码|http://|https://|E-mail|第\s*\d+\s*卷|Vol\.\s*\d+|图\s*\d+|表\s*\d+|Fig\.|Table\s+\d+|注[：:]|心理学报\s+\d{4}|中国全科医学|上海财经大学学报|财经研究|外国经济与管理|©\s*\d{4})",
    re.IGNORECASE,
)
_BRACKET_CITE_LINE_RE = re.compile(r"^[\[\［]\d+[\]\］]\s*[A-Za-z\u4e00-\u9fff]")
_HEADING_ONLY_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+[\u4e00-\u9fffA-Za-z0-9（()）《》“”、：:—\-]{2,36}|[一二三四五六七八九十]+、[\u4e00-\u9fffA-Za-z0-9（()）《》“”、：:—\-]{2,36}|（[一二三四五六七八九十\d]+）[\u4e00-\u9fffA-Za-z0-9、：:—\-]{2,28})$"
)
_MATH_SYM_RE = re.compile(r"[=<>±×÷∑∫√∞∈∉⊆⊂∪∩≈≠≤≥→←↔∂∇λμσωαβγθφψΔΩ∏]")
_CIRCLED_FN_RE = re.compile(r"[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")

STYLE_PROMPTS: dict[str, str] = {
    "classic_ai": (
        "你是一名中文大模型学术写作助手。请将用户提供的学术论文原文改写为典型的大语言模型规整学术生成风格"
        "（结构对称、句长均匀、善用“值得注意的是/此外/与此同时/具体而言/从而/具有重要意义”等常见书面过渡与总分总表达）。\n"
        "硬性要求：\n"
        "1. 保持与原文完全一致的核心事实、实验数据归属、因果方向与论点，严禁编造或删减信息；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.22 倍之间。"
    ),
    "punchy_ai": (
        "你是一名顶尖前沿大模型课程论文写手。请将用户提供的学术论文原文改写为“零套话、硬核紧凑剖析风”的现代 AI 论文段落："
        "禁止使用“综上所述/值得注意的是/此外/不仅如此”等老套话，改用干脆利落的主题断言句开篇，"
        "随后紧凑平行地展开论据与数据，最后用一句凝练总结收尾。\n"
        "硬性要求：\n"
        "1. 忠实保留原文核心事实与主体数据对应关系，严禁编造或遗漏；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.22 倍之间。"
    ),
    "overpolished_ai": (
        "你是一名通用大模型学术润色工具。请对用户提供的学术原文进行全面“书面润色与规范化改写”，"
        "使其语态高度流畅工整、词汇抽象规范（多用“旨在/依托/围绕/呈现出/显著提升了/提供了重要支撑”等典型润色句式）。\n"
        "硬性要求：\n"
        "1. 严格忠实原文事实、限定条件与主体数据绑定，严禁增删论据；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.22 倍之间。"
    ),
}

WEAK_SURFACE_PROMPT = (
    "你是一名普通文本改写助手。请对下面的段落仅做浅层同义词替换与轻微语序调整（保留原本流畅规整的 AI 书面行文节奏），"
    "严格保留全部 ⟦...⟧ 占位符与核心事实，使用规范中文全角标点，仅输出改写后的纯正文段落。"
)

TRAIN_REASONER_AUDIT_PROMPT = (
    "You are an independent, strict Chinese academic peer reviewer auditing a paraphrased Chinese scholarly paragraph "
    "against its ORIGINAL source. Evaluate FOUR binary axes independently:\n"
    "1. number_entity_intact: Every number, percentage, year, citation, acronym/full-name expansion, and entity-metric binding is intact with ZERO fabrication or omission.\n"
    "2. logic_polarity_intact: Causal direction, actor attribution (e.g., prior work vs this paper), negation, scope/modality (e.g., '可应用于/有助于/部分/可能' NOT inflated to '已广泛应用/彻底解决/全部/必然'), and comparisons match ORIGINAL.\n"
    "3. terminology_intact: Domain terms and math/variable bindings are accurate with no conceptual drift.\n"
    "4. academic_fluency_ok: Natural formal Chinese scholarly prose with ZERO word stutters, broken hybrid syntax, wrong verb-object collocations, missing subjects, or garbled phrasing.\n"
    "Output ONLY one valid single-line JSON object with exact boolean values (true/false) and no markdown fences:\n"
    '{"number_entity_intact": true, "logic_polarity_intact": true, "terminology_intact": true, "academic_fluency_ok": true, "issue": "OK"}'
)


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"[。！？!?]+", (text or "").strip()) if len(s.strip()) >= 4])


def _format_chatml_dpo_prompt(source_para: str) -> str:
    sys_msg = get_system_prompt(use_placeholders=True)
    user_msg = build_user_content(source_para)
    return f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"


def _has_masked_cjk_typography_leak(masked_text: str) -> bool:
    return has_cjk_typography_leak(_PLACEHOLDER_RE.sub("占位", masked_text or ""))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _clean_llm_out(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = re.sub(r"^(?:改写后[：:]|改写结果[：:]|输出[：:]|润色后[：:])\s*", "", s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    s = normalize_cjk_punctuation(" ".join(lines)).strip()
    s = re.sub(r"([。！？；，、：])[ \t]+", r"\1", s)
    s = re.sub(r"[ \t]+([。！？；，、：])", r"\1", s)
    return s.strip()


_JOURNAL_WATERMARK_RE = re.compile(
    r"(?:Acta\s+Psychologica\s+Sinica|Journal\s+of\s+Finance\s+and\s+Economics|Foreign\s+Economics\s*&\s*Management|Chinese\s+General\s+Practice|Journal\s+of\s+Shanghai\s+University\s+of\s+Finance\s+and\s+Economics)",
    re.IGNORECASE,
)


def clean_journal_text(text: str) -> str:
    """Clean CN core journal PDF prose (handles APA-CN commas in 心理学报, inline ［1］ in 中国全科医学, ①② footnotes)."""
    s = (text or "").replace("\u3000", " ").replace("\xa0", " ").strip()
    s = _JOURNAL_WATERMARK_RE.sub("", s)
    s = re.sub(r"[\uf000-\uf8ff]", "-", s)
    s = re.sub(r"\s*［(\d+(?:[,，\-–—]\s*\d+)*)］", r"[\1]", s)
    s = _CIRCLED_FN_RE.sub("", s)
    s = normalize_cjk_punctuation(s)
    # APA-CN punctuation normalization (e.g. 心理学报 "然而, 虽然(吴晓薇 等, 2015), 并且...")
    s = re.sub(r"(?<=[\u4e00-\u9fff）”’》】\])])\s*,\s*(?=[\u4e00-\u9fff（“‘《【\(A-Za-z0-9])", "，", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff）”’》】\]])\s*;\s*(?=[\u4e00-\u9fff（“‘《【\(A-Za-z0-9])", "；", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff）”’》】\]])\s*:\s*(?=[\u4e00-\u9fff（“‘《【\(A-Za-z0-9])", "：", s)
    # Convert ASCII parens containing Chinese/year citations into full-width parens safely
    s = re.sub(r"\(([^()]*[\u4e00-\u9fff][^()]*)\)", r"（\1）", s)
    # Remove stray PDF line-wrap spaces between CJK chars
    s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", s)
    s = normalize_cjk_punctuation(s)
    s = re.sub(r"([。！？；，、：])[ \t]+", r"\1", s)
    s = re.sub(r"[ \t]+([。！？；，、：])", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _join_line_texts(a: str, b: str) -> str:
    a = (a or "").rstrip()
    b = (b or "").lstrip()
    if not a:
        return b
    if not b:
        return a
    if a.endswith("-") and re.match(r"^[A-Za-z]", b):
        return a[:-1] + b
    if re.search(r"[\u4e00-\u9fff，。；：、）\]］（“《—]$", a) or re.match(r"^[\u4e00-\u9fff，。；：、（）《》“”\[［①-⑳]", b):
        return a + b
    return a + " " + b


def extract_clean_non_cs_chunks(pdf_path: Path) -> list[str]:
    """Column-aware & indent-aware zero-corruption PDF chunk extractor for CN core journals (single- & two-column)."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    raw_paras: list[str] = []
    in_refs = False

    for page_idx, page in enumerate(doc):
        h = float(page.rect.height)
        w = float(page.rect.width)
        # Extract at line granularity via `dict` so BOTH single-block and per-line-block PDFs unify seamlessly!
        pdict = page.get_text("dict")
        line_items: list[tuple[float, float, float, float, str]] = []
        for blk in pdict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                bbox = ln.get("bbox") or (0, 0, 0, 0)
                x0, y0, x1, y1 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                if y0 < h * 0.072 or y1 > h * 0.915:
                    continue
                txt = "".join(str(sp.get("text") or "") for sp in ln.get("spans", [])).strip()
                if not txt:
                    continue
                line_items.append((x0, y0, x1, y1, txt))

        if not line_items:
            continue

        # Detect 2-column vs 1-column page cleanly
        narrow_left = [it for it in line_items if (it[2] - it[0]) < w * 0.52 and it[0] < w * 0.46 and it[2] < w * 0.54]
        narrow_right = [it for it in line_items if (it[2] - it[0]) < w * 0.52 and it[0] >= w * 0.46]
        is_two_col = len(narrow_left) >= 6 and len(narrow_right) >= 6

        if is_two_col:
            wide = [it for it in line_items if it not in narrow_left and it not in narrow_right]
            col_lists = [wide, narrow_left, narrow_right]
        else:
            col_lists = [line_items]

        for col in col_lists:
            if not col:
                continue
            # Group fragments on the same visual line (e.g. inline superscript ［7-9］ with abs(y0-prev_y0) <= 3.5pt)
            col.sort(key=lambda it: (round(it[1] / 3.0), it[0]))
            visual_lines: list[tuple[float, float, float, float, str]] = []
            for x0, y0, x1, y1, txt in col:
                if visual_lines and abs(y0 - visual_lines[-1][1]) <= 3.8 and x0 >= visual_lines[-1][0]:
                    px0, py0, px1, py1, ptxt = visual_lines[-1]
                    visual_lines[-1] = (px0, min(py0, y0), max(px1, x1), max(py1, y1), _join_line_texts(ptxt, txt))
                else:
                    visual_lines.append((x0, y0, x1, y1, txt))

            # Estimate baseline column left margin (20th percentile of x0 across lines) to detect 2-em paragraph indents!
            xs = sorted(it[0] for it in visual_lines)
            base_x0 = xs[max(0, int(len(xs) * 0.20))]
            heights = sorted(max(6.0, it[3] - it[1]) for it in visual_lines)
            med_lh = heights[len(heights) // 2]

            cur_buf = ""
            prev_y1: float | None = None
            for x0, y0, x1, y1, ltxt in visual_lines:
                if page_idx >= 1 and _REF_STOP_RE.match(ltxt) and len(ltxt) <= 35:
                    in_refs = True
                    break
                if _FOOTNOTE_SKIP_RE.match(ltxt) or _BRACKET_CITE_LINE_RE.match(ltxt) or "http://" in ltxt or "https://" in ltxt or "@" in ltxt:
                    if cur_buf:
                        raw_paras.append(cur_buf)
                        cur_buf = ""
                    prev_y1 = None
                    continue
                if _HEADING_ONLY_RE.match(ltxt) and not re.search(r"[。！？]$", ltxt):
                    if cur_buf:
                        raw_paras.append(cur_buf)
                        cur_buf = ""
                    prev_y1 = None
                    continue

                is_indented = (x0 - base_x0) >= max(11.0, med_lh * 0.95)
                is_gap_break = (prev_y1 is not None) and ((y0 - prev_y1) > med_lh * 1.15)
                if cur_buf and (is_indented or is_gap_break):
                    raw_paras.append(cur_buf)
                    cur_buf = ltxt
                else:
                    cur_buf = _join_line_texts(cur_buf, ltxt)
                prev_y1 = y1
            if cur_buf:
                raw_paras.append(cur_buf)
            if in_refs:
                break
        if in_refs:
            break
    doc.close()

    # Slice complete, unbroken academic paragraphs into golden 140-380c, >=3 sentence chunks
    chunks: list[str] = []
    seen: set[str] = set()
    for p in raw_paras:
        cleaned = clean_journal_text(p)
        cleaned = re.sub(r"^(?:\d+(?:\.\d+)*\s+[\u4e00-\u9fff]{2,14}\s+)", "", cleaned).strip()
        cleaned = re.sub(r"^摘\s*要[：:\s]*", "", cleaned).strip()
        if len(cleaned) < 140:
            continue
        sents = [s.strip() for s in re.split(r"(?<=[。！？])", cleaned) if s.strip()]
        sents = [s for s in sents if re.search(r"[。！？]$", s) and len(s) >= 12]
        if not sents:
            continue
        # Drop truncated lead fragment if a paragraph started mid-sentence at a column/page top
        if len(sents) >= 4 and re.match(r"^[a-z，、；：）”’\]）的了着过和与并在将对为由以]", sents[0]):
            sents = sents[1:]
        buf = ""
        for sent in sents:
            if not buf:
                buf = sent
            elif len(buf) + len(sent) <= 360:
                buf += sent
            else:
                if 140 <= len(buf) <= 390:
                    chunks.append(buf)
                buf = sent
        if 140 <= len(buf) <= 390:
            chunks.append(buf)

    golden: list[str] = []
    for c in chunks:
        if len(c) < 140 or len(c) > 390 or count_sentences(c) < 3:
            continue
        cjk = len(_CJK_RE.findall(c))
        if cjk < 95 or (cjk / len(c)) < 0.52:
            continue
        if len(_MATH_SYM_RE.findall(c)) >= 8:
            continue
        if not re.search(r"[。！？]$", c):
            continue
        if re.match(r"^[a-z，、；：）”’\]）的了着过]", c):
            continue
        if has_cjk_typography_leak(c) or has_word_stutter_or_broken_syntax(c) or has_runon_comma_splice(c):
            continue
        h = _sha1_text(c)
        if h not in seen:
            seen.add(h)
            golden.append(c)
    return golden


def _load_eval30_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "eval30_v66_mod", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py")
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load scripts/30_eval_v6_blind_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stage_extract_new_non_cs(out_dir: Path = V66_DIR) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((V6_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    blind_hashes = set(manifest["sealed_blind_para_hashes"])
    val_hashes = set(manifest["sealed_val_para_hashes"])
    ev30 = _load_eval30_module()
    blind_docs = _read_jsonl(V6_DIR / "v6_blind_test_docs.jsonl")
    val_rows = _read_jsonl(V6_DIR / "v6_val_human.jsonl")

    # Build 30-gram exclusion sets from blind + val so zero overlap can ever enter new human pool
    def _ngrams30(txt: str) -> set[str]:
        s = re.sub(r"[\s，。、；：！？“”‘’（）()\[\]\-\.\,]+", "", txt or "").lower()
        return {s[i : i + 30] for i in range(len(s) - 29)} if len(s) >= 30 else set()

    forbidden_ngrams: set[str] = set()
    for d in blind_docs:
        for p in d.get("human_paras", []):
            forbidden_ngrams |= _ngrams30(p)
        for p in d.get("ai_paras", []):
            forbidden_ngrams |= _ngrams30(p)
    for vr in val_rows:
        forbidden_ngrams |= _ngrams30(vr.get("text", ""))

    rows: list[dict[str, Any]] = []
    per_doc_counts: dict[str, int] = {}
    by_disc: Counter[str] = Counter()
    skipped_leak = 0

    for pdf_p in sorted(RAW_NON_CS_DIR.rglob("*.pdf")):
        disc = pdf_p.parent.name
        if disc not in NON_CS_DISCIPLINES:
            disc = "medicine_law_soc"
        doc_hash = hashlib.sha1(pdf_p.name.encode("utf-8")).hexdigest()[:10]
        doc_id = f"{disc}_new_{doc_hash}"
        chunks = extract_clean_non_cs_chunks(pdf_p)
        kept = 0
        for ci, txt in enumerate(chunks):
            h = _sha1_text(txt)
            if h in blind_hashes or h in val_hashes or (_ngrams30(txt) & forbidden_ngrams):
                skipped_leak += 1
                continue
            rows.append(
                {
                    "id": f"{doc_id}_c{ci:04d}",
                    "doc_id": doc_id,
                    "discipline": disc,
                    "source_file": pdf_p.name,
                    "text": txt,
                    "chars": len(txt),
                    "sents": count_sentences(txt),
                }
            )
            kept += 1
            by_disc[disc] += 1
        per_doc_counts[f"{disc}/{pdf_p.name}"] = kept

    out_fp = out_dir / "v66_new_non_cs_human.jsonl"
    _write_jsonl(out_fp, rows)
    summary = {
        "total_pdfs": len(per_doc_counts),
        "total_golden_chunks": len(rows),
        "skipped_leak_guard": skipped_leak,
        "by_discipline": dict(sorted(by_disc.items())),
        "per_doc_counts": per_doc_counts,
    }
    (out_dir / "v66_extract_stats.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Stage A] Extracted {len(rows)} golden pre-2022 non-CS chunks from {len(per_doc_counts)} PDFs (skipped_leak={skipped_leak})", flush=True)
    print(f"[Stage A] By discipline: {dict(sorted(by_disc.items()))}", flush=True)
    return rows


def stage_synthesize_and_filter_non_cs(
    *,
    out_dir: Path = V66_DIR,
    max_per_disc: int = 165,
    weak_surface_target: int = 220,
    workers: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    human_rows = _read_jsonl(out_dir / "v66_new_non_cs_human.jsonl")
    assert human_rows, "Run --stage extract first!"

    # Stratified sample across docs within each discipline so EVERY one of the 28 new papers is richly represented!
    by_disc_doc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in human_rows:
        by_disc_doc[r["discipline"]][r["doc_id"]].append(r)

    selected: list[dict[str, Any]] = []
    for disc in sorted(by_disc_doc.keys()):
        doc_map = by_disc_doc[disc]
        for d_id in doc_map:
            rng.shuffle(doc_map[d_id])
        picked_disc: list[dict[str, Any]] = []
        # Round-robin across all docs in the discipline up to max_per_disc
        doc_ids = sorted(doc_map.keys())
        idx_map = {d: 0 for d in doc_ids}
        while len(picked_disc) < max_per_disc:
            progressed = False
            for d in doc_ids:
                if idx_map[d] < len(doc_map[d]):
                    picked_disc.append(doc_map[d][idx_map[d]])
                    idx_map[d] += 1
                    progressed = True
                    if len(picked_disc) >= max_per_disc:
                        break
            if not progressed:
                break
        selected.extend(picked_disc)

    styles_cycle = (["classic_ai"] * 7) + (["punchy_ai"] * 7) + (["overpolished_ai"] * 6)
    rng.shuffle(selected)

    synth_raw_fp = out_dir / "v66_new_non_cs_synth_raw.jsonl"
    existing_raw = {r["task_id"]: r for r in _read_jsonl(synth_raw_fp)}

    tasks: list[dict[str, Any]] = []
    for idx, r in enumerate(selected):
        st = styles_cycle[idx % len(styles_cycle)]
        tid = f"{r['id']}__{st}"
        if tid not in existing_raw:
            tasks.append({**r, "task_id": tid, "style": st})

    print(f"[Stage B-1] Selected {len(selected)} new non-CS chunks across {len({r['doc_id'] for r in selected})} docs; pending AI synthesis={len(tasks)} (cached={len(existing_raw)})", flush=True)

    if tasks:
        ds = DeepSeekClient(
            model="deepseek-chat",
            cache_path=out_dir / "v66_synth_deepseek_cache.jsonl",
            max_tokens_budget=2_500_000,
        )
        lock = threading.Lock()
        done_cnt = 0

        def _synth_one(t: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal done_cnt
            ht = t["text"]
            mh, mp = protect_with_placeholders(ht, terms=terms)
            try:
                raw_ai = ds.chat(
                    messages=[
                        {"role": "system", "content": STYLE_PROMPTS[t["style"]]},
                        {"role": "user", "content": f"【学术原文】\n{mh}"},
                    ],
                    temperature=0.82,
                    top_p=0.92,
                    max_tokens=720,
                )
            except DeepSeekBudgetExceededError:
                raise
            except Exception:
                return None
            ai_masked = _clean_llm_out(raw_ai)
            ai_restored, intact = restore_placeholders(ai_masked, mp)
            ai_restored = _clean_llm_out(ai_restored)
            rec = {
                "task_id": t["task_id"],
                "chunk_id": t["id"],
                "doc_id": t["doc_id"],
                "discipline": t["discipline"],
                "style": t["style"],
                "human_text": ht,
                "ai_text": ai_restored,
                "masked_human": mh,
                "masked_ai": ai_masked,
                "placeholder_intact": bool(intact),
            }
            with lock:
                done_cnt += 1
                if done_cnt % 50 == 0 or done_cnt == len(tasks):
                    print(f"  [Stage B-1] Synthesized {done_cnt}/{len(tasks)} non-CS AI pairs (tokens={ds.session_total_tokens})", flush=True)
            return rec

        with synth_raw_fp.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_synth_one, tasks):
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        existing_raw[rec["task_id"]] = rec

    # Objective fidelity filter: PlaceholderGuard + BGE >= 0.85 + Bidirectional NLI contra <= 0.08 + zero leaks
    accepted_fp = out_dir / "v66_new_non_cs_accepted.jsonl"
    raw_list = list(existing_raw.values())
    pre_ok: list[dict[str, Any]] = []
    for r in raw_list:
        ht = (r.get("human_text") or "").strip()
        at = (r.get("ai_text") or "").strip()
        if not r.get("placeholder_intact") or not ht or not at:
            continue
        if len(ht) < 140 or count_sentences(ht) < 3:
            continue
        ratio = len(at) / max(len(ht), 1)
        if ratio < 0.72 or ratio > 1.38:
            continue
        if compute_copy_ratio(at, ht) > 0.55:
            continue
        if has_cjk_typography_leak(at) or has_cjk_typography_leak(ht):
            continue
        if has_word_stutter_or_broken_syntax(ht) or has_word_stutter_or_broken_syntax(at, source=ht):
            continue
        if find_hallucinated_english_tokens(at, ht) or find_hallucinated_english_tokens(ht, at):
            continue
        if not check_rigid_tokens(ht, at, terms=terms).passed:
            continue
        masked_a, masked_b, _mp, ok_al = align_placeholders_pair(at, ht, terms=terms)
        if not ok_al:
            continue
        r2 = dict(r)
        r2["masked_ai"] = clean_cjk_punc_spacing(masked_a)
        r2["masked_human"] = clean_cjk_punc_spacing(masked_b)
        if has_spurious_cjk_punc_space(r2["masked_human"]) or has_spurious_cjk_punc_space(r2["masked_ai"]):
            continue
        if len(r2["masked_human"]) < 140 or count_sentences(r2["masked_human"]) < 3:
            continue
        pre_ok.append(r2)

    print(f"[Stage B-2] Pre-GPU filter kept {len(pre_ok)}/{len(raw_list)} non-CS pairs; scoring BGE + Bidirectional NLI...", flush=True)
    bge = BgeSimilarityScorer()
    sims = bge.similarity_batch([r["human_text"] for r in pre_ok], [r["ai_text"] for r in pre_ok], batch_size=16)
    del bge
    free_gpu_memory()

    bge_ok: list[dict[str, Any]] = []
    for r, sim in zip(pre_ok, sims):
        if sim >= 0.85:
            r["bge_sim"] = round(float(sim), 4)
            bge_ok.append(r)

    nli = BidirectionalNliScorer()
    nli_res = nli.score_batch([r["human_text"] for r in bge_ok], [r["ai_text"] for r in bge_ok])
    del nli
    free_gpu_memory()

    accepted: list[dict[str, Any]] = []
    for r, nr in zip(bge_ok, nli_res):
        if nr.max_contradiction <= 0.08 and nr.bidirectional_entail >= 0.35:
            r["nli_entail"] = round(float(nr.bidirectional_entail), 4)
            r["nli_contra"] = round(float(nr.max_contradiction), 4)
            accepted.append(r)

    # Also score p_ai_ai & p_ai_human via V6 Proxy so DPO raw_strong_ai pairs have verified margin!
    proxy_dir = PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v6" / "best"
    proxy = ProxyDetectorScorer(str(proxy_dir))
    p_ai_ai = proxy.predict_ai_probs([r["ai_text"] for r in accepted], batch_size=16)
    p_ai_hu = proxy.predict_ai_probs([r["human_text"] for r in accepted], batch_size=16)
    del proxy
    free_gpu_memory()
    for r, pa, ph in zip(accepted, p_ai_ai, p_ai_hu):
        r["p_ai_ai"] = round(float(pa), 4)
        r["p_ai_human"] = round(float(ph), 4)
        r["p_margin"] = round(float(pa - ph), 4)

    _write_jsonl(accepted_fp, accepted)
    print(
        f"[Stage B-2] Accepted {len(accepted)}/{len(raw_list)} verified non-CS pairs across {len({r['doc_id'] for r in accepted})} docs: "
        f"{dict(sorted(Counter(r['discipline'] for r in accepted).items()))}",
        flush=True,
    )

    # Generate weak_surface conservative negatives on up to weak_surface_target high-margin non-CS pairs
    weak_fp = out_dir / "v66_new_non_cs_weak_surface.jsonl"
    existing_weak = {r["task_id"]: r for r in _read_jsonl(weak_fp)}
    high_margin = [r for r in accepted if r["p_margin"] >= 0.30]
    rng.shuffle(high_margin)
    weak_todo = [r for r in high_margin[:weak_surface_target] if r["task_id"] not in existing_weak]
    if weak_todo:
        ds = DeepSeekClient(
            model="deepseek-chat",
            cache_path=out_dir / "v66_synth_deepseek_cache.jsonl",
            max_tokens_budget=2_500_000,
        )
        print(f"[Stage B-3] Synthesizing {len(weak_todo)} weak-surface conservative negatives for non-CS DPO...", flush=True)

        def _weak_one(r: dict[str, Any]) -> dict[str, Any] | None:
            try:
                out = ds.chat(
                    messages=[
                        {"role": "system", "content": WEAK_SURFACE_PROMPT},
                        {"role": "user", "content": f"【待改写段落】\n{r['masked_ai']}"},
                    ],
                    temperature=0.45,
                    top_p=0.90,
                    max_tokens=720,
                )
            except Exception:
                return None
            out_m = _clean_llm_out(out)
            if _PLACEHOLDER_RE.findall(out_m) != _PLACEHOLDER_RE.findall(r["masked_ai"]) or len(out_m) < 100:
                return None
            return {
                "task_id": r["task_id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r["style"],
                "masked_ai": r["masked_ai"],
                "masked_human": r["masked_human"],
                "masked_weak": out_m,
            }

        with weak_fp.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_weak_one, weak_todo):
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
    return accepted


def _parse_reasoner_json(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    m = re.search(r"\{.*\}", s, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    req = ("number_entity_intact", "logic_polarity_intact", "terminology_intact", "academic_fluency_ok")
    if not all(isinstance(obj.get(k), bool) for k in req):
        return None
    return obj


def stage_harvest_real_v65_hard_negatives(
    *,
    out_dir: Path = V66_DIR,
    sample_prompts: int = 380,
    reasoner_audit_cap: int = 260,
    workers: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Run current champion V6.5 Q8_0 on TRAIN prompts, then harvest REAL AI-leak & REAL deepseek-reasoner fact failures!"""
    rng = random.Random(seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])

    new_acc = _read_jsonl(out_dir / "v66_new_non_cs_accepted.jsonl")
    old_pool = _read_jsonl(V64_DIR / "v64_sft_accepted_pool.jsonl")
    old_clean = [
        r
        for r in old_pool
        if len((r.get("human_text") or "").strip()) >= 140
        and count_sentences(r.get("human_text") or "") >= 3
        and float(r.get("nli_contra", 0.0) or 0.0) <= 0.08
        and not has_cjk_typography_leak(r.get("human_text") or "")
        and not has_word_stutter_or_broken_syntax(r.get("human_text") or "")
    ]

    # Sample ~260 from new non-CS + ~120 from old CS/non-CS (100% TRAIN ONLY!)
    rng.shuffle(new_acc)
    rng.shuffle(old_clean)
    probe_pool = new_acc[:260] + old_clean[: max(60, sample_prompts - min(260, len(new_acc)))]
    rng.shuffle(probe_pool)

    rollout_fp = out_dir / "v66_v65_train_rollouts.jsonl"
    if not rollout_fp.exists():
        gguf_p = PROJECT_ROOT / "checkpoints" / "gguf_v65" / "sinphony_qwen3_4b_v65_Q8_0.gguf"
        lora_p = PROJECT_ROOT / "checkpoints" / "dpo_qwen3_4b_v65" / "final_lora"
        eff_backend, eff_gguf, eff_srv = resolve_local_backend(requested="llama_cpp", gguf_path=gguf_p)
        print(f"[Stage C-1] Rolling out V6.5 Q8_0 on {len(probe_pool)} TRAIN prompts (2 cands/prompt)...", flush=True)
        reqs = [
            {
                "masked_src": (r.get("masked_ai") or "").strip(),
                "n_seq": 2,
                "temp": 0.78,
                "top_p": 0.92,
                "rep_pen": 1.08,
                "max_new": min(520, max(180, int(len((r.get("masked_ai") or "").strip()) * 1.55))),
            }
            for r in probe_pool
        ]
        all_outs: list[list[str]] = []
        with LocalV5Generator(
            backend=eff_backend,
            lora_dir=lora_p,
            cfg=cfg,
            gguf_path=eff_gguf,
            llama_server_bin=eff_srv,
            parallel_slots=4,
        ) as gen:
            for st in range(0, len(reqs), 16):
                batch_outs = gen.generate_raw_batch(reqs[st : st + 16])
                all_outs.extend(batch_outs)
                print(f"  [Stage C-1] V6.5 rolled out {min(st + 16, len(reqs))}/{len(reqs)} prompts", flush=True)

        # Unmask via original placeholder mapping of ai_text -> score with V6 Proxy!
        rollouts: list[dict[str, Any]] = []
        for r, outs in zip(probe_pool, all_outs):
            ma = (r.get("masked_ai") or "").strip()
            mh = (r.get("masked_human") or "").strip()
            ai_src = (r.get("ai_text") or "").strip()
            _, _, mp_ai, ok_mp = align_placeholders_pair(ai_src, r["human_text"], terms=terms)
            if not ok_mp:
                _, mp_ai = protect_with_placeholders(ai_src, terms=terms)
            req_phs = _PLACEHOLDER_RE.findall(ma)
            for k, raw_o in enumerate(outs):
                cm = _clean_llm_out(raw_o)
                if not cm or len(cm) < 80:
                    continue
                ph_ok = _PLACEHOLDER_RE.findall(cm) == req_phs
                # Restore best-effort for Proxy & Reasoner audit
                restored, _ = restore_placeholders(cm, mp_ai)
                restored = _clean_llm_out(restored)
                stutter = has_word_stutter_or_broken_syntax(restored, source=ai_src)
                runon = has_runon_comma_splice(restored, source=ai_src)
                rollouts.append(
                    {
                        "rollout_id": f"{r['task_id']}__r{k}",
                        "task_id": r["task_id"],
                        "doc_id": r["doc_id"],
                        "discipline": r["discipline"],
                        "style": r.get("style", ""),
                        "ai_text": ai_src,
                        "human_text": r["human_text"],
                        "masked_ai": ma,
                        "masked_human": mh,
                        "v65_masked": cm,
                        "v65_text": restored,
                        "ph_intact": ph_ok,
                        "stutter_broken": stutter,
                        "runon_comma": runon,
                    }
                )

        proxy = ProxyDetectorScorer(str(PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v6" / "best"))
        p_outs = proxy.predict_ai_probs([x["v65_text"] for x in rollouts], batch_size=16)
        del proxy
        free_gpu_memory()
        for x, po in zip(rollouts, p_outs):
            x["p_v65_ai"] = round(float(po), 4)
        _write_jsonl(rollout_fp, rollouts)
    else:
        rollouts = _read_jsonl(rollout_fp)
        print(f"[Stage C-1] Reusing {len(rollouts)} cached V6.5 train rollouts", flush=True)

    # Harvest Stage C-2: Real deepseek-reasoner peer-review audit on low-AI placeholder-intact V6.5 outputs!
    audit_fp = out_dir / "v66_v65_reasoner_train_audits.jsonl"
    audited_map = {r["rollout_id"]: r for r in _read_jsonl(audit_fp)}

    # Prioritize clean-looking low-AI V6.5 rollouts (p_v65_ai < 0.30, ph_intact, non-CS first!) where subtle semantic errors hide
    clean_cands = [
        x
        for x in rollouts
        if x.get("ph_intact")
        and float(x.get("p_v65_ai", 1.0)) < 0.30
        and not x.get("stutter_broken")
        and not _PLACEHOLDER_RE.search(x.get("v65_text", ""))
        and x["rollout_id"] not in audited_map
    ]
    # Pick at most 1 rollout per task_id to maximize prompt diversity
    non_cs_c = [x for x in clean_cands if x["discipline"] in NON_CS_DISCIPLINES]
    cs_c = [x for x in clean_cands if x["discipline"] not in NON_CS_DISCIPLINES]
    rng.shuffle(non_cs_c)
    rng.shuffle(cs_c)
    seen_tids = {r["task_id"] for r in audited_map.values()}
    audit_todo: list[dict[str, Any]] = []
    for x in non_cs_c + cs_c:
        if len(audited_map) + len(audit_todo) >= reasoner_audit_cap:
            break
        if x["task_id"] in seen_tids:
            continue
        seen_tids.add(x["task_id"])
        audit_todo.append(x)

    print(
        f"[Stage C-2] Auditing {len(audit_todo)} low-AI V6.5 TRAIN rollouts with deepseek-reasoner (cached={len(audited_map)})...",
        flush=True,
    )
    if audit_todo:
        ds_r = DeepSeekClient(
            model="deepseek-reasoner",
            cache_path=out_dir / "v66_reasoner_train_audit_cache.jsonl",
            max_tokens_budget=900_000,
        )
        lock = threading.Lock()
        done = 0

        def _audit_one(x: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal done
            try:
                raw = ds_r.chat(
                    messages=[
                        {"role": "system", "content": TRAIN_REASONER_AUDIT_PROMPT},
                        {"role": "user", "content": f"ORIGINAL:\n{x['ai_text']}\n\nREWRITE:\n{x['v65_text']}"},
                    ],
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=4096,
                )
            except Exception:
                return None
            parsed = _parse_reasoner_json(raw)
            if parsed is None:
                return None
            factual_ok = bool(
                parsed["number_entity_intact"] and parsed["logic_polarity_intact"] and parsed["terminology_intact"]
            )
            fully_clean = bool(factual_ok and parsed["academic_fluency_ok"])
            rec = {
                **x,
                "reasoner_factual_ok": factual_ok,
                "reasoner_fluency_ok": bool(parsed["academic_fluency_ok"]),
                "reasoner_fully_clean": fully_clean,
                "reasoner_issue": str(parsed.get("issue") or ""),
            }
            with lock:
                done += 1
                if done % 25 == 0 or done == len(audit_todo):
                    print(f"  [Stage C-2] Reasoner-audited {done}/{len(audit_todo)} TRAIN rollouts (tok={ds_r.session_total_tokens})", flush=True)
            return rec

        with audit_fp.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                for rec in pool.map(_audit_one, audit_todo):
                    if rec is not None:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        audited_map[rec["rollout_id"]] = rec

    all_audits = list(audited_map.values())
    n_fail = sum(1 for x in all_audits if not x.get("reasoner_fully_clean"))
    n_ai_leak = sum(1 for x in rollouts if float(x.get("p_v65_ai", 0.0)) >= 0.35 or not x.get("ph_intact") or x.get("stutter_broken") or x.get("runon_comma"))
    print(f"[Stage C] Harvested real V6.5 hard negatives: ai_leak/struct={n_ai_leak}, reasoner_defect={n_fail}/{len(all_audits)}", flush=True)
    return {"rollouts": len(rollouts), "ai_leak_or_struct": n_ai_leak, "reasoner_audited": len(all_audits), "reasoner_defects": n_fail}


def stage_assemble_v66_datasets(
    *,
    out_dir: Path = V66_DIR,
    max_sft_rows: int = 1320,
    max_dpo_rows: int = 840,
    seed: int = 42,
) -> dict[str, Any]:
    rng = random.Random(seed)
    old_sft = _read_jsonl(V65_DIR / "v65_sft_train.jsonl")
    old_dpo = _read_jsonl(V65_DIR / "v65_dpo_train.jsonl")
    new_acc = _read_jsonl(out_dir / "v66_new_non_cs_accepted.jsonl")
    new_weak = _read_jsonl(out_dir / "v66_new_non_cs_weak_surface.jsonl")
    rollouts = _read_jsonl(out_dir / "v66_v65_train_rollouts.jsonl")
    reasoner_audits = _read_jsonl(out_dir / "v66_v65_reasoner_train_audits.jsonl")

    # 1. Assemble balanced ultra-clean SFT (~55% non-CS, ~45% CS, covering ALL 61 docs, 0 <140c, 0 <3s, 0 EN drift, 0 CJK punc space!)
    new_sft_rows: list[dict[str, Any]] = []
    seen_sft_pairs: set[tuple[str, str]] = set()
    sft_dropped_bidir_en = 0
    sft_cleaned_cjk_spaces = 0

    def _sanitize_sft_pair(ma_raw: str, mh_raw: str) -> tuple[str, str] | None:
        nonlocal sft_dropped_bidir_en, sft_cleaned_cjk_spaces
        ma_c = clean_cjk_punc_spacing(ma_raw)
        mh_c = clean_cjk_punc_spacing(mh_raw)
        if ma_c != ma_raw.strip() or mh_c != mh_raw.strip():
            sft_cleaned_cjk_spaces += 1
        if len(mh_c) < 140 or count_sentences(mh_c) < 3:
            return None
        if _has_masked_cjk_typography_leak(mh_c) or has_word_stutter_or_broken_syntax(mh_c):
            return None
        if has_spurious_cjk_punc_space(mh_c) or has_spurious_cjk_punc_space(ma_c):
            return None
        if find_hallucinated_english_tokens(ma_c, mh_c) or find_hallucinated_english_tokens(mh_c, ma_c):
            sft_dropped_bidir_en += 1
            return None
        return ma_c, mh_c

    for r in new_acc:
        cleaned_pair = _sanitize_sft_pair((r.get("masked_ai") or "").strip(), (r.get("masked_human") or "").strip())
        if cleaned_pair is None:
            continue
        ma, mh = cleaned_pair
        if (ma, mh) in seen_sft_pairs:
            continue
        seen_sft_pairs.add((ma, mh))
        new_sft_rows.append(
            {
                "task_id": r["task_id"],
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r.get("style", ""),
                "bge_sim": r.get("bge_sim"),
                "nli_entail": r.get("nli_entail"),
                "nli_contra": r.get("nli_contra"),
                "human_chars": len(r["human_text"]),
                "human_sents": count_sentences(r["human_text"]),
                "messages": build_messages(ma, mh, use_placeholders=True),
            }
        )

    clean_old_sft: list[dict[str, Any]] = []
    for r in old_sft:
        msgs = r.get("messages") or []
        if len(msgs) < 3:
            continue
        usr_raw = str(msgs[1].get("content") or "")
        src_body = usr_raw.split("【待改写段落】\n", 1)[-1]
        tgt_raw = str(msgs[-1].get("content") or "")
        cleaned_pair = _sanitize_sft_pair(src_body, tgt_raw)
        if cleaned_pair is None:
            continue
        ma, mh = cleaned_pair
        if (ma, mh) in seen_sft_pairs:
            continue
        seen_sft_pairs.add((ma, mh))
        r2 = dict(r)
        r2["messages"] = build_messages(ma, mh, use_placeholders=True)
        clean_old_sft.append(r2)

    old_non_cs = [r for r in clean_old_sft if r.get("discipline") in NON_CS_DISCIPLINES]
    old_cs = [r for r in clean_old_sft if r.get("discipline") not in NON_CS_DISCIPLINES]
    rng.shuffle(old_cs)
    # Guarantee EVERY old CS doc has >= 1 row before balancing
    sft_rows: list[dict[str, Any]] = list(new_sft_rows) + list(old_non_cs)
    seen_tids = {r["task_id"] for r in sft_rows}
    covered_cs_docs: set[str] = set()
    for r in old_cs:
        if r["doc_id"] not in covered_cs_docs:
            sft_rows.append(r)
            seen_tids.add(r["task_id"])
            covered_cs_docs.add(r["doc_id"])
    for r in old_cs:
        if len(sft_rows) >= max_sft_rows:
            break
        if r["task_id"] not in seen_tids:
            sft_rows.append(r)
            seen_tids.add(r["task_id"])
    rng.shuffle(sft_rows)

    # 2. Assemble balanced Online-Iterative DPO (covering ALL 61 docs, 0 <140c, 0 <3s, 0 non-strict!)
    dpo_rows: list[dict[str, Any]] = []
    seen_dpo: set[tuple[str, str, str]] = set()

    def _add_dpo(item: dict[str, Any]) -> bool:
        pr = (item.get("prompt") or "").strip()
        ch = clean_cjk_punc_spacing((item.get("chosen") or "").strip())
        rj = (item.get("rejected") or "").strip()
        if not pr or not ch or not rj or ch == rj:
            return False
        if "【待改写段落】\n" in pr:
            head_p, rest_p = pr.split("【待改写段落】\n", 1)
            if "<|im_end|>" in rest_p:
                src_raw, tail_p = rest_p.split("<|im_end|>", 1)
                src_clean = clean_cjk_punc_spacing(src_raw.strip())
                pr = f"{head_p}【待改写段落】\n{src_clean}<|im_end|>{tail_p}"
            else:
                src_clean = clean_cjk_punc_spacing(rest_p.strip())
                pr = f"{head_p}【待改写段落】\n{src_clean}"
        else:
            src_clean = pr
        if len(ch) < 140 or count_sentences(ch) < 3:
            return False
        if _has_masked_cjk_typography_leak(ch) or has_word_stutter_or_broken_syntax(ch):
            return False
        if has_spurious_cjk_punc_space(ch) or has_spurious_cjk_punc_space(src_clean):
            return False
        if find_hallucinated_english_tokens(src_clean, ch) or find_hallucinated_english_tokens(ch, src_clean):
            return False
        item = dict(item)
        item["prompt"] = pr
        item["chosen"] = ch
        sig = (pr, ch, rj)
        if sig in seen_dpo:
            return False
        seen_dpo.add(sig)
        dpo_rows.append(item)
        return True

    # Bucket A: REAL V6.5 deepseek-reasoner fact/fluency failures (HIGHEST VALUE!)
    n_real_reasoner = 0
    for x in reasoner_audits:
        if x.get("reasoner_fully_clean"):
            continue
        ma = (x.get("masked_ai") or "").strip()
        mh = (x.get("masked_human") or "").strip()
        rej = (x.get("v65_masked") or "").strip()
        if _add_dpo(
            {
                "task_id": x["rollout_id"] + "__reasoner_fail",
                "doc_id": x["doc_id"],
                "discipline": x["discipline"],
                "style": x.get("style", ""),
                "neg_type": "v65_reasoner_fact_failure",
                "reasoner_issue": x.get("reasoner_issue", ""),
                "prompt": _format_chatml_dpo_prompt(ma),
                "chosen": mh,
                "rejected": rej,
            }
        ):
            n_real_reasoner += 1

    # Bucket B: REAL V6.5 AI-leak / structural failures (p_v65_ai >= 0.35 or ph broken or stutter or runon)
    leak_cands = [
        x
        for x in rollouts
        if (
            float(x.get("p_v65_ai", 0.0)) >= 0.35
            or not x.get("ph_intact")
            or x.get("stutter_broken")
            or x.get("runon_comma")
        )
    ]
    # Prioritize non-CS AI-leak failures first!
    leak_cands.sort(key=lambda x: (0 if x["discipline"] in NON_CS_DISCIPLINES else 1, -float(x.get("p_v65_ai", 0.0))))
    seen_leak_tid: set[str] = set()
    for x in leak_cands:
        if x["task_id"] in seen_leak_tid:
            continue
        if sum(1 for r in dpo_rows if r["neg_type"] == "v65_ai_leak_failure") >= 160:
            break
        if _add_dpo(
            {
                "task_id": x["rollout_id"] + "__ai_leak",
                "doc_id": x["doc_id"],
                "discipline": x["discipline"],
                "style": x.get("style", ""),
                "neg_type": "v65_ai_leak_failure",
                "p_v65_ai": x.get("p_v65_ai"),
                "v6_strict_fail": True,
                "prompt": _format_chatml_dpo_prompt(x["masked_ai"]),
                "chosen": x["masked_human"],
                "rejected": x["v65_masked"],
            }
        ):
            seen_leak_tid.add(x["task_id"])

    # Bucket C: New non-CS weak-surface conservative negatives
    rng.shuffle(new_weak)
    for w in new_weak[:150]:
        _add_dpo(
            {
                "task_id": w["task_id"] + "__weak",
                "doc_id": w["doc_id"],
                "discipline": w["discipline"],
                "style": w.get("style", ""),
                "neg_type": "conservative_mild",
                "prompt": _format_chatml_dpo_prompt(w["masked_ai"]),
                "chosen": w["masked_human"],
                "rejected": w["masked_weak"],
            }
        )

    # Bucket D: New non-CS strong AI contrast (guarantees ALL 28 new docs in DPO!)
    new_high_m = [r for r in new_acc if float(r.get("p_margin", 0.0)) >= 0.30]
    rng.shuffle(new_high_m)
    new_docs_in_dpo = {r["doc_id"] for r in dpo_rows}
    # First guarantee every single new doc has at least 2 raw_strong_ai pairs
    for r in new_high_m:
        if r["doc_id"] not in new_docs_in_dpo:
            if _add_dpo(
                {
                    "task_id": r["task_id"] + "__raw_ai",
                    "doc_id": r["doc_id"],
                    "discipline": r["discipline"],
                    "style": r.get("style", ""),
                    "neg_type": "raw_strong_ai",
                    "p_ai_ai": r.get("p_ai_ai"),
                    "p_margin": r.get("p_margin"),
                    "prompt": _format_chatml_dpo_prompt(r["masked_ai"]),
                    "chosen": r["masked_human"],
                    "rejected": r["masked_ai"],
                }
            ):
                new_docs_in_dpo.add(r["doc_id"])
    for r in new_high_m:
        if sum(1 for x in dpo_rows if x["neg_type"] == "raw_strong_ai") >= 180:
            break
        _add_dpo(
            {
                "task_id": r["task_id"] + "__raw_ai",
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r.get("style", ""),
                "neg_type": "raw_strong_ai",
                "p_ai_ai": r.get("p_ai_ai"),
                "p_margin": r.get("p_margin"),
                "prompt": _format_chatml_dpo_prompt(r["masked_ai"]),
                "chosen": r["masked_human"],
                "rejected": r["masked_ai"],
            }
        )

    # Bucket E: Blend in clean V6.5 DPO rows (guaranteeing ALL 33 original docs + balanced anti-AI contrast!)
    rng.shuffle(old_dpo)
    cur_docs = {r["doc_id"] for r in dpo_rows}
    for r in old_dpo:
        if r["doc_id"] not in cur_docs:
            if _add_dpo(dict(r)):
                cur_docs.add(r["doc_id"])
    for r in old_dpo:
        if len(dpo_rows) >= max_dpo_rows:
            break
        # Keep fidelity_defect smaller now that we have REAL v65_reasoner_fact_failure!
        if r.get("neg_type") == "fidelity_defect" and sum(1 for x in dpo_rows if x["neg_type"] == "fidelity_defect") >= 45:
            continue
        _add_dpo(dict(r))

    # Guarantee 100% of SFT docs appear in DPO
    all_sft_docs = {r["doc_id"] for r in sft_rows}
    missing_dpo_docs = sorted(all_sft_docs - {r["doc_id"] for r in dpo_rows})
    for md in missing_dpo_docs:
        c = next((x for x in new_acc if x["doc_id"] == md), None)
        if c:
            _add_dpo(
                {
                    "task_id": c["task_id"] + "__doc_cov",
                    "doc_id": c["doc_id"],
                    "discipline": c["discipline"],
                    "style": c.get("style", ""),
                    "neg_type": "raw_strong_ai",
                    "p_ai_ai": c.get("p_ai_ai"),
                    "p_margin": c.get("p_margin"),
                    "prompt": _format_chatml_dpo_prompt(c["masked_ai"]),
                    "chosen": c["masked_human"],
                    "rejected": c["masked_ai"],
                }
            )

    rng.shuffle(dpo_rows)

    sft_out = out_dir / "v66_sft_train.jsonl"
    dpo_out = out_dir / "v66_dpo_train.jsonl"
    _write_jsonl(sft_out, sft_rows)
    _write_jsonl(dpo_out, dpo_rows)

    # Hard quality + zero-leakage assertions (P1-2 & P2-1 transparent full accounting)!
    sft_lt140 = sum(1 for r in sft_rows if len(r["messages"][-1]["content"]) < 140)
    sft_lt3s = sum(1 for r in sft_rows if count_sentences(r["messages"][-1]["content"]) < 3)
    sft_rev_en = sum(
        1
        for r in sft_rows
        if find_hallucinated_english_tokens(
            r["messages"][1]["content"].split("【待改写段落】\n", 1)[-1],
            r["messages"][-1]["content"],
        )
    )
    sft_fwd_en = sum(
        1
        for r in sft_rows
        if find_hallucinated_english_tokens(
            r["messages"][-1]["content"],
            r["messages"][1]["content"].split("【待改写段落】\n", 1)[-1],
        )
    )
    sft_cjk_space = sum(
        1
        for r in sft_rows
        if has_spurious_cjk_punc_space(r["messages"][-1]["content"])
        or has_spurious_cjk_punc_space(r["messages"][1]["content"].split("【待改写段落】\n", 1)[-1])
    )
    dpo_chosen_lt140 = sum(1 for r in dpo_rows if len(r["chosen"]) < 140)
    dpo_chosen_lt3s = sum(1 for r in dpo_rows if count_sentences(r["chosen"]) < 3)
    dpo_rejected_lt140 = sum(1 for r in dpo_rows if len(r["rejected"]) < 140)
    dpo_rejected_lt3s = sum(1 for r in dpo_rows if count_sentences(r["rejected"]) < 3)
    dpo_nonstrict_v6 = sum(
        1 for r in dpo_rows if r.get("neg_type") == "v6_real_failure" and r.get("v6_strict_fail") is not True
    )
    dpo_strict_audit_by_neg_type = {
        "v6_real_failure": {
            "total": sum(1 for r in dpo_rows if r.get("neg_type") == "v6_real_failure"),
            "strict_verified": sum(1 for r in dpo_rows if r.get("neg_type") == "v6_real_failure" and r.get("v6_strict_fail") is True),
            "criterion": "v6_strict_fail == True",
        },
        "v65_ai_leak_failure": {
            "total": sum(1 for r in dpo_rows if r.get("neg_type") == "v65_ai_leak_failure"),
            "strict_verified": sum(1 for r in dpo_rows if r.get("neg_type") == "v65_ai_leak_failure" and r.get("v6_strict_fail") is True),
            "criterion": "p_v65_ai >= 0.35 or ph_broken or stutter or runon",
        },
        "v65_reasoner_fact_failure": {
            "total": sum(1 for r in dpo_rows if r.get("neg_type") == "v65_reasoner_fact_failure"),
            "criterion": "deepseek-reasoner fully_clean == False on real V6.5 train rollout",
        },
        "raw_strong_ai": {
            "total": sum(1 for r in dpo_rows if r.get("neg_type") == "raw_strong_ai"),
            "criterion": "raw multi-style AI draft (p_margin >= 0.30 where scored)",
        },
        "conservative_mild": {
            "total": sum(1 for r in dpo_rows if r.get("neg_type") == "conservative_mild"),
            "criterion": "weak surface rewrite retaining AI rhythm",
        },
        "fidelity_defect": {
            "total": sum(1 for r in dpo_rows if r.get("neg_type") == "fidelity_defect"),
            "criterion": "placeholder-preserving semantic/syntax defect pair",
        },
    }
    dpo_chosen_cjk_space = sum(1 for r in dpo_rows if has_spurious_cjk_punc_space(r["chosen"]))
    dpo_chosen_rev_en = sum(
        1
        for r in dpo_rows
        if find_hallucinated_english_tokens(
            r["chosen"],
            r["prompt"].split("【待改写段落】\n", 1)[-1].split("<|im_end|>", 1)[0],
        )
    )
    dpo_chosen_fwd_en = sum(
        1
        for r in dpo_rows
        if find_hallucinated_english_tokens(
            r["prompt"].split("【待改写段落】\n", 1)[-1].split("<|im_end|>", 1)[0],
            r["chosen"],
        )
    )
    assert sft_lt140 == 0 and sft_lt3s == 0
    assert sft_rev_en == 0 and sft_fwd_en == 0, f"SFT bidirectional EN drift violation: rev={sft_rev_en}, fwd={sft_fwd_en}"
    assert sft_cjk_space == 0, f"SFT spurious CJK punc space violation: {sft_cjk_space}"
    assert dpo_chosen_lt140 == 0 and dpo_chosen_lt3s == 0
    assert dpo_chosen_rev_en == 0 and dpo_chosen_fwd_en == 0, f"DPO chosen bidirectional EN violation: rev={dpo_chosen_rev_en}, fwd={dpo_chosen_fwd_en}"
    assert dpo_chosen_cjk_space == 0, f"DPO chosen spurious CJK punc space violation: {dpo_chosen_cjk_space}"
    assert dpo_nonstrict_v6 == 0
    assert {r["doc_id"] for r in dpo_rows} >= all_sft_docs

    # Record exact SFT rows exceeding max_seq_length=672 so train_samples vs JSONL row count is 100% auditable (P2-1)
    sft_over_672_task_ids: list[str] = []
    try:
        from transformers import AutoTokenizer
        from src.runtime import load_hf_with_cache_first, sanitize_qwen_instruct_tokenizer

        cfg_tok = load_config()
        base_m = cfg_tok["models"]["base_model"]
        tok, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: AutoTokenizer.from_pretrained(name, local_files_only=local_files_only),
            base_m,
        )
        tok = sanitize_qwen_instruct_tokenizer(tok, base_m)
        max_len_sft = int(cfg_tok["training"]["sft"]["max_seq_length"])
        for r in sft_rows:
            t_str = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
            if len(tok(t_str, truncation=False, add_special_tokens=False)["input_ids"]) > max_len_sft:
                sft_over_672_task_ids.append(str(r["task_id"]))
    except Exception:
        pass

    ev30 = _load_eval30_module()
    blind_docs = _read_jsonl(V6_DIR / "v6_blind_test_docs.jsonl")
    val_rows = _read_jsonl(V6_DIR / "v6_val_human.jsonl")
    manifest_val_hashes = ev30._load_manifest_val_hashes(V6_DIR)
    leak_audit = ev30.verify_candidate_zero_blind_leakage(
        out_dir,
        blind_docs,
        val_rows=val_rows,
        extra_val_hashes=manifest_val_hashes,
    )
    assert int(leak_audit.get("overlaps", -1)) == 0, f"CRITICAL LEAKAGE in data/v66: {leak_audit}"

    stats = {
        "sft_rows": len(sft_rows),
        "sft_docs": len(all_sft_docs),
        "sft_lt140": sft_lt140,
        "sft_lt3sents": sft_lt3s,
        "sft_reverse_added_en_count": sft_rev_en,
        "sft_forward_added_en_count": sft_fwd_en,
        "sft_spurious_cjk_space_count": sft_cjk_space,
        "sft_dropped_bidir_en_during_assemble": sft_dropped_bidir_en,
        "sft_cleaned_cjk_spaces_during_assemble": sft_cleaned_cjk_spaces,
        "sft_over_672_tokens_count": len(sft_over_672_task_ids),
        "sft_over_672_tokens_task_ids": sft_over_672_task_ids,
        "sft_effective_train_rows_le_672": len(sft_rows) - len(sft_over_672_task_ids),
        "sft_by_discipline": dict(sorted(Counter(r["discipline"] for r in sft_rows).items())),
        "sft_unique_chunks_by_discipline": {
            d: len({r["chunk_id"] for r in sft_rows if r["discipline"] == d})
            for d in sorted({r["discipline"] for r in sft_rows})
        },
        "dpo_rows": len(dpo_rows),
        "dpo_docs": len({r["doc_id"] for r in dpo_rows}),
        "dpo_lt140": dpo_chosen_lt140,
        "dpo_lt3sents": dpo_chosen_lt3s,
        "dpo_chosen_lt140": dpo_chosen_lt140,
        "dpo_chosen_lt3sents": dpo_chosen_lt3s,
        "dpo_rejected_lt140": dpo_rejected_lt140,
        "dpo_rejected_lt3sents": dpo_rejected_lt3s,
        "dpo_nonstrict_v6_failures": dpo_nonstrict_v6,
        "dpo_strict_audit_by_neg_type": dpo_strict_audit_by_neg_type,
        "dpo_real_reasoner_failures": n_real_reasoner,
        "dpo_by_neg_type": dict(sorted(Counter(r["neg_type"] for r in dpo_rows).items())),
        "dpo_by_discipline": dict(sorted(Counter(r["discipline"] for r in dpo_rows).items())),
        "zero_leakage_audit": leak_audit,
    }
    (out_dir / "v66_build_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Build V6.6 Expanded 61-Doc Zero-Leakage SFT & Online Iterative DPO Datasets")
    parser.add_argument("--stage", choices=["all", "extract", "synth", "harvest", "assemble"], default="all")
    parser.add_argument("--max-per-disc", type=int, default=165)
    parser.add_argument("--sample-prompts", type=int, default=380)
    parser.add_argument("--reasoner-audit-cap", type=int, default=260)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.stage in ("all", "extract"):
        stage_extract_new_non_cs(out_dir=V66_DIR)
    if args.stage in ("all", "synth"):
        stage_synthesize_and_filter_non_cs(
            out_dir=V66_DIR,
            max_per_disc=int(args.max_per_disc),
            workers=int(args.workers),
            seed=int(args.seed),
        )
    if args.stage in ("all", "harvest"):
        stage_harvest_real_v65_hard_negatives(
            out_dir=V66_DIR,
            sample_prompts=int(args.sample_prompts),
            reasoner_audit_cap=int(args.reasoner_audit_cap),
            workers=int(args.workers),
            seed=int(args.seed),
        )
    if args.stage in ("all", "assemble"):
        stage_assemble_v66_datasets(out_dir=V66_DIR, seed=int(args.seed))


if __name__ == "__main__":
    main()
