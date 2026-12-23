"""Stage 1 of V6 Plan C: Deduplicate, clean, and strictly document-group-split 49 Pre-2024 Chinese academic papers.

Key anti-leakage & anti-reward-hacking guarantees (directly resolving R-15):
1. Deduplicates identical papers across directories (`2024年前中文AI论文汇总/`, `cn_papers/`, `中文论文_2023.zip`)
   by content SHA-1 fingerprint, plus extracts `cn_papers/pdf/cjc_gan.pdf`.
2. Excludes English-only papers (`2024年前AI经典论文汇总/`, `papers/`) from Chinese training text, while
   optionally harvesting verified English AI model/algorithm acronyms into `configs/protected_terms.txt`.
3. Performs strict document-level stratified split by discipline (34 train / 6 val / 9 sealed blind test)
   so NO paper ever crosses split boundaries. Writes `data/v6/split_manifest.json` with paragraph-level
   fingerprints for hard leakage assertions in all downstream scripts.
4. Applies symmetric full-width CJK typography normalization (`normalize_cjk_punctuation`) and removes
   LaTeX/MinerU artifacts, headings, captions, formulas, and References sections.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import has_cjk_typography_leak, normalize_cjk_punctuation

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")
_LATEX_INLINE_RE = re.compile(r"\$([^$\n]{1,120})\$")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+(?:\{([^{}]*)\})?")
_REF_HEADER_RE = re.compile(
    r"^(?:参\s*考\s*文\s*献|References?|REFERENCE|附\s*录|致\s*谢|Acknowledgement|基金项目|作者简介)\b",
    re.IGNORECASE,
)
_CAPTION_RE = re.compile(r"^(?:图|表|Fig\.?|Figure|Table|Algorithm|算法)\s*[\d一二三四五六七八九十]+[\.\-\s：:]*")
_HEADING_NUM_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+|[一二三四五六七八九十]+、|第[一二三四五六七八九十\d]+[章节])\S"
)
_META_NOISE_RE = re.compile(
    r"^(?:收稿日期|修改日期|基金项目|通信作者|通讯作者|作者简介|中图分类号|文献标志码|DOI|doi|Abstract|Keywords?|Key\s+words|关键词|文章编号|出版日期|引文格式|http://|https://)",
    re.IGNORECASE,
)
_MATH_SYM_RE = re.compile(r"[=<>±×÷∑∫√∞∈∉⊆⊂∪∩≈≠≤≥→←↔∂∇λμσωαβγθφψΔΩ∏]|\\(?:frac|sum|int|mathbf|mathcal|mathbb|text)")
_BRACKET_CITE_LINE_RE = re.compile(r"^\[\d+\]\s*[A-Za-z\u4e00-\u9fff]")


def clean_academic_text(text: str) -> str:
    """Symmetrically clean MinerU/Word/PDF academic prose to zero-leak full-width Chinese typography."""
    s = (text or "").replace("\u3000", " ").replace("\xa0", " ").strip()
    # Unwrap simple inline LaTeX `$...$` and common math macros
    s = _LATEX_INLINE_RE.sub(lambda m: m.group(1), s)
    for src_tok, dst_tok in (
        ("\\times", "×"),
        ("\\approx", "≈"),
        ("\\le", "≤"),
        ("\\leq", "≤"),
        ("\\ge", "≥"),
        ("\\geq", "≥"),
        ("\\in", "∈"),
        ("\\sqrt", "√"),
        ("\\top", "T"),
        ("\\cdot", "·"),
        ("\\pm", "±"),
        ("\\%", "%"),
    ):
        s = s.replace(src_tok, dst_tok)
    s = _LATEX_CMD_RE.sub(lambda m: m.group(1) or "", s)
    s = re.sub(r"[{}]", "", s)
    # Remove stray PDF hyphenation / soft breaks between Chinese characters
    s = re.sub(r"([\u4e00-\u9fff])\s+([\u4e00-\u9fff])", r"\1\2", s)
    s = normalize_cjk_punctuation(s)
    # Strip any stray leading/trailing unpaired angle brackets or markdown remnants
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def _is_clean_academic_para(text: str, min_chars: int = 60) -> bool:
    s = (text or "").strip()
    if len(s) < min_chars:
        return False
    if _REF_HEADER_RE.match(s) or _CAPTION_RE.match(s) or _META_NOISE_RE.match(s):
        return False
    if _BRACKET_CITE_LINE_RE.match(s):
        return False
    if "http://" in s or "https://" in s or "@" in s:
        return False
    if _HEADING_NUM_RE.match(s) and len(s) <= 55 and not s.endswith("。"):
        return False
    # Must be predominantly Chinese academic prose (allow citations/acronyms in AI/psychology papers)
    cjk_cnt = len(_CJK_RE.findall(s))
    if cjk_cnt < 30 or (cjk_cnt / max(len(s), 1)) < 0.30:
        return False
    # Reject formula-dominant lines or heavy garbled OCR/LaTeX debris
    math_hits = len(_MATH_SYM_RE.findall(s))
    if math_hits >= 10 and (math_hits / max(len(s), 1)) > 0.08:
        return False
    if "\\" in s or "$$" in s:
        return False
    # Must end like a proper sentence/clause (not broken header/table row)
    if not re.search(r"[。！？；）】\]]$", s):
        return False
    if has_cjk_typography_leak(s):
        return False
    return True


def split_to_train_chunks(paras: list[str], min_len: int = 85, max_len: int = 340) -> list[str]:
    """Slice cleaned paragraphs along sentence boundaries into untruncated 85-340 char training chunks."""
    chunks: list[str] = []
    seen: set[str] = set()
    for para in paras:
        if min_len <= len(para) <= max_len:
            k = _sha1_text(para)
            if k not in seen:
                seen.add(k)
                chunks.append(para)
            continue
        if len(para) < min_len:
            continue
        # Sentence-level chunking for long paragraphs (>max_len)
        sents = [x.strip() for x in _SENT_SPLIT_RE.split(para) if x.strip()]
        cur = ""
        for sent in sents:
            if len(sent) > max_len:
                if min_len <= len(cur) <= max_len:
                    k = _sha1_text(cur)
                    if k not in seen and _is_clean_academic_para(cur, min_chars=min_len):
                        seen.add(k)
                        chunks.append(cur)
                cur = ""
                continue
            if len(cur) + len(sent) <= max_len:
                cur += sent
            else:
                if min_len <= len(cur) <= max_len:
                    k = _sha1_text(cur)
                    if k not in seen and _is_clean_academic_para(cur, min_chars=min_len):
                        seen.add(k)
                        chunks.append(cur)
                cur = sent
        if min_len <= len(cur) <= max_len:
            k = _sha1_text(cur)
            if k not in seen and _is_clean_academic_para(cur, min_chars=min_len):
                seen.add(k)
                chunks.append(cur)
    return chunks


def extract_clean_paras_from_docx_bytes(raw: bytes) -> tuple[str, list[str]]:
    doc = Document(io.BytesIO(raw))
    title = ""
    paras: list[str] = []
    in_refs = False
    for p in doc.paragraphs:
        raw_t = (p.text or "").strip()
        if not raw_t:
            continue
        if not title and len(raw_t) >= 4:
            title = raw_t[:80]
        if _REF_HEADER_RE.match(raw_t) and len(raw_t) <= 35:
            in_refs = True
            continue
        if in_refs:
            continue
        st = ((p.style.name if p.style else "") or "").lower()
        if any(k in st for k in ("heading", "title", "toc", "caption", "header", "footer", "标题")):
            continue
        cleaned = clean_academic_text(raw_t)
        if _is_clean_academic_para(cleaned, min_chars=60):
            paras.append(cleaned)
    return title, paras


def extract_clean_paras_from_pdf(pdf_path: Path) -> tuple[str, list[str]]:
    """Extract clean Chinese academic body paragraphs from multi-column or single-column journal PDF."""
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    title = pdf_path.stem
    paras: list[str] = []
    in_refs = False
    for page_idx, page in enumerate(doc):
        h = page.rect.height
        blocks = page.get_text("blocks")
        # Sort by column (left half vs right half for 2-column Chinese journal PDFs) then top-to-bottom
        mid_x = page.rect.width * 0.48
        # Detect if page has 2-column layout by counting narrow blocks on left & right
        left_b, right_b, wide_b = [], [], []
        for b in blocks:
            x0, y0, x1, y1, txt, _bno, btype = b
            if btype != 0 or not txt or not txt.strip():
                continue
            # Drop running headers & page footers
            if y0 < h * 0.065 or y1 > h * 0.935:
                continue
            if (x1 - x0) > page.rect.width * 0.62:
                wide_b.append(b)
            elif x0 < mid_x:
                left_b.append(b)
            else:
                right_b.append(b)
        wide_b.sort(key=lambda b: (b[1], b[0]))
        left_b.sort(key=lambda b: (b[1], b[0]))
        right_b.sort(key=lambda b: (b[1], b[0]))
        ordered = wide_b + left_b + right_b

        for b in ordered:
            raw_blk = str(b[4] or "").strip()
            lines = [ln.strip() for ln in raw_blk.splitlines() if ln.strip()]
            if not lines:
                continue
            joined = ""
            for ln in lines:
                if not joined:
                    joined = ln
                elif re.search(r"[\u4e00-\u9fff，。；：、]$", joined) and re.match(r"^[\u4e00-\u9fff（《“]", ln):
                    joined += ln
                elif joined.endswith("-"):
                    joined = joined[:-1] + ln
                else:
                    joined += " " + ln
            if page_idx == 0 and title == pdf_path.stem and 6 <= len(joined) <= 60 and len(_CJK_RE.findall(joined)) >= 4:
                title = joined
            if _REF_HEADER_RE.match(joined) and len(joined) <= 35:
                in_refs = True
                continue
            if in_refs:
                continue
            cleaned = clean_academic_text(joined)
            if _is_clean_academic_para(cleaned, min_chars=60):
                paras.append(cleaned)
    doc.close()
    return title, paras


def infer_discipline(source_tag: str, filename: str) -> str:
    fn = filename
    if source_tag in ("ai_top_zh", "cn_papers_extra"):
        return "ai_top_journal"
    if "计算机科学与应用" in fn:
        return "cs_app"
    if "数据挖掘" in fn:
        return "data_mining"
    if "金融" in fn:
        return "finance_esg"
    if "心理学进展" in fn:
        return "psychology"
    if any(k in fn for k in ("现代管理", "管理科学与工程", "现代市场营销", "电子商务评论")):
        return "mgmt_mkt_ecom"
    return "cs_app"


def harvest_english_ai_terms(en_dir: Path, protected_terms_path: Path) -> list[str]:
    """Extract well-known technical AI model/method acronyms from the 10 English classic papers."""
    if not en_dir.is_dir():
        return []
    existing = {
        line.strip()
        for line in protected_terms_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    term_re = re.compile(r"\b(?:[A-Z][A-Za-z0-9]{1,12}(?:-[A-Za-z0-9]{1,8})+|[A-Z]{3,8}\d?|[A-Z][a-z]+[A-Z][A-Za-z0-9]{1,12})\b")
    stop = {
        "THE", "AND", "FOR", "WITH", "FROM", "THIS", "THAT", "ARE", "NOT", "ALL", "OUR", "CAN", "HAS", "WAS",
        "FIG", "TABLE", "SECTION", "APPENDIX", "HTTP", "HTTPS", "PDF", "DOI", "URL", "USA", "ACM", "IEEE",
        "ICML", "NEURIPS", "CVPR", "ICLR", "ACL", "EMNLP", "AAAI", "MIT", "GPU", "CPU", "TPU", "API", "RGB",
        "ET", "AL", "EQ", "REF", "VOL", "NO", "PP", "NEW", "YORK", "SAN", "FRANCISCO", "GOOGLE", "OPENAI",
    }
    counts: Counter[str] = Counter()
    for fp in sorted(en_dir.glob("*.docx")):
        doc = Document(str(fp))
        txt = "\n".join(p.text for p in doc.paragraphs if p.text)
        for m in term_re.findall(txt):
            if m.upper() in stop or len(m) < 3 or m.isdigit():
                continue
            counts[m] += 1

    # Curate high-frequency authentic AI method/architecture terms (>= 12 occurrences across classic papers)
    allow_extra = {
        "Transformer", "ResNet", "ResNet-50", "ResNet-101", "ResNet-152", "ImageNet", "BERT", "RoBERTa",
        "GPT-2", "GPT-3", "InstructGPT", "RLHF", "PPO", "DDPM", "ViT", "LoRA", "GAN", "DCGAN", "LayerNorm",
        "BatchNorm", "Dropout", "ReLU", "GELU", "SoftMax", "AdamW", "SGD", "BLEU", "ROUGE", "SQuAD", "GLUE",
        "SuperGLUE", "MNLI", "CIFAR-10", "CIFAR-100", "LSUN", "CelebA", "COCO", "FID", "CLIP", "Seq2Seq",
        "LSTM", "BiLSTM", "Attention", "Multi-Head", "Feed-Forward", "QKV", "Byte-Pair", "BPE", "WordPiece",
    }
    added: list[str] = []
    for term, cnt in counts.most_common(200):
        if term in existing or re.search(r"-\d+", term):
            continue
        if term in allow_extra or (cnt >= 25 and re.match(r"^[A-Z][A-Za-z0-9\-]+$", term) and not term.isupper()):
            added.append(term)
            existing.add(term)
    if added:
        with protected_terms_path.open("a", encoding="utf-8") as f:
            f.write("\n# V6 Harvested Classic AI Architecture & Benchmark Terms\n")
            for t in sorted(added):
                f.write(t + "\n")
    return sorted(added)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Prepare & seal V6 cross-discipline Chinese academic corpus")
    parser.add_argument("--corpus-dir", type=str, required=True, help="External corpus root directory")
    parser.add_argument("--seed", type=int, default=202606)
    parser.add_argument("--update-terms", action="store_true", help="Also harvest EN AI terms into configs/protected_terms.txt")
    args = parser.parse_args()

    corpus_root = Path(args.corpus_dir)
    if not corpus_root.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_root}")

    out_dir = PROJECT_ROOT / "data" / "v6"
    rep_dir = PROJECT_ROOT / "reports" / "v6"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    # 1. Harvest all candidate Chinese papers with content-hash deduplication
    raw_docs: list[dict[str, Any]] = []
    seen_doc_sigs: dict[str, str] = {}
    dup_count = 0

    def _register_doc(source_tag: str, display_name: str, title: str, paras: list[str]) -> None:
        nonlocal dup_count
        if len(paras) < 8:
            return
        sig = hashlib.sha1("".join(_norm_key(p) for p in paras[:5]).encode("utf-8")).hexdigest()[:16]
        if sig in seen_doc_sigs:
            dup_count += 1
            return
        seen_doc_sigs[sig] = display_name
        chunks = split_to_train_chunks(paras, min_len=85, max_len=340)
        if len(chunks) < 5:
            return
        disc = infer_discipline(source_tag, display_name)
        raw_docs.append(
            {
                "doc_id": f"{disc}_{sig[:10]}",
                "doc_sig": sig,
                "source_tag": source_tag,
                "filename": display_name,
                "title": title,
                "discipline": disc,
                "n_full_paras": len(paras),
                "n_train_chunks": len(chunks),
                "total_chars": sum(len(p) for p in paras),
                "full_body_paras": paras,
                "train_chunks": chunks,
            }
        )

    # 1a. 2024年前中文AI论文汇总 (9 软件学报 top Chinese AI surveys)
    ai_zh_dir = corpus_root / "2024年前中文AI论文汇总"
    if ai_zh_dir.is_dir():
        for fp in sorted(ai_zh_dir.glob("*.docx")):
            title, paras = extract_clean_paras_from_docx_bytes(fp.read_bytes())
            _register_doc("ai_top_zh", fp.name, title, paras)

    # 1b. cn_papers (deduplicates copies of above; picks up unique test_cjc_cnn.docx & pdf/cjc_gan.pdf)
    cn_dir = corpus_root / "cn_papers"
    if cn_dir.is_dir():
        for fp in sorted(cn_dir.rglob("*.docx")):
            if "testmath" in fp.name.lower():
                continue
            title, paras = extract_clean_paras_from_docx_bytes(fp.read_bytes())
            _register_doc("cn_papers_extra", fp.name, title, paras)
        gan_pdf = cn_dir / "pdf" / "cjc_gan.pdf"
        if gan_pdf.is_file():
            title, paras = extract_clean_paras_from_pdf(gan_pdf)
            _register_doc("cn_papers_extra", gan_pdf.name, title, paras)

    # 1c. 中文论文_2023.zip (38 cross-discipline 2023 OA Chinese papers)
    zip_fp = corpus_root / "中文论文_2023.zip"
    if zip_fp.is_file():
        with zipfile.ZipFile(zip_fp, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir():
                    continue
                fn = info.filename
                if not (info.flag_bits & 0x800):
                    try:
                        fn = fn.encode("cp437").decode("gbk")
                    except Exception:
                        pass
                if fn.lower().endswith(".docx"):
                    base_name = Path(fn).name
                    title, paras = extract_clean_paras_from_docx_bytes(zf.read(info))
                    _register_doc("hans_oa_2023", base_name, title, paras)

    # 2. Deterministic stratified document-level split: 34 train / 6 val / 9 sealed blind test
    # Quotas per discipline: (val_count, blind_test_count)
    split_quotas: dict[str, tuple[int, int]] = {
        "ai_top_journal": (2, 2),
        "cs_app": (2, 2),
        "data_mining": (0, 1),
        "finance_esg": (1, 1),
        "psychology": (1, 1),
        "mgmt_mkt_ecom": (0, 2),
    }

    by_disc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in raw_docs:
        by_disc[d["discipline"]].append(d)

    rng = random.Random(args.seed)
    train_docs: list[dict[str, Any]] = []
    val_docs: list[dict[str, Any]] = []
    blind_docs: list[dict[str, Any]] = []

    for disc in sorted(by_disc.keys()):
        items = sorted(by_disc[disc], key=lambda x: x["filename"])
        rng.shuffle(items)
        n_val, n_test = split_quotas.get(disc, (0, 1))
        # Special guarantee for ai_top_journal: place 1 CJC (cn_papers_extra) + 1 JOS (ai_top_zh) in sealed blind test!
        if disc == "ai_top_journal":
            cjc_items = [x for x in items if x["source_tag"] == "cn_papers_extra"]
            jos_items = [x for x in items if x["source_tag"] == "ai_top_zh"]
            picked_test = cjc_items[:1] + jos_items[:1]
            rest = cjc_items[1:] + jos_items[1:]
            picked_val = rest[:n_val]
            picked_train = rest[n_val:]
        else:
            picked_test = items[:n_test]
            picked_val = items[n_test : n_test + n_val]
            picked_train = items[n_test + n_val :]

        for x in picked_train:
            x["split"] = "train"
            train_docs.append(x)
        for x in picked_val:
            x["split"] = "val"
            val_docs.append(x)
        for x in picked_test:
            x["split"] = "blind_test"
            blind_docs.append(x)

    # 3. Verify ZERO paragraph overlap between splits (hard leakage assertion)
    def _collect_hashes(docs: list[dict[str, Any]]) -> set[str]:
        hs: set[str] = set()
        for d in docs:
            for p in d["full_body_paras"] + d["train_chunks"]:
                hs.add(_sha1_text(p))
        return hs

    train_h = _collect_hashes(train_docs)
    val_h = _collect_hashes(val_docs)
    blind_h = _collect_hashes(blind_docs)
    # Remove any rare boilerplate sentence (e.g., identical journal sentence) that collides with blind/val
    forbidden_train = val_h | blind_h
    for d in train_docs:
        d["train_chunks"] = [c for c in d["train_chunks"] if _sha1_text(c) not in forbidden_train]
        d["n_train_chunks"] = len(d["train_chunks"])
    for d in val_docs:
        d["train_chunks"] = [c for c in d["train_chunks"] if _sha1_text(c) not in blind_h]
        d["n_train_chunks"] = len(d["train_chunks"])

    # Hard verify 0 intersection on train_chunks vs blind/val
    assert not ({_sha1_text(c) for d in train_docs for c in d["train_chunks"]} & blind_h)
    assert not ({_sha1_text(c) for d in train_docs for c in d["train_chunks"]} & val_h)
    assert not ({_sha1_text(c) for d in val_docs for c in d["train_chunks"]} & blind_h)

    # 4. Write sealed split_manifest.json + JSONL datasets
    manifest = {
        "version": "v6-plan-c",
        "seed": args.seed,
        "total_unique_zh_docs": len(raw_docs),
        "duplicates_skipped": dup_count,
        "split_counts": {"train": len(train_docs), "val": len(val_docs), "blind_test": len(blind_docs)},
        "discipline_breakdown": {
            disc: {
                "train": sum(1 for d in train_docs if d["discipline"] == disc),
                "val": sum(1 for d in val_docs if d["discipline"] == disc),
                "blind_test": sum(1 for d in blind_docs if d["discipline"] == disc),
            }
            for disc in sorted(by_disc.keys())
        },
        "documents": [
            {
                "doc_id": d["doc_id"],
                "doc_sig": d["doc_sig"],
                "split": d["split"],
                "discipline": d["discipline"],
                "source_tag": d["source_tag"],
                "filename": d["filename"],
                "title": d["title"],
                "n_full_paras": d["n_full_paras"],
                "n_train_chunks": d["n_train_chunks"],
                "total_chars": d["total_chars"],
            }
            for d in (train_docs + val_docs + blind_docs)
        ],
        "sealed_blind_para_hashes": sorted(blind_h),
        "sealed_val_para_hashes": sorted(val_h),
    }
    (out_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def _write_chunk_jsonl(fp: Path, docs: list[dict[str, Any]]) -> int:
        n = 0
        with fp.open("w", encoding="utf-8") as f:
            for d in docs:
                for idx, chunk in enumerate(d["train_chunks"]):
                    row = {
                        "id": f"{d['doc_id']}_c{idx:04d}",
                        "doc_id": d["doc_id"],
                        "discipline": d["discipline"],
                        "source_tag": d["source_tag"],
                        "split": d["split"],
                        "text": chunk,
                        "char_len": len(chunk),
                    }
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    n += 1
        return n

    n_train_chunks = _write_chunk_jsonl(out_dir / "v6_train_human.jsonl", train_docs)
    n_val_chunks = _write_chunk_jsonl(out_dir / "v6_val_human.jsonl", val_docs)

    with (out_dir / "v6_blind_test_docs.jsonl").open("w", encoding="utf-8") as f:
        for d in blind_docs:
            f.write(
                json.dumps(
                    {
                        "doc_id": d["doc_id"],
                        "discipline": d["discipline"],
                        "source_tag": d["source_tag"],
                        "filename": d["filename"],
                        "title": d["title"],
                        "full_body_paras": d["full_body_paras"],
                        "train_chunks": d["train_chunks"],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    added_terms: list[str] = []
    if args.update_terms:
        added_terms = harvest_english_ai_terms(
            corpus_root / "2024年前AI经典论文汇总",
            PROJECT_ROOT / "configs" / "protected_terms.txt",
        )

    train_lens = [len(c) for d in train_docs for c in d["train_chunks"]]
    val_lens = [len(c) for d in val_docs for c in d["train_chunks"]]
    summary = {
        "unique_zh_docs": len(raw_docs),
        "duplicates_skipped": dup_count,
        "split_docs": manifest["split_counts"],
        "discipline_breakdown": manifest["discipline_breakdown"],
        "train_chunks_total": n_train_chunks,
        "train_chunks_median_len": int(statistics.median(train_lens)) if train_lens else 0,
        "val_chunks_total": n_val_chunks,
        "val_chunks_median_len": int(statistics.median(val_lens)) if val_lens else 0,
        "blind_docs_total": len(blind_docs),
        "blind_full_paras_total": sum(d["n_full_paras"] for d in blind_docs),
        "en_terms_added_count": len(added_terms),
        "en_terms_added": added_terms,
        "zero_leakage_verified": True,
    }
    (rep_dir / "stage1_corpus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
