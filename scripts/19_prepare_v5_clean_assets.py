"""Step 1 of V5 Root-Cause Fix: Harvest ALL unused workspace assets & build 0%-punctuation-leak V5 Proxy Corpus.

Key root-cause fixes over V3.5/V4:
1. Applies `normalize_cjk_punctuation()` to EVERY text across both Human and AI classes AND
   explicitly excludes dirty HC3 Baidu-Zhidao rows with abnormal punctuation shortcuts.
2. Harvests unused high-value assets already on disk:
   - ALL cached non-holdout Tencent Zhuque soft labels from `reports/zhuque_cache.jsonl`
     (including real university course papers: Transformer, 习概, 潮州, plus all 446 distill labels)
   - Official VIP 2026 HTML report 22 spans & fragments (`vip_transformer_spans.jsonl`)
   - Clean long-form Chinese academic/policy human body prose (`v3_human_academic_body.jsonl` +
     optional MNBVC long-form essay/paper shards if available)
3. Strict Zero-Leakage Holdout Contract:
   - 100% excludes `大语言模型综述_课程论文_v4.docx`, `乡村产业振兴_高州荔枝_课程论文_终稿.docx`,
     all 36 `benchmark_test.jsonl` items, AND all 67 `v35_zhuque_val.jsonl` rows!
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import normalize_cjk_punctuation
from src.zhuque_client import _cache_key as zq_cache_key

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")
_LATEX_INLINE_RE = re.compile(r"\$([^$\n]{1,120})\$")


def clean_academic_text(text: str) -> str:
    """Normalize CJK punctuation + strip raw `$` LaTeX delimiters so Human & AI share identical clean typography."""
    s = (text or "").strip()
    # Unwrap simple inline LaTeX `$...$` into plain text matching Word export
    s = _LATEX_INLINE_RE.sub(lambda m: m.group(1), s)
    s = s.replace("\\text{", "").replace("\\mathbb{", "").replace("\\in", "∈").replace("\\top", "T").replace("\\sqrt", "√")
    s = s.replace("\\times", "×").replace("\\approx", "≈").replace("\\le", "≤").replace("\\ge", "≥")
    s = re.sub(r"[{}]", "", s)
    s = normalize_cjk_punctuation(s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text).strip()


def _text_hash(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def _extract_docx_paras(path: Path) -> list[str]:
    if not path.exists():
        return []
    doc = Document(str(path))
    return [p.text.strip() for p in doc.paragraphs if len(p.text.strip()) >= 35]


def build_v5_holdout_forbidden() -> tuple[set[str], list[str]]:
    """Strictly forbid ALL 36 benchmark items, ALL 67 Zhuque val rows, and BOTH new blind test papers."""
    hashes: set[str] = set()
    fps: list[str] = []

    def add(t: str) -> None:
        for variant in (t, clean_academic_text(t)):
            nk = _norm_key(variant)
            if len(nk) < 25:
                return
            hashes.add(hashlib.sha1(nk.encode("utf-8")).hexdigest())
            fps.append(nk[:42])
            if len(nk) > 90:
                fps.append(nk[len(nk) // 2 : len(nk) // 2 + 42])

    # 1. Fixed 36-item benchmark
    for l in open(PROJECT_ROOT / "data" / "benchmark_test.jsonl", "r", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            add(r.get("source_para", ""))
            add(r.get("human_ref", ""))

    # 2. Optional blind holdout papers (provided via SINPHONY_EVAL_DIR env var)
    raw_dir = Path(os.environ.get("SINPHONY_EVAL_DIR", str(PROJECT_ROOT / "user_data" / "eval_papers")))
    blind_docs = [
        raw_dir / "大语言模型综述_课程论文_v4.docx",
        raw_dir / "乡村产业振兴_高州荔枝_课程论文_终稿.docx",
        PROJECT_ROOT / "exports" / "大语言模型综述_V4双引擎降AI版.docx",
        PROJECT_ROOT / "exports" / "乡村产业振兴_高州荔枝_V4双引擎降AI版.docx",
    ]
    for fp in blind_docs:
        for para in _extract_docx_paras(fp):
            add(para)

    # 3. 67 unseen Zhuque val rows
    zq_val_p = PROJECT_ROOT / "data" / "v35_zhuque_val.jsonl"
    if zq_val_p.exists():
        for l in open(zq_val_p, "r", encoding="utf-8"):
            if l.strip():
                add(json.loads(l).get("text", ""))

    return hashes, list(set(fps))


def is_forbidden(text: str, hashes: set[str], fps: list[str]) -> bool:
    nk = _norm_key(text)
    if hashlib.sha1(nk.encode("utf-8")).hexdigest() in hashes:
        return True
    return any(fp in nk for fp in fps)


def slice_clean_chunk(text: str, min_len: int, max_len: int, rng: random.Random) -> str | None:
    s = clean_academic_text(text)
    if min_len <= len(s) <= max_len:
        return s
    paras = [p.strip() for p in re.split(r"\n+", s) if min_len <= len(p.strip()) <= max_len]
    if paras:
        return rng.choice(paras)
    sents = [x.strip() for x in _SENT_SPLIT_RE.split(s) if x.strip()]
    chunks, cur = [], ""
    for sent in sents:
        if len(cur) + len(sent) <= max_len:
            cur += sent
        else:
            if min_len <= len(cur) <= max_len:
                chunks.append(cur)
            cur = sent if len(sent) <= max_len else ""
    if min_len <= len(cur) <= max_len:
        chunks.append(cur)
    return rng.choice(chunks) if chunks else None


def fetch_extra_mnbvc_longform(max_paras: int = 800, seed: int = 42) -> list[dict[str, Any]]:
    """Best-effort pull of compact (<35MB) Chinese formal/gov/wiki shards from liwu/MNBVC."""
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        # Query ONLY compact Chinese formal subdirectories (gov, law, news_peoples_daily, wiki)
        candidates: list[str] = []
        for subdir in ("gov", "law", "news_peoples_daily"):
            try:
                tree = api.list_repo_tree("liwu/MNBVC", path_in_repo=subdir, repo_type="dataset", recursive=True)
                for item in tree:
                    p = getattr(item, "path", "")
                    sz = getattr(item, "size", 0) or 0
                    if p.endswith(".jsonl.gz") and "GovReport" not in p and 0 < sz < 35_000_000:
                        candidates.append(p)
            except Exception:
                continue
        candidates = candidates[:3]
        print(f"[MNBVC Extra] Compact Chinese shards (<35MB): {candidates}", flush=True)
        for rel in candidates:
            if len(out) >= max_paras:
                break
            local = hf_hub_download("liwu/MNBVC", filename=rel, repo_type="dataset")
            with gzip.open(local, "rt", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(out) >= max_paras:
                        break
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    paras = []
                    if isinstance(obj.get("段落"), list):
                        for p in obj["段落"]:
                            if isinstance(p, dict) and p.get("内容"):
                                paras.append(str(p["内容"]))
                    elif isinstance(obj.get("text"), str):
                        paras.append(obj["text"])
                    elif isinstance(obj.get("content"), str):
                        paras.append(obj["content"])
                    for raw in paras:
                        s = clean_academic_text(raw)
                        if 130 <= len(s) <= 450 and len(re.findall(r"[\u4e00-\u9fff]", s)) / max(len(s), 1) >= 0.65:
                            out.append({"text": s, "source": f"mnbvc_extra:{Path(rel).parent.name}"})
                            if len(out) >= max_paras:
                                break
    except Exception as e:
        print(f"[MNBVC Extra] Skipped optional extra download ({e}); using existing local corpus.", flush=True)
    rng.shuffle(out)
    return out[:max_paras]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(2026)
    forb_h, forb_fps = build_v5_holdout_forbidden()

    # Load Zhuque cache map for instant zero-cost soft-label lookup
    zq_cache: dict[str, dict[str, Any]] = {}
    for l in open(PROJECT_ROOT / "reports" / "zhuque_cache.jsonl", "r", encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            zq_cache[r["key"]] = r["response"]

    def lookup_zq_conf(raw_text: str) -> float | None:
        k = zq_cache_key(raw_text.strip(), False)
        if k in zq_cache:
            return float(zq_cache[k].get("softmax_confidence", 0.0))
        return None

    # 1. Clean 67 unseen Zhuque validation rows (strictly normalized to full-width CJK punctuation!)
    val_raw = [json.loads(l) for l in open(PROJECT_ROOT / "data" / "v35_zhuque_val.jsonl", "r", encoding="utf-8") if l.strip()]
    val_clean = [
        {
            "text": clean_academic_text(r["text"]),
            "source": r.get("source", ""),
            "label": int(r["label"]),
            "soft_label": float(r["soft_label"]),
            "weight": 1.0,
        }
        for r in val_raw
    ]
    write_jsonl(PROJECT_ROOT / "data" / "v5_zhuque_val_clean.jsonl", val_clean)

    # 2. Build expanded clean human academic/long-form body pool for Track 2 V5 flywheel!
    v3_body = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v3_human_academic_body.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]
    extra_mnbvc = fetch_extra_mnbvc_longform(max_paras=700, seed=42)
    v3_proxy = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "v3_proxy_labels.jsonl", "r", encoding="utf-8") if l.strip()
    ]

    # Collect clean long-form human body pool (0% HC3, 0% forbidden holdout)
    seen_body: set[str] = set()
    v5_human_body: list[dict[str, Any]] = []

    def add_body(text: str, src: str) -> None:
        s = clean_academic_text(text)
        if not (110 <= len(s) <= 450):
            return
        if is_forbidden(s, forb_h, forb_fps):
            return
        h = _text_hash(s)
        if h in seen_body:
            return
        seen_body.add(h)
        v5_human_body.append({"text": s, "source": src})

    for r in v3_body:
        add_body(r["text"], str(r.get("source", "csl")))
    for r in extra_mnbvc:
        add_body(r["text"], r["source"])
    # Also add clean THUCNews formal paragraphs (non-HC3!)
    for r in v3_proxy:
        if r.get("source") == "anx_h_thucnews":
            chunk = slice_clean_chunk(r["text"], 140, 380, rng)
            if chunk:
                add_body(chunk, "thucnews_formal")

    write_jsonl(PROJECT_ROOT / "data" / "v5_human_body_clean.jsonl", v5_human_body)

    # 3. Collect ALL clean commercial soft-label calibration data (Zhuque cache + VIP 22 spans + User real essays)
    #    Strictly excludes all 36 benchmark items, Paper A, Paper B, and 67 Zhuque val rows!
    comm_seen: set[str] = set()
    comm_rows: list[dict[str, Any]] = []

    def add_comm(raw_text: str, soft: float, weight: float, src: str) -> None:
        s = clean_academic_text(raw_text)
        if len(s) < 45 or is_forbidden(s, forb_h, forb_fps):
            return
        h = _text_hash(s)
        if h in comm_seen:
            return
        comm_seen.add(h)
        comm_rows.append(
            {
                "text": s,
                "source": src,
                "label": 1 if soft >= 0.5 else 0,
                "soft_label": round(float(soft), 4),
                "weight": float(weight),
            }
        )

    # 3a. 379 Zhuque soft-label training rows from Stage B (excluding HC3 if needed? No, normalize ALL punctuation so 0 shortcut!)
    zq_distill = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "zhuque_distill_labels.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    for r in zq_distill:
        add_comm(r["text"], float(r["soft_label"]), 3.0, f"zq_distill:{r.get('bucket', '')}")

    # 3b. Official VIP 2026 HTML 22 spans & fragments (high weight!)
    vip_spans_p = PROJECT_ROOT / "user_data" / "01_vip_reports" / "vip_transformer_spans.jsonl"
    vip_clean_rows: list[dict[str, Any]] = []
    for l in open(vip_spans_p, "r", encoding="utf-8"):
        if not l.strip():
            continue
        r = json.loads(l)
        w = 6.0 if int(r["label"]) == 0 else 5.0
        add_comm(r["text"], float(r["vip_ai_prob"]), w, "vip_2026_span")
        vip_clean_rows.append(
            {
                "text": clean_academic_text(r["text"]),
                "source": "vip_2026_span",
                "label": int(r["label"]),
                "soft_label": float(r["vip_ai_prob"]),
                "weight": w,
            }
        )
        for frag in r.get("frags", []):
            if len(frag) >= 60 and frag != r["text"]:
                wf = 4.0 if int(r["label"]) == 0 else 3.0
                add_comm(frag, float(r["vip_ai_prob"]), wf, "vip_2026_frag")
                vip_clean_rows.append(
                    {
                        "text": clean_academic_text(frag),
                        "source": "vip_2026_frag",
                        "label": int(r["label"]),
                        "soft_label": float(r["vip_ai_prob"]),
                        "weight": wf,
                    }
                )

    # 3c. Harvest unused cached Zhuque scores on user's own earlier papers (习概, 潮州, Transformer Human, Transformer Track1)
    #     NOTE: Paper A (LLM综述) & Paper B (高州荔枝) & 36-item benchmark are 100% excluded by `is_forbidden()`!
    ud = PROJECT_ROOT / "user_data"
    for rel, tag, w in (
        ("02_human_papers/xigai_low_altitude_clean.txt", "user_zq_xigai_human", 3.5),
        ("02_human_papers/transformer_human_clean.txt", "user_zq_trans_human", 3.0),
        ("08_bad_rewrites_and_other/chaozhou_gemini_deai_clean.txt", "user_zq_chaozhou_ai_skill", 3.0),
    ):
        p = ud / rel
        if p.exists():
            for para in p.read_text(encoding="utf-8").split("\n\n"):
                if len(para.strip()) >= 45:
                    zq_p = lookup_zq_conf(para)
                    if zq_p is not None:
                        add_comm(para, zq_p, w, tag)

    # 4. Build length-matched, 0%-HC3-shortcut Public Base (~3,800 rows, ALL normalized to full-width CJK punctuation!)
    seen_pub: set[str] = set(comm_seen)

    def take_pub(pool: list[tuple[str, str, int]], limit: int, min_l: int, max_l: int) -> list[dict[str, Any]]:
        rng.shuffle(pool)
        out: list[dict[str, Any]] = []
        for raw, src, lbl in pool:
            if len(out) >= limit:
                break
            ch = slice_clean_chunk(raw, min_l, max_l, rng)
            if not ch or is_forbidden(ch, forb_h, forb_fps):
                continue
            h = _text_hash(ch)
            if h in seen_pub:
                continue
            seen_pub.add(h)
            out.append(
                {
                    "text": ch,
                    "source": src,
                    "label": int(lbl),
                    "soft_label": 0.92 if int(lbl) == 1 else 0.08,
                    "weight": 1.0,
                }
            )
        return out

    # Note: ZERO `anx_h_hc3_human` / `anx_hc3_chatgpt` in V5 public base to completely eliminate HC3 artifacts!
    csl_h = [(r["text"], f"pub_csl:{r['source']}", 0) for r in v3_body if str(r.get("source", "")).startswith("csl_")]
    gov_h = [(r["text"], "pub_gov:mnbvc", 0) for r in v3_body if r.get("source") == "mnbvc_gov"]
    extra_h = [(r["text"], r["source"], 0) for r in extra_mnbvc]
    news_h = [(r["text"], "pub_news:thucnews", 0) for r in v3_proxy if r.get("source") == "anx_h_thucnews"]
    realdet_h = [(r["text"], "pub_realdet:human", 0) for r in v3_proxy if r.get("source") == "realdet_human_Human"]

    frontier_srcs = {
        "anx_parallel_gpt-4.1-mini",
        "anx_parallel_deepseek-v3.2",
        "anx_parallel_deepseek-v3.2-chat",
        "anx_parallel_cursor2-gpt-5",
        "anx_parallel_claude-haiku-4-5-20251001",
        "anx_parallel_claude-sonnet-4-5",
        "anx_parallel_claude-4.5-sonnet",
        "anx_parallel_claude-4-sonnet",
        "anx_parallel_gemini-2.5-flash",
        "anx_parallel_qwen-max-latest",
        "anx_parallel_Kimi-K2",
        "anx_auto_deepseek",
        "anx_auto_qwen",
        "anx_auto_custom",
    }
    frontier_a = [(r["text"], f"pub_frontier:{r['source']}", 1) for r in v3_proxy if r.get("source") in frontier_srcs]
    rewrite_a = [(r["text"], f"pub_rewrite:{r['source']}", 1) for r in v3_proxy if r.get("source") in ("anx_C2", "anx_C3", "anx_C4")]
    realdet_a = [(r["text"], "pub_realdet:gpt4o", 1) for r in v3_proxy if r.get("source") == "realdet_ai_4o"]

    short_h: list[dict[str, Any]] = []
    short_h.extend(take_pub(csl_h, 580, 110, 320))
    short_h.extend(take_pub(gov_h, 280, 110, 320))
    short_h.extend(take_pub(extra_h, 300, 110, 320))
    short_h.extend(take_pub(news_h, 360, 110, 320))
    short_h.extend(take_pub(realdet_h, 280, 110, 320))

    short_a: list[dict[str, Any]] = []
    short_a.extend(take_pub(frontier_a, 950, 110, 320))
    short_a.extend(take_pub(rewrite_a, 500, 110, 320))
    short_a.extend(take_pub(realdet_a, 350, 110, 320))

    # Equalize short Human & AI counts precisely
    m_short = min(len(short_h), len(short_a))
    short_h, short_a = short_h[:m_short], short_a[:m_short]

    # Multi-paragraph 360-640 char windows (crucial for VIP & Zhuque `is_merge=True`!)
    med_h_pool = list(news_h) + list(extra_h)
    csl_clean = [clean_academic_text(t) for t, _, _ in csl_h if 140 <= len(t) <= 300]
    rng.shuffle(csl_clean)
    for i in range(0, len(csl_clean) - 1, 2):
        med_h_pool.append((csl_clean[i] + "\n" + csl_clean[i + 1], "pub_csl_2para", 0))
    gov_clean = [clean_academic_text(t) for t, _, _ in gov_h if 140 <= len(t) <= 300]
    rng.shuffle(gov_clean)
    for i in range(0, len(gov_clean) - 1, 2):
        med_h_pool.append((gov_clean[i] + "\n" + gov_clean[i + 1], "pub_gov_2para", 0))

    med_h = take_pub(med_h_pool, 350, 360, 640)
    med_a = take_pub(frontier_a + rewrite_a, 350, 360, 640)
    m_med = min(len(med_h), len(med_a))
    med_h, med_a = med_h[:m_med], med_a[:m_med]

    pub_base = short_h + short_a + med_h + med_a

    # Stage A: Full clean public base + commercial soft labels
    stage_a = list(pub_base) + list(comm_rows)
    rng.shuffle(stage_a)

    # Stage B: Commercial VIP+Zhuque soft-label calibration (comm_rows + 2x extra VIP spans + small clean anchors)
    stage_b = list(comm_rows) + list(vip_clean_rows) * 2
    anchors = rng.sample(short_h, min(160, len(short_h))) + rng.sample(short_a, min(160, len(short_a)))
    for r in anchors:
        stage_b.append({**r, "weight": 0.45})
    rng.shuffle(stage_b)

    data_dir = PROJECT_ROOT / "data"
    write_jsonl(data_dir / "v5_proxy_stage_a.jsonl", stage_a)
    write_jsonl(data_dir / "v5_proxy_stage_b.jsonl", stage_b)

    # Verify 0% ASCII CJK punctuation shortcut across BOTH Human & AI!
    def leak_rate(rows: list[dict[str, Any]], lbl: int) -> float:
        sub = [r["text"] for r in rows if int(r["label"]) == lbl]
        if not sub:
            return 0.0
        return round(sum(1 for t in sub if re.search(r"[\u4e00-\u9fff][,\.:;]", t)) / len(sub), 4)

    summary = {
        "v5_human_body_clean_total": len(v5_human_body),
        "extra_mnbvc_pulled": len(extra_mnbvc),
        "commercial_soft_labels_total": len(comm_rows),
        "public_base_total": len(pub_base),
        "public_human_med_len": int(statistics.median(len(r["text"]) for r in pub_base if r["label"] == 0)),
        "public_ai_med_len": int(statistics.median(len(r["text"]) for r in pub_base if r["label"] == 1)),
        "stage_a_total": len(stage_a),
        "stage_b_total": len(stage_b),
        "val_clean_total": len(val_clean),
        "stage_a_ascii_punc_leak_human": leak_rate(stage_a, 0),
        "stage_a_ascii_punc_leak_ai": leak_rate(stage_a, 1),
        "stage_b_ascii_punc_leak_human": leak_rate(stage_b, 0),
        "stage_b_ascii_punc_leak_ai": leak_rate(stage_b, 1),
    }
    (PROJECT_ROOT / "reports" / "v5_clean_corpus_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
