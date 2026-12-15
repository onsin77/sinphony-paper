"""Stage V3-1: Build modern multi-LLM proxy dataset & full-text Chinese formal/academic human corpus.

Sources (all MIT / public-research licensed, zero commercial scraping):
1. `AnxForever/chinese-ai-detection-dataset` (MIT):
   - Modern 2025-2026 LLMs (GPT-5, GPT-4.1-mini, Claude 4.5, DeepSeek V3.2, Gemini 2.5, Kimi-K2, Qwen-Max)
   - C3 (AI rewrite) & C4 (AI polish) with `[SEP]` & meta-chatter cleanly stripped
   - Clean human passages (`Human`, `thucnews`, `hc3_human`)
2. `koakuma/RealDet` (MIT): `MGT_cn_all.jsonl` & `HWT_cn_all.jsonl` (>=140 chars)
3. `neuclir/csl` (pre-2022 Chinese core journals) & `liwu/MNBVC` (`gov`/`co_ann_report`, MIT):
   - Teaches V3 proxy that formal academic/policy Chinese != AI, and builds full-text V3 human body pool.
4. Strictly holds out user's 4 real papers (`user_data/`) from proxy training for leak-free evaluation.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.metrics import compute_burstiness, compute_cliche_stats
from src.runtime import load_config, resolve_path

_META_CHATTER_RE = re.compile(
    r"(?:好的，用户让我|根据您的要求|以下是改写|作为一名AI|作为一个人工智能|\[SEP\])"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def is_clean_zh_prose(text: str, min_len: int = 120, max_len: int = 1200) -> bool:
    s = (text or "").strip()
    if len(s) < min_len or len(s) > max_len:
        return False
    if "\ufffd" in s or _META_CHATTER_RE.search(s):
        return False
    cjk_ratio = len(_CJK_RE.findall(s)) / max(len(s), 1)
    return cjk_ratio >= 0.45


def clean_anx_text(text: str) -> str:
    s = (text or "").replace("[SEP]", "").strip()
    s = re.sub(r"\r\n?", "\n", s)
    return s


def extract_mnbvc_paragraphs(repo_file: str, max_paras: int = 450, source_tag: str = "mnbvc") -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    try:
        local_p = hf_hub_download(repo_id="liwu/MNBVC", filename=repo_file, repo_type="dataset")
    except Exception:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        local_p = hf_hub_download(repo_id="liwu/MNBVC", filename=repo_file, repo_type="dataset")

    out: list[dict[str, Any]] = []
    opener = gzip.open if repo_file.endswith(".gz") else open
    with opener(local_p, "rt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if len(out) >= max_paras:
                break
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            # MNBVC shards store either {"段落": [{"内容": ...}]} or {"text": "..."}
            candidates: list[str] = []
            if isinstance(rec.get("text"), str):
                candidates.extend(re.split(r"\n{2,}", rec["text"]))
            elif isinstance(rec.get("段落"), list):
                for seg in rec["段落"]:
                    if isinstance(seg, dict) and isinstance(seg.get("内容"), str):
                        candidates.append(seg["内容"])
            elif isinstance(rec.get("content"), str):
                candidates.extend(re.split(r"\n{2,}", rec["content"]))

            for c in candidates:
                c_clean = c.strip()
                if is_clean_zh_prose(c_clean, min_len=150, max_len=650):
                    cs = compute_cliche_stats(c_clean)
                    if cs["cliche_per_100chars"] <= 0.4:
                        out.append({"text": c_clean, "source": source_tag})
                        if len(out) >= max_paras:
                            break
    print(f"[V3-Corpus] Extracted {len(out)} clean formal paragraphs from liwu/MNBVC/{repo_file}", flush=True)
    return out


def load_csl_clean(max_items: int, excluded_hashes: set[str], seed: int = 42) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download

    try:
        local_p = hf_hub_download(repo_id="neuclir/csl", filename="data/csl.jsonl.gz", repo_type="dataset")
    except Exception:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        local_p = hf_hub_download(repo_id="neuclir/csl", filename="data/csl.jsonl.gz", repo_type="dataset")

    pool: list[dict[str, Any]] = []
    with gzip.open(local_p, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_items * 8:
                break
            row = json.loads(line)
            abs_txt = (row.get("abstract") or "").strip()
            if not is_clean_zh_prose(abs_txt, min_len=160, max_len=560):
                continue
            h = hashlib.sha1(abs_txt.encode("utf-8")).hexdigest()[:12]
            if h in excluded_hashes:
                continue
            pool.append(
                {
                    "text": abs_txt,
                    "title": (row.get("title") or "").strip(),
                    "discipline": str(row.get("discipline", "academic")),
                    "source": f"csl_{row.get('discipline', 'academic')}",
                }
            )
    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:max_items]
    print(f"[V3-Corpus] Loaded {len(selected)} leak-free CSL core journal abstracts", flush=True)
    return selected


def main() -> None:
    from datasets import load_dataset

    cfg = load_config()
    data_dir = resolve_path(cfg["paths"]["data_dir"], PROJECT_ROOT)
    rep_dir = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT)
    data_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    # Collect hashes from fixed benchmark_test.jsonl to guarantee zero leakage
    bench_hashes: set[str] = set()
    bench_p = data_dir / "benchmark_test.jsonl"
    if bench_p.exists():
        for l in open(bench_p, "r", encoding="utf-8"):
            if l.strip():
                it = json.loads(l)
                for k in ("source_para", "human_ref"):
                    if it.get(k):
                        bench_hashes.add(hashlib.sha1(it[k].strip().encode("utf-8")).hexdigest()[:12])

    proxy_rows: list[dict[str, Any]] = []
    source_counts = Counter()

    # 1. Stream AnxForever/chinese-ai-detection-dataset (2025-2026 frontier LLMs + C3/C4 rewrite/polish + Human)
    print("[V3-Corpus] Streaming AnxForever/chinese-ai-detection-dataset...", flush=True)
    anx_ds = load_dataset("AnxForever/chinese-ai-detection-dataset", split="train", streaming=True)
    caps = {
        "anx_modern_ai": 2200,
        "anx_rewrite_c3c4": 1000,
        "anx_hc3_ai": 600,
        "anx_human": 2200,
    }
    got = Counter()
    for row in anx_ds:
        if all(got[k] >= caps[k] for k in caps):
            break
        txt = clean_anx_text(str(row.get("text", "")))
        if not is_clean_zh_prose(txt, min_len=120, max_len=1200):
            continue
        lbl = int(row.get("label", -1))
        src = str(row.get("source") or "")
        cat = str(row.get("category") or "")
        if lbl == 0:
            if got["anx_human"] < caps["anx_human"]:
                proxy_rows.append({"text": txt, "label": 0, "soft_label": 0.0, "weight": 1.0, "source": f"anx_h_{src or cat}"})
                got["anx_human"] += 1
        elif lbl == 1:
            if cat in ("C3", "C4", "C2"):
                if got["anx_rewrite_c3c4"] < caps["anx_rewrite_c3c4"]:
                    proxy_rows.append({"text": txt, "label": 1, "soft_label": 0.92, "weight": 1.2, "source": f"anx_{cat}"})
                    got["anx_rewrite_c3c4"] += 1
            elif "hc3" in src.lower():
                if got["anx_hc3_ai"] < caps["anx_hc3_ai"]:
                    proxy_rows.append({"text": txt, "label": 1, "soft_label": 1.0, "weight": 0.85, "source": f"anx_{src}"})
                    got["anx_hc3_ai"] += 1
            else:
                if got["anx_modern_ai"] < caps["anx_modern_ai"]:
                    proxy_rows.append({"text": txt, "label": 1, "soft_label": 1.0, "weight": 1.15, "source": f"anx_{src or 'modern'}"})
                    got["anx_modern_ai"] += 1
    print(f"[V3-Corpus] AnxForever collected: {dict(got)}", flush=True)

    # 2. Stream koakuma/RealDet (Chinese GPT-4o & multi-domain human)
    print("[V3-Corpus] Streaming koakuma/RealDet CN subsets...", flush=True)
    for fname, lbl, limit, tag in (
        ("MGT_cn_all.jsonl", 1, 700, "realdet_ai"),
        ("HWT_cn_all.jsonl", 0, 700, "realdet_human"),
    ):
        try:
            ds = load_dataset("koakuma/RealDet", data_files=fname, split="train", streaming=True)
            cnt = 0
            for idx, r in enumerate(ds):
                if cnt >= limit:
                    break
                # Stride slightly to diversify topics/models
                if idx % 3 != 0:
                    continue
                txt = str(r.get("text", "")).strip()
                if not is_clean_zh_prose(txt, min_len=140, max_len=1100):
                    continue
                proxy_rows.append(
                    {"text": txt, "label": lbl, "soft_label": float(lbl), "weight": 1.0, "source": f"{tag}_{r.get('label', '')}"}
                )
                cnt += 1
            print(f"[V3-Corpus] RealDet {fname}: collected {cnt}", flush=True)
        except Exception as e:
            print(f"[V3-Corpus] RealDet {fname} warning: {e}", flush=True)

    # 3. Formal Chinese Human Academic & Policy Prose (CSL + MNBVC Gov/AnnualReport)
    csl_rows = load_csl_clean(max_items=1500, excluded_hashes=bench_hashes, seed=42)
    mnbvc_gov = extract_mnbvc_paragraphs("gov/20230172/GovReport.jsonl.gz", max_paras=400, source_tag="mnbvc_gov")
    mnbvc_corp = extract_mnbvc_paragraphs("co_ann_report/20230125/0.jsonl.gz", max_paras=400, source_tag="mnbvc_report")

    # Add 1,000 formal academic/policy human texts to proxy label=0 so formal register != AI!
    for r in csl_rows[:700]:
        proxy_rows.append({"text": r["text"], "label": 0, "soft_label": 0.0, "weight": 1.25, "source": "csl_academic_human"})
    for r in mnbvc_gov[:200] + mnbvc_corp[:150]:
        proxy_rows.append({"text": r["text"], "label": 0, "soft_label": 0.0, "weight": 1.1, "source": r["source"]})

    # Deduplicate proxy_rows by SHA1 and shuffle
    seen_h: set[str] = set()
    dedup_proxy: list[dict[str, Any]] = []
    for r in proxy_rows:
        h = hashlib.sha1(r["text"].encode("utf-8")).hexdigest()[:16]
        if h not in seen_h:
            seen_h.add(h)
            dedup_proxy.append(r)
            source_counts[r["source"].split("_")[0]] += 1

    rng = random.Random(42)
    rng.shuffle(dedup_proxy)
    proxy_out = data_dir / "v3_proxy_labels.jsonl"
    with open(proxy_out, "w", encoding="utf-8") as fout:
        for r in dedup_proxy:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 4. Save V3 full-text Chinese formal/academic human body corpus (for V3 SFT/DPO/GRPO)
    body_rows: list[dict[str, Any]] = []
    for r in csl_rows:
        body_rows.append({"text": r["text"], "source": r["source"], "context": f"本文题为《{r['title']}》，属于{r['discipline']}领域。" if r["title"] else ""})
    for r in mnbvc_gov + mnbvc_corp:
        body_rows.append({"text": r["text"], "source": r["source"], "context": ""})

    # Append sanitized user pure-human papers (strictly from 02_human_papers/, NEVER 08_bad_rewrites_and_other/)
    ud_human_dir = PROJECT_ROOT / "user_data" / "02_human_papers"
    if ud_human_dir.exists():
        for fp in sorted(ud_human_dir.glob("*.txt")):
            for para in fp.read_text(encoding="utf-8").split("\n\n"):
                p = para.strip()
                if len(p) >= 60:
                    body_rows.append({"text": p, "source": f"user_owned_{fp.stem}", "context": ""})

    body_out = data_dir / "v3_human_academic_body.jsonl"
    with open(body_out, "w", encoding="utf-8") as fout:
        for r in body_rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    lbl_counts = Counter(r["label"] for r in dedup_proxy)
    summary = {
        "v3_proxy_total": len(dedup_proxy),
        "v3_proxy_label_counts": dict(lbl_counts),
        "v3_proxy_source_groups": dict(source_counts),
        "v3_human_body_total": len(body_rows),
        "proxy_file": str(proxy_out),
        "body_file": str(body_out),
    }
    (rep_dir / "v3_corpus_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[V3-Corpus] Done:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
