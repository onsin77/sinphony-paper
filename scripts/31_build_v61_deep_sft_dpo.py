"""Stage 1-3 of V6.2/V6.3: Equal-Length Deep-Structure Reverse-AI Synthesis & Zero-False-Negative DPO Builder.

Fixes all audited V6.1 & V6.2 root causes without touching historical archives:
1. `prepare`: Reuses the sealed V6 `data/v6/split_manifest.json` document split (33 train / 6 val / 9 blind),
   re-chunks ONLY the 33 train documents with >=3-sentence chunks (no wasted k=2 slices), and strips spurious
   post-punctuation CJK spaces (`[。！？；，、：]\\s+`) inherited from PDF/DOCX extraction.
2. `synthesize`: Equal-length (0.92-1.12x) Deep-Structure 3-style reverse-AI synthesis with NO mandatory
   summary-cliche shortcut (`deep_punchy_ai` is strictly zero-cliche), genuine per-variant rhetorical directives
   and sampling temperatures (zero cache collision across variants), unseen-English hard guard, and 1x auto-retry.
3. `filter`: Exact production-parity GPU gates + strict content-level deduplication:
   - 0.85 <= len(ai)/len(human) <= 1.18 (eliminates 1.55x bloat & compression bias)
   - 0.85 <= BGE <= 0.980 AND char 2-gram Jaccard <= 0.55 AND 13-gram copy <= 0.22
     (blocks clause-for-clause synonym tweaks while preserving faithful equal-length structural rewrites)
   - NLI bidirectional entailment >= 0.45 (parity with release_deaigc.py) AND contradiction <= 0.18
   - 100% rigid token lock + deterministic fact guards + unseen-English guard + zero typography/comma-splice leak
   - Frozen OLD V5 Proxy weak filter: `p_ai_human <= 0.30` (fixed from inverted V6.1 condition),
     `p_ai_ai >= 0.45`, and `p_ai_ai - p_ai_human >= 0.25`. NEVER uses V6 Proxy for self-filtering.
4. `conservative`: Skeleton-preserving conservative rewrites with cumulative DeepSeek token ledger.
5. `dpo`: Assembles 480-560 unique high-contrast DPO triples with strict `(prompt, chosen, rejected)` dedup,
   `terms=terms` placeholder alignment, V6/V6.2 real failures split into `v6_high_ai_residual` & `v6_quality_defect`
   sub-buckets, ZERO weak low-AI false-negative pollution, metadata-preserving backfill, and full zero-leakage audit.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import importlib.util
import json
import random
import re
import statistics
import sys
import threading
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import (
    clean_cjk_punc_spacing,
    has_cjk_typography_leak,
    has_hallucinated_english_tokens,
    has_runon_comma_splice,
    has_spurious_cjk_punc_space,
    normalize_cjk_punctuation,
)
from src.deepseek_client import DeepSeekBudgetExceededError, DeepSeekClient
from src.fact_guard import run_deterministic_fact_guards
from src.local_llm_backend import LocalV5Generator, find_llama_server_binary
from src.metrics import (
    BgeSimilarityScorer,
    BidirectionalNliScorer,
    ProxyDetectorScorer,
    compute_burstiness,
    compute_copy_ratio,
)
from src.placeholder_guard import (
    align_placeholders_pair,
    check_rigid_tokens,
    protect_with_placeholders,
    restore_placeholders,
)
from src.prompts import PLACEHOLDER_SYSTEM_PROMPT, build_messages, format_dpo_prompt

V6_DIR = PROJECT_ROOT / "data" / "v6"
V61_DATA_DIR = PROJECT_ROOT / "data" / "v61"
V61_REP_DIR = PROJECT_ROOT / "reports" / "v61"
V62_DATA_DIR = PROJECT_ROOT / "data" / "v62"
V62_REP_DIR = PROJECT_ROOT / "reports" / "v62"
V5_PROXY_DIR = PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v5_clean" / "best"
V6_GGUF_PATH = PROJECT_ROOT / "checkpoints" / "gguf_v6" / "sinphony_qwen3_4b_v6_Q8_0.gguf"
TOKENIZER_DIR = PROJECT_ROOT / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora"

NON_CS_DISCIPLINES = {"data_mining", "finance_esg", "psychology", "mgmt_mkt_ecom"}
STYLE_ORDER = ("deep_classic_ai", "deep_punchy_ai", "deep_overpolished_ai")

# Hard gate constants (V6.2 audited production-parity thresholds)
MIN_CHUNK_CHARS = 140
MAX_CHUNK_CHARS = 360
FLAT_CV_MIN = 0.15
MIN_SENTENCES = 3
BGE_MIN = 0.85
BGE_MAX = 0.980
BIGRAM_JACCARD_MAX = 0.55
NLI_ENTAIL_MIN = 0.45
NLI_CONTRA_MAX = 0.18
SYNTH_LEN_RATIO_MIN = 0.85
SYNTH_LEN_RATIO_MAX = 1.18
COPY_13GRAM_MAX = 0.22
MAX_TRAIN_TOKENS = 664
HUMAN_P_AI_MAX = 0.30
AI_P_AI_MIN = 0.45
AI_P_MARGIN_MIN = 0.25

DPO_TARGET_TOTAL = 530
DPO_CONSERVATIVE_QUOTA = 210
DPO_V6_QUOTA = 160
DPO_RAW_QUOTA = 160
DPO_CONSERVATIVE_COPY_MIN = 0.45
DPO_CONSERVATIVE_P_MIN = 0.45
DPO_CONSERVATIVE_MARGIN_MIN = 0.30
DPO_V6_P_MIN = 0.45
DPO_V6_MARGIN_MIN = 0.25
DPO_RAW_P_MIN = 0.70
DPO_RAW_MARGIN_MIN = 0.50
DPO_V6_LEN_RATIO_MIN = 0.72
DPO_V6_LEN_RATIO_MAX = 1.32
DPO_V6_NLI_CONTRA_MAX = 0.25
DPO_V6_NLI_ENTAIL_MIN = 0.35
DPO_V6_EXT_P_MIN = 0.25
DPO_V6_EXT_MARGIN_MIN = 0.12
DPO_V6_LEN_DRIFT_P_MIN = 0.20
DPO_V6_LOWREWRITE_COPY_MIN = 0.30
DPO_PROMPT_MAX_TOKENS = 410
DPO_TOTAL_MAX_TOKENS = 664

_SENT_SPLIT_RE = re.compile(r"(?<=[。！？；!?])")

VARIANT_DIRECTIVES: dict[int, tuple[str, float, float]] = {
    0: ("", 0.88, 0.94),
    1: (
        "\n【变体第 1 版专属要求】必须采用与常规叙事完全不同的切入角度（例如从核心机制、结果现象或研究约束先行切入，倒置因果或总分顺序），"
        "大幅更换句首主语与谓语动词骨架，严禁复用原文首句结构。",
        0.94,
        0.95,
    ),
    2: (
        "\n【变体第 2 版专属要求】必须采用对比/问题导向的学术视角重构全段（先指明对象特征、限定边界或既有不足，再递进展开论点与数据），"
        "重新切分分句边界并转换主被动语态，确保与其余版本句式骨架和开头明显区分。",
        0.98,
        0.96,
    ),
    3: (
        "\n【变体第 3 版专属要求】必须采用由具体数据/过程回扣核心论断的学术组织方式重组全段，"
        "全面替换过渡词与修饰短语，并采用不同的长短句组合节奏。",
        0.92,
        0.93,
    ),
    4: (
        "\n【变体第 4 版专属要求】必须从研究成效或核心结论先行总起，再以“具体而言/在机制层面/与此同时”分层回溯过程、条件与数据依据，"
        "彻底打散原句首主语与分句顺序，严禁沿用原文首句结构或连续词组。",
        0.93,
        0.94,
    ),
    5: (
        "\n【变体第 5 版专属要求】必须先界定对象特征与制约前提，再通过“在此基础上/进一步地/由此”重排为 3~4 个结构对称的递进长句，"
        "大幅更换谓语动词短语与定语修饰位置，确保与原文及其他版本句式骨架显著不同。",
        0.95,
        0.95,
    ),
    6: (
        "\n【变体第 6 版专属要求】必须将全段论点重新归类为“作用机制—实证表现—边界条件”三个清晰层次依次展开，"
        "倒置原句因果/条件前后序，采用高密度书面抽象动词重构全段且严禁复用原文相邻分句顺序。",
        0.91,
        0.93,
    ),
    7: (
        "\n【变体第 7 版专属要求】必须采用“背景限定→双维并列展开→机制归因”的规整书面框架彻底重组全段，"
        "转换主被动语态并全面替换连接词与修饰构式，在严格等长与保真前提下实现深层句法重构。",
        0.96,
        0.95,
    ),
    8: (
        "\n【变体第 8 版专属要求】必须以“问题约束切入→关键路径阐释→量化结果印证”的学术推演顺序重排全段，"
        "彻底拆分并重组原长短句边界，更换全部常见过渡语与句首动词，严禁局部同义替换。",
        0.94,
        0.94,
    ),
}

_DEEP_RESTRUCTURE_RULES = (
    "【任务：等长结构重排型强 AI 反向合成，不是轻度润色，也不是扩写或缩写】\n"
    "先完整提炼原文全部事实、论证要点与数据，再打散原句序与表达方式，按指定 AI 学术风格重写：\n"
    "1. 必须重组句式骨架与语序（如调整分句顺序、主被动转换或总分重构），严禁逐句照搬原文句序；\n"
    "2. 严格等长保信息：输出字数必须控制在原文的 0.92~1.12 倍，完整覆盖原文每个论点与限定条件，严禁删减原文信息，也严禁凭空扩写大段无信息背景或空洞总结句；\n"
    "3. 除 ⟦...⟧ 占位符、专有名词与模型/方法缩写外，严禁连续复用原文 10 个汉字以上片段；\n"
    "4. 所有数字、年份、单位、对象配对、引文编号、否定与限定范围、因果方向必须与原文完全一致；不得增删、改写或遗漏任何 ⟦...⟧ 占位符，严禁凭空补充原文中未出现的英文全称或英文缩写；\n"
    "5. 重组为约 3~5 个结构工整、长度较均匀的书面长句，避免碎片口语化，也严禁把全段压成一逗到底的超长单句；\n"
    "6. 只使用规范中文全角标点（，。：；），句号后不要加多余空格，只输出纯正文段落，无解释或 Markdown。\n"
)

STYLE_PROMPTS: dict[str, str] = {
    "deep_classic_ai": (
        _DEEP_RESTRUCTURE_RULES
        + "【风格 deep_classic_ai：典型大模型规整学术生成体】按“总起概括→显性逻辑分述（首先/其次/此外/与此同时/具体而言/值得注意的是/从而/进而）→凝练收束”组织；"
        "在严格保持 0.92~1.12 倍等长前提下，高密度使用大模型典型书面抽象表达与 3~5 个显性逻辑连接词，排比工整、句长高度均匀（避免原人类短句起伏），不额外扩写空洞套话。"
    ),
    "deep_punchy_ai": (
        _DEEP_RESTRUCTURE_RULES
        + "【风格 deep_punchy_ai：真正零套话的现代强模型学术段落】严禁使用“首先、其次、此外、与此同时、综上所述、由此可见、总而言之、具有重要意义、值得注意的是”等传统过渡套话；"
        "改用干脆的主题断言句开篇，借助“一方面…另一方面…/不仅…而且…/既…又…”或紧凑平行句式与高密度抽象动词展开，保持 0.92~1.12 倍等长、句长整齐工整，杜绝口语化。"
    ),
    "deep_overpolished_ai": (
        _DEEP_RESTRUCTURE_RULES
        + "【风格 deep_overpolished_ai：通用大模型深度润色体】将原文重排为平滑工整的递进或总分结构，句间过渡高度流畅对称；"
        "在保持 0.92~1.12 倍等长前提下，自然融入 2~4 个典型大模型书面修饰语（如“旨在、依托、围绕、呈现出、显著提升、有效促进、进一步推动、发挥了关键作用、从而、进而”），避免堆砌冗余收尾句。"
    ),
}

CONSERVATIVE_SYSTEM_PROMPT = (
    "你是一名保守文本改写助手。请对给定的 AI 生成学术段落**只做同义词替换与极轻微的语序微调**：\n"
    "1. 严禁改变原有句式骨架、句长节奏、平行结构、段落组织顺序和显性逻辑过渡词，必须保留原本规整工整的 AI 书面行文风格；\n"
    "2. 严格保持字数接近原段落（0.94~1.06 倍），完整保留全部 ⟦...⟧ 占位符与核心事实，逐字逐个原样保留，不得增删或改写编号；\n"
    "3. 全程使用规范中文全角标点，只输出改写后的纯正文段落，不要任何解释或 Markdown。"
)


def _sha1_text(text: str) -> str:
    return hashlib.sha1(re.sub(r"[\s\u3000]+", "", text or "").strip().encode("utf-8")).hexdigest()


def _clean_cjk_spacing(text: str) -> str:
    """Remove spurious spaces immediately after/before CJK fullwidth punctuation without touching English citations."""
    return clean_cjk_punc_spacing(normalize_cjk_punctuation(text or ""))


def compute_bigram_jaccard(text_a: str, text_b: str) -> float:
    """Compute character 2-gram Jaccard overlap (whitespace-stripped) to catch shallow clause-for-clause tweaks."""
    a = re.sub(r"[\s\u3000]+", "", text_a or "")
    b = re.sub(r"[\s\u3000]+", "", text_b or "")
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sa = {a[i : i + 2] for i in range(len(a) - 1)}
    sb = {b[i : i + 2] for i in range(len(b) - 1)}
    return round(len(sa & sb) / max(len(sa | sb), 1), 4)


def build_synth_request_params(
    task: dict[str, Any],
    masked_h: str,
    attempt: int = 0,
) -> tuple[list[dict[str, str]], float, float]:
    """Build distinct DeepSeek messages + (temperature, top_p) for every (style, variant, attempt)."""
    variant = max(0, int(task.get("variant", 0) or 0))
    directive, base_temp, base_top_p = VARIANT_DIRECTIVES.get(
        variant,
        (
            f"\n【变体第 {variant} 版专属要求】请采用全新的学术论证切入顺序与句式骨架重构全段，严禁复用常见开头。",
            min(1.02, 0.90 + 0.02 * (variant % 5)),
            0.95,
        ),
    )
    sys_p = STYLE_PROMPTS[task["style"]] + directive
    user_tag = f"【原文（重构变体 #{variant}）】" if variant > 0 else "【原文】"
    temp = round(base_temp if attempt == 0 else max(0.68, base_temp - 0.14), 3)
    top_p = round(base_top_p if attempt == 0 else max(0.88, base_top_p - 0.04), 3)
    messages = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": f"{user_tag}\n{masked_h}"},
    ]
    return messages, temp, top_p


def _sanitize_arg_value(val: Any) -> Any:
    """Convert repo-internal paths to relative POSIX strings and redact external absolute host paths."""
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s:
        return s
    if "," in s and any(x in s for x in ("/", "\\")):
        return ",".join(str(_sanitize_arg_value(part)) for part in s.split(","))
    p = Path(s)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            return f"<external_path:{p.name}>"
    return s.replace("\\", "/")


def _record_run_manifest(
    rep_dir: Path,
    phase: str,
    args: argparse.Namespace,
    extra: dict[str, Any] | None = None,
) -> None:
    """Persist privacy-safe run provenance (git, argv, full sha256, effective phase pointer) under `rep_dir/run_manifest.json`."""
    import subprocess as _sp

    manifest_path = rep_dir / "run_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"runs": []}
    runs = list(existing.get("runs") or [])
    latest_by_phase = dict(existing.get("latest_effective_run_by_phase") or {})
    sanitized_args = {k: _sanitize_arg_value(v) for k, v in vars(args).items()}
    sanitized_argv = [_sanitize_arg_value(a) for a in sys.argv]
    git_head = "unknown"
    git_dirty: bool | None = None
    try:
        git_head = _sp.check_output(["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT), text=True, stderr=_sp.DEVNULL).strip()
        git_dirty = bool(
            _sp.check_output(["git", "status", "--porcelain"], cwd=str(PROJECT_ROOT), text=True, stderr=_sp.DEVNULL).strip()
        )
    except Exception:
        pass
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    prefix_tag = str(getattr(args, "prefix", "") or "v62").strip() or "v62"
    ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    entry: dict[str, Any] = {
        "timestamp_utc": ts,
        "pipeline_prefix": prefix_tag,
        "script_sha256": script_sha,
        "git_head": git_head,
        "git_dirty": git_dirty,
        "phase": phase,
        "argv": sanitized_argv,
        "args": sanitized_args,
    }
    if extra:
        entry["extra"] = extra
    runs.append(entry)
    latest_by_phase[phase] = {"timestamp_utc": ts, "pipeline_prefix": prefix_tag, "script_sha256": script_sha}
    _write_json(
        manifest_path,
        {
            "pipeline_prefix": prefix_tag,
            "latest_effective_run_by_phase": latest_by_phase,
            "runs": runs[-30:],
        },
    )


def _clean_out(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = re.sub(r"^(?:改写后[：:]|改写结果[：:]|输出[：:]|润色后[：:])\s*", "", s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return _clean_cjk_spacing(" ".join(lines))


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, str]:
    data_dir = Path(getattr(args, "data_dir", "") or str(V62_DATA_DIR))
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    rep_dir = Path(getattr(args, "rep_dir", "") or str(V62_REP_DIR))
    if not rep_dir.is_absolute():
        rep_dir = PROJECT_ROOT / rep_dir
    prefix = str(getattr(args, "prefix", "") or "v62").strip() or "v62"
    return data_dir, rep_dir, prefix


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _dedup_by(rows: list[dict[str, Any]], key: str = "task_id") -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        k = str(r.get(key, ""))
        if k:
            out[k] = r
    return list(out.values())


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _chat_template_token_count(tokenizer: Any, msgs: list[dict[str, str]]) -> int:
    out = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
    if hasattr(out, "keys") and "input_ids" in out:
        ids = out["input_ids"]
    elif isinstance(out, dict) and "input_ids" in out:
        ids = out["input_ids"]
    else:
        ids = out
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return len(ids)


def _load_manifest() -> dict[str, Any]:
    return json.loads((V6_DIR / "split_manifest.json").read_text(encoding="utf-8"))


def _load_prep27():
    spec = importlib.util.spec_from_file_location("prep27", str(PROJECT_ROOT / "scripts" / "27_prepare_v6_corpus.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sealed_hashes(manifest: dict[str, Any]) -> tuple[set[str], set[str]]:
    return set(manifest.get("sealed_blind_para_hashes") or []), set(manifest.get("sealed_val_para_hashes") or [])


def _check_no_leakage_texts(texts: list[str], manifest: dict[str, Any]) -> dict[str, Any]:
    blind, val = _sealed_hashes(manifest)
    blind_over = sum(1 for t in texts if _sha1_text(t) in blind)
    val_over = sum(1 for t in texts if _sha1_text(t) in val)
    assert blind_over == 0, f"CRITICAL LEAKAGE: {blind_over} texts overlap sealed blind set!"
    assert val_over == 0, f"CRITICAL LEAKAGE: {val_over} texts overlap sealed val set!"
    return {
        "checked_texts": len(texts),
        "sealed_blind_hashes": len(blind),
        "sealed_val_hashes": len(val),
        "blind_overlaps": 0,
        "val_overlaps": 0,
        "overlaps": 0,
    }


# ---------------------------------------------------------------------------
# Phase prepare: rebuild 33 train docs' full_body_paras from external corpus
# and re-chunk into natural 140-360 char blocks.
# ---------------------------------------------------------------------------
def _extract_train_docs_full_paras(corpus_root: Path, manifest: dict[str, Any], prep27: Any) -> dict[str, list[str]]:
    by_sig = {d["doc_sig"]: d for d in manifest["documents"] if d.get("split") == "train"}
    found: dict[str, list[str]] = {}

    def _register(source_tag: str, display_name: str, title: str, paras: list[str]) -> None:
        if len(paras) < 8:
            return
        sig = hashlib.sha1("".join(prep27._norm_key(p) for p in paras[:5]).encode("utf-8")).hexdigest()[:16]
        if sig in by_sig:
            d = by_sig[sig]
            disc = prep27.infer_discipline(source_tag, display_name)
            assert d["discipline"] == disc, f"Discipline mismatch for {d['doc_id']}: {d['discipline']} vs {disc}"
            found[sig] = paras

    ai_zh_dir = corpus_root / "2024年前中文AI论文汇总"
    if ai_zh_dir.is_dir():
        for fp in sorted(ai_zh_dir.glob("*.docx")):
            title, paras = prep27.extract_clean_paras_from_docx_bytes(fp.read_bytes())
            _register("ai_top_zh", fp.name, title, paras)

    cn_dir = corpus_root / "cn_papers"
    if cn_dir.is_dir():
        for fp in sorted(cn_dir.rglob("*.docx")):
            if "testmath" in fp.name.lower():
                continue
            title, paras = prep27.extract_clean_paras_from_docx_bytes(fp.read_bytes())
            _register("cn_papers_extra", fp.name, title, paras)
        gan_pdf = cn_dir / "pdf" / "cjc_gan.pdf"
        if gan_pdf.is_file():
            title, paras = prep27.extract_clean_paras_from_pdf(gan_pdf)
            _register("cn_papers_extra", gan_pdf.name, title, paras)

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
                    title, paras = prep27.extract_clean_paras_from_docx_bytes(zf.read(info))
                    _register("hans_oa_2023", Path(fn).name, title, paras)

    missing = [d["doc_id"] for d in by_sig.values() if d["doc_sig"] not in found]
    assert not missing, f"Failed to locate {len(missing)} train docs in corpus: {missing[:5]}"
    return found


def _chunk_long_paragraph(para: str, min_len: int = MIN_CHUNK_CHARS, max_len: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split >360-char paragraphs along >=3-sentence boundaries into untruncated 140-360 char chunks."""
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if s.strip()]
    out: list[str] = []
    i = 0
    n = len(sents)
    while i < n:
        if len(sents[i]) > max_len:
            i += 1
            continue
        best: tuple[str, int] | None = None
        for k in (3, 4, 5):
            if i + k <= n:
                cand = "".join(sents[i : i + k])
                if min_len <= len(cand) <= max_len:
                    best = (cand, k)
                    break
        if best is not None:
            out.append(best[0])
            i += best[1]
        else:
            i += 1
    return out


def run_prepare(args: argparse.Namespace) -> None:
    data_dir, rep_dir, prefix = _resolve_paths(args)
    data_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    prep27 = _load_prep27()
    manifest = _load_manifest()
    blind_h, val_h = _sealed_hashes(manifest)
    train_docs = [d for d in manifest["documents"] if d.get("split") == "train"]
    assert len(train_docs) == 33, f"Expected 33 sealed train docs, got {len(train_docs)}"

    rows: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    per_doc_counts: dict[str, int] = {}
    train_docs_found = 0

    from_chunks_arg = str(getattr(args, "from_chunks", "") or "").strip()
    from_chunks_sources: list[dict[str, Any]] = []
    raw_input_records_total = 0
    if from_chunks_arg:
        raw_chunks: list[dict[str, Any]] = []
        for part in [p.strip() for p in from_chunks_arg.split(",") if p.strip()]:
            src_path = Path(part)
            if not src_path.is_absolute():
                src_path = PROJECT_ROOT / src_path
            if not src_path.is_file():
                raise FileNotFoundError(f"Chunks file not found: {src_path}")
            part_rows = _read_jsonl(src_path)
            raw_chunks.extend(part_rows)
            from_chunks_sources.append(
                {
                    "source": _sanitize_arg_value(str(src_path)),
                    "sha256": hashlib.sha256(src_path.read_bytes()).hexdigest(),
                    "rows": len(part_rows),
                }
            )
        raw_input_records_total = len(raw_chunks)
        train_doc_by_id = {d["doc_id"]: d for d in train_docs}
        seen_docs: set[str] = set()
        seen_doc_ngrams: dict[str, set[str]] = {}
        for rc in raw_chunks:
            doc_id = str(rc.get("doc_id", ""))
            d = train_doc_by_id.get(doc_id)
            if d is None:
                drops["not_in_sealed_train"] += 1
                continue
            seen_docs.add(doc_id)
            piece = _clean_cjk_spacing(str(rc.get("text", "")))
            is_non_cs = d["discipline"] in NON_CS_DISCIPLINES
            eff_min_chars = int(getattr(args, "non_cs_min_chars", MIN_CHUNK_CHARS)) if is_non_cs else MIN_CHUNK_CHARS
            eff_min_sents = int(getattr(args, "non_cs_min_sentences", MIN_SENTENCES)) if is_non_cs else MIN_SENTENCES
            eff_cv_min = min(float(args.flat_cv_min), 0.10) if (is_non_cs and eff_min_sents < MIN_SENTENCES) else float(args.flat_cv_min)
            if not (eff_min_chars <= len(piece) <= MAX_CHUNK_CHARS):
                drops["length"] += 1
                continue
            bu = compute_burstiness(piece)
            sent_count = int(bu["sent_count"])
            if sent_count < eff_min_sents:
                drops["lt3_sentences"] += 1
                continue
            if float(bu["burstiness_cv"]) < eff_cv_min:
                drops["flat_low_cv"] += 1
                continue
            if not prep27._is_clean_academic_para(piece, min_chars=eff_min_chars):
                drops["unclean_academic"] += 1
                continue
            if has_cjk_typography_leak(piece):
                drops["typography_leak"] += 1
                continue
            if has_runon_comma_splice(piece):
                drops["runon_comma"] += 1
                continue
            h = _sha1_text(piece)
            if h in blind_h or h in val_h:
                drops["sealed_overlap"] += 1
                continue
            if h in seen_hashes:
                drops["duplicate"] += 1
                continue
            norm_p = re.sub(r"[\s\u3000]+", "", piece)
            ngs = {norm_p[i : i + 40] for i in range(0, max(len(norm_p) - 39, 0), 10)} if len(norm_p) >= 40 else set()
            doc_ng = seen_doc_ngrams.setdefault(doc_id, set())
            if ngs and (ngs & doc_ng):
                drops["near_duplicate_in_doc"] += 1
                continue
            seen_hashes.add(h)
            doc_ng |= ngs
            idx_in_doc = per_doc_counts.get(doc_id, 0)
            rows.append(
                {
                    "id": f"{doc_id}_{prefix}c{idx_in_doc:04d}",
                    "doc_id": doc_id,
                    "doc_sig": d["doc_sig"],
                    "discipline": d["discipline"],
                    "split": "train",
                    "text": piece,
                    "char_len": len(piece),
                    "sent_count": sent_count,
                    "burstiness_cv": round(float(bu["burstiness_cv"]), 4),
                    "source_para_index": int(rc.get("source_para_index", idx_in_doc)),
                }
            )
            per_doc_counts[doc_id] = idx_in_doc + 1
        train_docs_found = len(seen_docs)
    else:
        if not args.corpus_dir:
            raise ValueError("prepare 需要 --corpus-dir 指向外部 V6 原始语料目录，或使用 --from-chunks 复用既有训练集切块")
        corpus_root = Path(args.corpus_dir)
        if not corpus_root.is_dir():
            raise FileNotFoundError(f"Corpus directory not found: {corpus_root}")
        found = _extract_train_docs_full_paras(corpus_root, manifest, prep27)
        train_docs_found = len(found)

        for d in train_docs:
            paras = found[d["doc_sig"]]
            doc_chunk_idx = 0
            for p_idx, para in enumerate(paras):
                para_clean = _clean_cjk_spacing(para)
                if len(para_clean) < MIN_CHUNK_CHARS:
                    continue
                if len(para_clean) <= MAX_CHUNK_CHARS:
                    pieces = [para_clean]
                else:
                    pieces = _chunk_long_paragraph(para_clean)
                for piece in pieces:
                    raw_input_records_total += 1
                    piece = _clean_cjk_spacing(piece)
                    if not (MIN_CHUNK_CHARS <= len(piece) <= MAX_CHUNK_CHARS):
                        drops["length"] += 1
                        continue
                    bu = compute_burstiness(piece)
                    sent_count = int(bu["sent_count"])
                    if sent_count < MIN_SENTENCES:
                        drops["lt3_sentences"] += 1
                        continue
                    if float(bu["burstiness_cv"]) < float(args.flat_cv_min):
                        drops["flat_low_cv"] += 1
                        continue
                    if not prep27._is_clean_academic_para(piece, min_chars=MIN_CHUNK_CHARS):
                        drops["unclean_academic"] += 1
                        continue
                    if has_cjk_typography_leak(piece):
                        drops["typography_leak"] += 1
                        continue
                    if has_runon_comma_splice(piece):
                        drops["runon_comma"] += 1
                        continue
                    h = _sha1_text(piece)
                    if h in blind_h or h in val_h:
                        drops["sealed_overlap"] += 1
                        continue
                    if h in seen_hashes:
                        drops["duplicate"] += 1
                        continue
                    seen_hashes.add(h)
                    rows.append(
                        {
                            "id": f"{d['doc_id']}_{prefix}c{doc_chunk_idx:04d}",
                            "doc_id": d["doc_id"],
                            "doc_sig": d["doc_sig"],
                            "discipline": d["discipline"],
                            "split": "train",
                            "text": piece,
                            "char_len": len(piece),
                            "sent_count": sent_count,
                            "burstiness_cv": round(float(bu["burstiness_cv"]), 4),
                            "source_para_index": p_idx,
                        }
                    )
                    doc_chunk_idx += 1
            per_doc_counts[d["doc_id"]] = doc_chunk_idx

    audit = _check_no_leakage_texts([r["text"] for r in rows], manifest)
    cvs = [r["burstiness_cv"] for r in rows]
    cv_mean = round(statistics.mean(cvs), 4) if cvs else 0.0
    summary = {
        "pipeline_prefix": prefix,
        "phase": "prepare",
        "split_manifest_version": manifest.get("version"),
        "from_chunks_sources": from_chunks_sources,
        "train_docs_found": train_docs_found,
        "split_counts": manifest.get("split_counts"),
        "raw_input_records_total": raw_input_records_total,
        "train_chunks_total": len(rows),
        "train_chunks_after_dedup_before_quality_filters": len(rows)
        + sum(v for k, v in drops.items() if k not in ("sealed_overlap", "duplicate")),
        "train_chunks_before_filters": raw_input_records_total,
        "drop_reasons": dict(drops),
        "char_len": {
            "min": min((r["char_len"] for r in rows), default=0),
            "max": max((r["char_len"] for r in rows), default=0),
            "mean": round(statistics.mean(r["char_len"] for r in rows), 2) if rows else 0.0,
            "median": statistics.median(r["char_len"] for r in rows) if rows else 0,
        },
        "burstiness_cv": {
            "mean": cv_mean,
            "median": round(statistics.median(cvs), 4) if cvs else 0.0,
            "min": min(cvs, default=0.0),
            "max": max(cvs, default=0.0),
            "target_min_mean": 0.38,
            "meets_target": cv_mean >= 0.38,
        },
        "flat_cv_min_filter": float(args.flat_cv_min),
        "length_sentence_thresholds": {
            "cs_min_chars": MIN_CHUNK_CHARS,
            "non_cs_min_chars": int(getattr(args, "non_cs_min_chars", MIN_CHUNK_CHARS)),
            "cs_min_sentences": MIN_SENTENCES,
            "non_cs_min_sentences": int(getattr(args, "non_cs_min_sentences", MIN_SENTENCES)),
            "chunks_lt_140_chars": sum(1 for r in rows if int(r.get("char_len", 0)) < MIN_CHUNK_CHARS),
            "chunks_lt_3_sentences": sum(1 for r in rows if int(r.get("sent_count", 0)) < MIN_SENTENCES),
        },
        "discipline_breakdown": dict(Counter(r["discipline"] for r in rows)),
        "docs_with_chunks": sum(1 for v in per_doc_counts.values() if v > 0),
        "zero_leakage_audit": audit,
        "non_cs_chunks": sum(1 for r in rows if r["discipline"] in NON_CS_DISCIPLINES),
        "spurious_cjk_space_count": sum(1 for r in rows if has_spurious_cjk_punc_space(r["text"])),
    }
    _write_jsonl(data_dir / f"{prefix}_train_chunks.jsonl", rows)
    _write_json(rep_dir / "stage1_corpus_summary.json", summary)
    _record_run_manifest(rep_dir, "prepare", args, extra={"from_chunks_sources": from_chunks_sources, "chunks": len(rows)})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


# ---------------------------------------------------------------------------
# Phase synthesize: Deep-Structure multi-style reverse-AI synthesis
# ---------------------------------------------------------------------------
def build_synthesis_schedule(
    chunks: list[dict[str, Any]],
    seed: int,
    topup_tasks: int = 0,
    non_cs_styles: int = 3,
    non_cs_extra_variants: int = 0,
    cs_extra_variants: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    style_cycle = (
        ["deep_classic_ai"] * 35 + ["deep_punchy_ai"] * 35 + ["deep_overpolished_ai"] * 30
    )
    rng.shuffle(style_cycle)
    ordered = list(chunks)
    rng.shuffle(ordered)

    tasks: dict[str, dict[str, Any]] = {}
    style_counts: Counter[str] = Counter()
    chunk_task_counts: Counter[str] = Counter()

    def _add(chunk: dict[str, Any], style: str, variant: int = 0) -> None:
        tid = f"{chunk['id']}__{style}" if variant == 0 else f"{chunk['id']}__{style}__v{variant}"
        if tid in tasks:
            return
        tasks[tid] = {
            "task_id": tid,
            "chunk_id": chunk["id"],
            "doc_id": chunk["doc_id"],
            "discipline": chunk["discipline"],
            "split": "train",
            "style": style,
            "variant": variant,
            "human_text": chunk["text"],
        }
        style_counts[style] += 1
        chunk_task_counts[chunk["id"]] += 1

    # 1) Primary balanced style for every chunk (35/35/30)
    for i, chunk in enumerate(ordered):
        _add(chunk, style_cycle[i % len(style_cycle)])

    # 2) Non-CS disciplines receive expanded multi-style coverage (default: all 3 styles) to prevent non-CS collapse.
    style_target = {"deep_classic_ai": 0.35, "deep_punchy_ai": 0.35, "deep_overpolished_ai": 0.30}
    non_cs = [c for c in ordered if c["discipline"] in NON_CS_DISCIPLINES]
    extra_style_passes = max(0, min(len(STYLE_ORDER) - 1, int(non_cs_styles) - 1))
    for _ in range(extra_style_passes):
        for chunk in non_cs:
            alternatives = [s for s in STYLE_ORDER if f"{chunk['id']}__{s}" not in tasks]
            if not alternatives:
                continue
            st = min(
                alternatives,
                key=lambda s: (style_counts[s] / style_target[s], STYLE_ORDER.index(s)),
            )
            _add(chunk, st)

    # 2b) Optional extra synthesis variants for ultra-scarce non-CS disciplines (e.g., mgmt_mkt_ecom, psychology)
    for v_idx in range(1, max(0, int(non_cs_extra_variants)) + 1):
        for chunk in non_cs:
            st = min(
                STYLE_ORDER,
                key=lambda s: (style_counts[s] / style_target[s], STYLE_ORDER.index(s)),
            )
            _add(chunk, st, variant=v_idx)

    # 3) Optional deterministic top-up to compensate strict-gate rejection or rebalance styles
    if topup_tasks > 0:
        candidates: list[tuple[dict[str, Any], str]] = []
        for chunk in ordered:
            for st in STYLE_ORDER:
                if f"{chunk['id']}__{st}" not in tasks:
                    candidates.append((chunk, st))
        rng.shuffle(candidates)
        for _ in range(int(topup_tasks)):
            if not candidates:
                break
            # pick style with largest deficit ratio first, then chunk with fewest existing tasks
            candidates.sort(
                key=lambda cs: (
                    style_counts[cs[1]] / style_target[cs[1]],
                    chunk_task_counts[cs[0]["id"]],
                    0 if cs[0]["discipline"] in NON_CS_DISCIPLINES else 1,
                )
            )
            chunk, st = candidates.pop(0)
            _add(chunk, st)

    # 3b) Optional deep-restructure extra variants for CS chunks (adds distinct v=1..k structural-inversion passes)
    cs_chunks = [c for c in ordered if c["discipline"] not in NON_CS_DISCIPLINES]
    for v_idx in range(1, max(0, int(cs_extra_variants)) + 1):
        for chunk in cs_chunks:
            st = min(
                STYLE_ORDER,
                key=lambda s: (style_counts[s] / style_target[s], STYLE_ORDER.index(s)),
            )
            _add(chunk, st, variant=v_idx)

    return list(tasks.values())


def run_synthesize(args: argparse.Namespace) -> None:
    data_dir, rep_dir, prefix = _resolve_paths(args)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    chunks = _read_jsonl(data_dir / f"{prefix}_train_chunks.jsonl")
    if not chunks:
        raise RuntimeError(f"未找到 {data_dir / f'{prefix}_train_chunks.jsonl'}，请先运行 --phase prepare")

    schedule = build_synthesis_schedule(
        chunks,
        seed=args.seed,
        topup_tasks=args.topup_tasks,
        non_cs_styles=int(getattr(args, "non_cs_styles", 3)),
        non_cs_extra_variants=int(getattr(args, "non_cs_extra_variants", 0)),
        cs_extra_variants=int(getattr(args, "cs_extra_variants", 0)),
    )
    raw_path = data_dir / f"{prefix}_synth_raw.jsonl"
    done_ids = {str(r.get("task_id")) for r in _dedup_by(_read_jsonl(raw_path))}
    pending = [t for t in schedule if t["task_id"] not in done_ids]
    total_pending = len(pending)
    if args.synth_limit and args.synth_limit > 0:
        pending = pending[: int(args.synth_limit)]
    print(
        f"[{prefix.upper()} Synth] schedule_tasks={len(schedule)} cached={len(done_ids)} pending={total_pending} "
        f"run_now={len(pending)} styles={dict(Counter(t['style'] for t in schedule))} "
        f"non_cs_tasks={sum(1 for t in schedule if t['discipline'] in NON_CS_DISCIPLINES)} "
        f"disciplines={dict(Counter(t['discipline'] for t in schedule))}",
        flush=True,
    )
    if not pending:
        print(f"[{prefix.upper()} Synth] All scheduled synthesis tasks already cached.", flush=True)
        return

    ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=int(args.budget_tokens))
    write_lock = threading.Lock()
    stats: Counter[str] = Counter()
    t0 = time.perf_counter()

    def _process_one(task: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        human = _clean_cjk_spacing(task["human_text"])
        masked_h, mp = protect_with_placeholders(human, terms=terms)
        max_tok = min(850, max(280, int(len(masked_h) * 1.9)))
        last_reason = "api_error"
        for attempt in range(2):
            try:
                req_msgs, req_temp, req_top_p = build_synth_request_params(task, masked_h, attempt=attempt)
                raw = ds.chat(
                    messages=req_msgs,
                    temperature=req_temp,
                    top_p=req_top_p,
                    max_tokens=max_tok,
                )
                ai_clean_masked = _clean_out(raw)
                ai_text, intact = restore_placeholders(ai_clean_masked, mp)
                ai_text = _clean_cjk_spacing(ai_text)
                if not intact or len(ai_text) < 60:
                    last_reason = "restore_or_len"
                    continue
                lr = len(ai_text) / max(len(human), 1)
                if lr < SYNTH_LEN_RATIO_MIN or lr > SYNTH_LEN_RATIO_MAX:
                    last_reason = "len_ratio_out_of_range"
                    continue
                if has_cjk_typography_leak(ai_text, source=human):
                    last_reason = "typography_leak"
                    continue
                if has_hallucinated_english_tokens(ai_text, source=human):
                    last_reason = "hallucinated_english_token"
                    continue
                if has_runon_comma_splice(ai_text, source=human):
                    last_reason = "runon_comma"
                    continue
                if not check_rigid_tokens(human, ai_text, terms=terms).passed:
                    last_reason = "rigid_fail"
                    continue
                det_ok, _, _, _ = run_deterministic_fact_guards(human, ai_text)
                if not det_ok:
                    last_reason = "det_fact_guard_fail"
                    continue
                return (
                    {
                        "task_id": task["task_id"],
                        "chunk_id": task["chunk_id"],
                        "doc_id": task["doc_id"],
                        "discipline": task["discipline"],
                        "split": "train",
                        "style": task["style"],
                        "variant": int(task.get("variant", 0) or 0),
                        "human_text": human,
                        "ai_text": ai_text,
                        "char_len_human": len(human),
                        "char_len_ai": len(ai_text),
                    },
                    "ok",
                )
            except DeepSeekBudgetExceededError:
                raise
            except Exception as exc:  # noqa: BLE001
                print(f"  [{prefix.upper()} Synth warn] {task['task_id']} attempt={attempt} failed: {type(exc).__name__}: {exc}", flush=True)
                last_reason = "api_error"
        return None, last_reason

    budget_hit = False
    with raw_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futs = {pool.submit(_process_one, t): t for t in pending}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                try:
                    rec, reason = fut.result()
                except DeepSeekBudgetExceededError as be:
                    if not budget_hit:
                        print(f"[{prefix.upper()} Synth] DeepSeek budget ceiling reached cleanly: {be}", flush=True)
                    budget_hit = True
                    continue
                except Exception as exc:  # noqa: BLE001
                    stats["api_error"] += 1
                    print(f"  [{prefix.upper()} Synth warn] worker exception: {exc}", flush=True)
                    continue
                stats[reason] += 1
                if rec is not None:
                    with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                if i % 50 == 0 or i == len(pending):
                    u = ds.usage_summary()
                    print(
                        f"  [{prefix.upper()} Synth] {i}/{len(pending)} done | ok={stats['ok']} reason={dict(stats)} "
                        f"| ds_tokens={u['session_total_tokens']:,} elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    usage = ds.usage_summary()
    usage_path = rep_dir / "stage1_synth_usage.json"
    prev = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.exists() else {}
    total_tok = int(prev.get("cumulative_session_total_tokens", 0)) + int(usage.get("session_total_tokens", 0))
    total_calls = int(prev.get("cumulative_api_calls", 0)) + int(usage.get("session_api_calls", 0))
    _write_json(
        usage_path,
        {
            "pipeline_prefix": prefix,
            "last_run_usage": usage,
            "last_run_stats": dict(stats),
            "last_run_budget_hit": budget_hit,
            "cumulative_session_total_tokens": total_tok,
            "cumulative_api_calls": total_calls,
            "cached_raw_records": len(_dedup_by(_read_jsonl(raw_path))),
        },
    )
    _record_run_manifest(rep_dir, "synthesize", args, extra={"schedule_tasks": len(schedule), "ok": stats["ok"]})
    print(f"[{prefix.upper()} Synth DONE] usage={usage} stats={dict(stats)} budget_hit={budget_hit}", flush=True)


# ---------------------------------------------------------------------------
# Phase filter: objective GPU gates + frozen old V5 proxy weak filter -> SFT
# ---------------------------------------------------------------------------
def evaluate_sft_pair_gates(
    *,
    hu: str,
    ai: str,
    bge_sim: float,
    nli_entail: float,
    nli_contra: float,
    p_h_ai: float,
    p_a_ai: float,
    terms: list[str],
    sealed_hashes: set[str],
) -> tuple[bool, str | None, dict[str, float]]:
    """Production-parity hard gates for V6.2/V6.3 SFT training pairs (zero proxy self-filtering)."""
    if _sha1_text(hu) in sealed_hashes or _sha1_text(ai) in sealed_hashes:
        return False, "leakage_blocked", {}
    if has_cjk_typography_leak(hu) or has_cjk_typography_leak(ai, source=hu):
        return False, "typo_leak", {}
    if has_hallucinated_english_tokens(ai, source=hu):
        return False, "hallucinated_english_token", {}
    if has_hallucinated_english_tokens(hu, source=ai):
        return False, "target_hallucinated_english_token", {}
    if has_runon_comma_splice(hu) or has_runon_comma_splice(ai, source=hu):
        return False, "runon_comma", {}
    len_ratio = round(len(ai) / max(len(hu), 1), 4)
    if len_ratio < SYNTH_LEN_RATIO_MIN or len_ratio > SYNTH_LEN_RATIO_MAX:
        return False, "len_ratio_out_of_range", {"len_ratio_ai_to_human": len_ratio}
    if bge_sim < BGE_MIN:
        return False, "bge_low", {"len_ratio_ai_to_human": len_ratio}
    if bge_sim > BGE_MAX:
        return False, "bge_too_high", {"len_ratio_ai_to_human": len_ratio}
    if nli_entail < NLI_ENTAIL_MIN:
        return False, "nli_entail_low", {"len_ratio_ai_to_human": len_ratio}
    if nli_contra > NLI_CONTRA_MAX:
        return False, "nli_contra_high", {"len_ratio_ai_to_human": len_ratio}
    if not check_rigid_tokens(hu, ai, terms=terms).passed:
        return False, "rigid_fail", {"len_ratio_ai_to_human": len_ratio}
    det_ok, _, _, _ = run_deterministic_fact_guards(hu, ai)
    if not det_ok:
        return False, "det_fact_guard_fail", {"len_ratio_ai_to_human": len_ratio}
    copy_ai_to_hu = round(float(compute_copy_ratio(ai, [hu], n=13)), 4)
    copy_hu_to_ai = round(float(compute_copy_ratio(hu, [ai], n=13)), 4)
    if max(copy_ai_to_hu, copy_hu_to_ai) > COPY_13GRAM_MAX:
        return False, "copy_high", {"len_ratio_ai_to_human": len_ratio}
    bigram_jacc = compute_bigram_jaccard(ai, hu)
    if bigram_jacc > BIGRAM_JACCARD_MAX:
        return False, "bigram_jaccard_high", {"len_ratio_ai_to_human": len_ratio, "bigram_jaccard": bigram_jacc}
    # Fixed frozen OLD V5 Proxy weak filter: human must NOT be AI-like (`p_ai_human <= 0.30`).
    if p_h_ai > HUMAN_P_AI_MAX:
        return False, "human_too_ai_like", {"len_ratio_ai_to_human": len_ratio}
    if p_a_ai < AI_P_AI_MIN:
        return False, "ai_proxy_low", {"len_ratio_ai_to_human": len_ratio}
    if round(p_a_ai - p_h_ai, 4) < AI_P_MARGIN_MIN:
        return False, "proxy_margin_low", {"len_ratio_ai_to_human": len_ratio}
    return True, None, {
        "len_ratio_ai_to_human": len_ratio,
        "copy_ai_to_human": copy_ai_to_hu,
        "copy_human_to_ai": copy_hu_to_ai,
        "bigram_jaccard": bigram_jacc,
    }


def _select_sft_balanced(
    accepted: list[dict[str, Any]],
    target_max: int,
    seed: int,
    min_non_cs_per_disc: int = 60,
) -> list[dict[str, Any]]:
    """Select final SFT rows protecting scarce non-CS disciplines & preferring unique chunks first."""
    rng = random.Random(seed)
    items = list(accepted)
    if not items:
        return []
    n_target = min(len(items), int(target_max))
    style_weights = {"deep_classic_ai": 0.35, "deep_punchy_ai": 0.35, "deep_overpolished_ai": 0.30}
    quotas: dict[str, int] = {s: int(round(n_target * w)) for s, w in style_weights.items()}
    # Fix rounding drift so quotas sum exactly to n_target
    drift = n_target - sum(quotas.values())
    if drift != 0:
        quotas["deep_overpolished_ai"] += drift

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    style_used: Counter[str] = Counter()
    chunk_used: Counter[str] = Counter()

    def _pick(row: dict[str, Any]) -> None:
        selected.append(row)
        selected_ids.add(row["task_id"])
        style_used[row["style"]] += 1
        chunk_used[row["chunk_id"]] += 1

    # 1) Protect scarce non-CS disciplines up to min_non_cs_per_disc each (unique chunks first)
    for disc in sorted(NON_CS_DISCIPLINES):
        disc_pool = [r for r in items if r["discipline"] == disc]
        rng.shuffle(disc_pool)
        picked_disc = 0
        while picked_disc < min_non_cs_per_disc and len(selected) < n_target:
            cands = [r for r in disc_pool if r["task_id"] not in selected_ids]
            if not cands:
                break
            cands.sort(key=lambda r: (chunk_used[r["chunk_id"]], style_used[r["style"]] / style_weights[r["style"]]))
            _pick(cands[0])
            picked_disc += 1

    # 2) Fill remaining per-style quotas prioritizing non-CS & uncovered chunks first
    for st in STYLE_ORDER:
        need = max(0, quotas[st] - style_used[st])
        for _ in range(need):
            if len(selected) >= n_target:
                break
            pool = [r for r in items if r["style"] == st and r["task_id"] not in selected_ids]
            if not pool:
                break
            rng.shuffle(pool)
            pool.sort(key=lambda r: (0 if r["discipline"] in NON_CS_DISCIPLINES else 1, chunk_used[r["chunk_id"]]))
            _pick(pool[0])

    # 3) Backfill any residual budget (unique chunks & non-CS first)
    while len(selected) < n_target:
        leftover = [r for r in items if r["task_id"] not in selected_ids]
        if not leftover:
            break
        rng.shuffle(leftover)
        leftover.sort(key=lambda r: (0 if r["discipline"] in NON_CS_DISCIPLINES else 1, chunk_used[r["chunk_id"]]))
        _pick(leftover[0])

    rng.shuffle(selected)
    return selected


def run_filter(args: argparse.Namespace) -> None:
    data_dir, rep_dir, prefix = _resolve_paths(args)
    data_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    manifest = _load_manifest()
    blind_h, val_h = _sealed_hashes(manifest)
    sealed_h = blind_h | val_h

    raw_rows = _dedup_by(_read_jsonl(data_dir / f"{prefix}_synth_raw.jsonl"))
    if not raw_rows:
        raise RuntimeError(f"未找到 {data_dir / f'{prefix}_synth_raw.jsonl'}，请先运行 --phase synthesize")
    print(f"[{prefix.upper()} Filter] loaded {len(raw_rows)} synthesized pairs", flush=True)

    humans = [_clean_cjk_spacing(r["human_text"]) for r in raw_rows]
    ais = [_clean_cjk_spacing(r["ai_text"]) for r in raw_rows]

    print(f"[{prefix.upper()} Filter] Scoring BGE semantic similarity...", flush=True)
    bge = BgeSimilarityScorer(cfg["models"]["embedding_model"])
    bge_scores = bge.similarity_batch(humans, ais, batch_size=16)
    del bge
    free_gpu_memory()

    print(f"[{prefix.upper()} Filter] Scoring bidirectional NLI entailment/contradiction...", flush=True)
    nli = BidirectionalNliScorer(cfg["models"]["nli_model"])
    nli_scores = nli.score_batch(humans, ais)
    del nli
    free_gpu_memory()

    print(f"[{prefix.upper()} Filter] Scoring frozen OLD V5 Proxy on human sources & AI drafts...", flush=True)
    proxy = ProxyDetectorScorer(str(V5_PROXY_DIR))
    p_human_ai = proxy.predict_ai_probs(humans)
    p_ai_ai = proxy.predict_ai_probs(ais)
    del proxy
    free_gpu_memory()

    from transformers import AutoTokenizer

    tok_dir = TOKENIZER_DIR if TOKENIZER_DIR.exists() else None
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir else cfg["models"]["base_model"])

    accepted: list[dict[str, Any]] = []
    drops: Counter[str] = Counter()
    seen_msg_keys: set[str] = set()
    seen_pair_keys: set[tuple[str, str]] = set()
    for r, b_sim, n_sc, p_h_ai, p_a_ai in zip(raw_rows, bge_scores, nli_scores, p_human_ai, p_ai_ai):
        hu = _clean_cjk_spacing(r["human_text"])
        ai = _clean_cjk_spacing(r["ai_text"])
        b_sim = round(float(b_sim), 4)
        nli_contra = round(float(n_sc.max_contradiction), 4)
        nli_entail = round(float(n_sc.bidirectional_entail), 4)
        p_h_ai = round(float(p_h_ai), 4)
        p_a_ai = round(float(p_a_ai), 4)
        p_human_prob = round(1.0 - p_h_ai, 4)

        ok_gate, drop_reason, gate_extra = evaluate_sft_pair_gates(
            hu=hu,
            ai=ai,
            bge_sim=b_sim,
            nli_entail=nli_entail,
            nli_contra=nli_contra,
            p_h_ai=p_h_ai,
            p_a_ai=p_a_ai,
            terms=terms,
            sealed_hashes=sealed_h,
        )
        if not ok_gate:
            drops[str(drop_reason or "unknown")] += 1
            continue
        copy_ai_to_hu = gate_extra["copy_ai_to_human"]
        copy_hu_to_ai = gate_extra["copy_human_to_ai"]
        len_ratio_ai_to_hu = gate_extra["len_ratio_ai_to_human"]
        bigram_jacc = gate_extra["bigram_jaccard"]

        m_ai, m_hu, ph_map, aligned_ok = align_placeholders_pair(ai, hu, terms=terms)
        if not aligned_ok:
            drops["placeholder_align_fail"] += 1
            continue
        pair_key = (_sha1_text(m_ai), _sha1_text(m_hu))
        if pair_key in seen_pair_keys:
            drops["exact_duplicate_pair"] += 1
            continue
        msgs = build_messages(
            source_para=m_ai,
            target_para=m_hu,
            system_prompt=PLACEHOLDER_SYSTEM_PROMPT,
        )
        msg_sig = hashlib.sha1(json.dumps(msgs, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if msg_sig in seen_msg_keys:
            drops["exact_duplicate_messages"] += 1
            continue
        n_tokens = _chat_template_token_count(tokenizer, msgs)
        if n_tokens > MAX_TRAIN_TOKENS:
            drops["over_max_seq_len"] += 1
            continue
        seen_pair_keys.add(pair_key)
        seen_msg_keys.add(msg_sig)

        accepted.append(
            {
                "task_id": r["task_id"],
                "chunk_id": r["chunk_id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r["style"],
                "variant": int(r.get("variant", 0) or 0),
                "human_text": hu,
                "ai_text": ai,
                "masked_ai": m_ai,
                "masked_human": m_hu,
                "ph_map": ph_map,
                "bge_sim": b_sim,
                "nli_contra": nli_contra,
                "nli_entail": nli_entail,
                "copy_ai_to_human": copy_ai_to_hu,
                "copy_human_to_ai": copy_hu_to_ai,
                "bigram_jaccard": bigram_jacc,
                "len_ratio_ai_to_human": len_ratio_ai_to_hu,
                "len_ratio_human_to_ai": round(len(hu) / max(len(ai), 1), 4),
                "p_ai_human": p_h_ai,
                "p_human_human": p_human_prob,
                "p_ai_ai": p_a_ai,
                "p_margin_ai_minus_human": round(p_a_ai - p_h_ai, 4),
                "n_tokens": int(n_tokens),
                "messages": msgs,
            }
        )

    # Zero-leakage hard assertion on raw human + synthetic texts
    raw_audit = _check_no_leakage_texts(
        [r["human_text"] for r in accepted] + [r["ai_text"] for r in accepted],
        manifest,
    )

    selected = _select_sft_balanced(
        accepted,
        target_max=int(args.target_sft_max),
        seed=args.seed,
        min_non_cs_per_disc=int(getattr(args, "min_discipline_quota", 60)),
    )
    sft_rows = [
        {
            "task_id": r["task_id"],
            "doc_id": r["doc_id"],
            "discipline": r["discipline"],
            "style": r["style"],
            "bge_sim": r["bge_sim"],
            "nli_entail": r["nli_entail"],
            "nli_contra": r["nli_contra"],
            "messages": r["messages"],
        }
        for r in selected
    ]
    if len(accepted) != len(selected):
        _write_jsonl(data_dir / f"{prefix}_sft_accepted_pool.jsonl", accepted)
    _write_jsonl(data_dir / f"{prefix}_selected_pairs.jsonl", selected)
    _write_jsonl(data_dir / f"{prefix}_sft_train.jsonl", sft_rows)

    unique_msg_count = len({json.dumps(r["messages"], ensure_ascii=False, sort_keys=True) for r in selected})
    unique_by_disc = {
        disc: len({json.dumps(r["messages"], ensure_ascii=False, sort_keys=True) for r in selected if r["discipline"] == disc})
        for disc in sorted({r["discipline"] for r in selected})
    }
    bge_dist = {
        "le_0958": sum(1 for r in selected if r["bge_sim"] <= 0.958),
        "0958_to_0965": sum(1 for r in selected if 0.958 < r["bge_sim"] <= 0.965),
        "0965_to_0980": sum(1 for r in selected if 0.965 < r["bge_sim"] <= 0.980),
        "gt_0980": sum(1 for r in selected if r["bge_sim"] > 0.980),
        "max": max((r["bge_sim"] for r in selected), default=0.0),
    }
    min_sft_unique = int(getattr(args, "min_sft_unique", 750) or 750)
    min_non_cs_unique = int(getattr(args, "min_non_cs_unique", 0) or 0)
    non_cs_shortfalls = {
        d: unique_by_disc.get(d, 0) for d in sorted(NON_CS_DISCIPLINES) if unique_by_disc.get(d, 0) < min_non_cs_unique
    }
    summary = {
        "pipeline_prefix": prefix,
        "phase": "filter",
        "synth_pairs_total": len(raw_rows),
        "accepted_before_selection": len(accepted),
        "sft_selected_total": len(selected),
        "sft_unique_messages": unique_msg_count,
        "sft_duplicate_messages_in_output": len(selected) - unique_msg_count,
        "sft_unique_chunks": len({r["chunk_id"] for r in selected}),
        "sft_unique_assistant_targets": len({_sha1_text(r["masked_human"]) for r in selected}),
        "sft_unique_docs": len({r["doc_id"] for r in selected}),
        "sft_unique_chunks_by_discipline": {
            disc: len({r["chunk_id"] for r in selected if r["discipline"] == disc})
            for disc in sorted({r["discipline"] for r in selected})
        },
        "sft_human_lt_140_rows": sum(1 for r in selected if len(r.get("human_text", "")) < MIN_CHUNK_CHARS),
        "target_range": [min_sft_unique, int(args.target_sft_max)],
        "meets_target_range": (
            min_sft_unique <= unique_msg_count <= int(args.target_sft_max)
            and (len(selected) - unique_msg_count) == 0
            and not non_cs_shortfalls
        ),
        "drop_reasons": dict(drops),
        "sft_discipline_breakdown": dict(Counter(r["discipline"] for r in selected)),
        "sft_unique_by_discipline": unique_by_disc,
        "sft_non_cs_shortfalls": non_cs_shortfalls,
        "sft_style_breakdown": dict(Counter(r["style"] for r in selected)),
        "accepted_discipline_breakdown": dict(Counter(r["discipline"] for r in accepted)),
        "accepted_style_breakdown": dict(Counter(r["style"] for r in accepted)),
        "sft_mean_bge": round(statistics.mean(r["bge_sim"] for r in selected), 4) if selected else 0.0,
        "bge_distribution": bge_dist,
        "sft_mean_bigram_jaccard": round(statistics.mean(r["bigram_jaccard"] for r in selected), 4) if selected else 0.0,
        "sft_mean_nli_entail": round(statistics.mean(r["nli_entail"] for r in selected), 4) if selected else 0.0,
        "sft_mean_nli_contra": round(statistics.mean(r["nli_contra"] for r in selected), 4) if selected else 0.0,
        "sft_mean_len_ratio_ai_to_human": round(statistics.mean(r["len_ratio_ai_to_human"] for r in selected), 4) if selected else 0.0,
        "sft_mean_len_ratio_human_to_ai": round(statistics.mean(r["len_ratio_human_to_ai"] for r in selected), 4) if selected else 0.0,
        "sft_mean_copy_ai_to_human": round(statistics.mean(r["copy_ai_to_human"] for r in selected), 4) if selected else 0.0,
        "sft_mean_copy_human_to_ai": round(statistics.mean(r["copy_human_to_ai"] for r in selected), 4) if selected else 0.0,
        "sft_mean_p_ai_ai": round(statistics.mean(r["p_ai_ai"] for r in selected), 4) if selected else 0.0,
        "sft_mean_p_ai_human": round(statistics.mean(r["p_ai_human"] for r in selected), 4) if selected else 0.0,
        "sft_max_p_ai_human": max((r["p_ai_human"] for r in selected), default=0.0),
        "sft_max_tokens": max((r["n_tokens"] for r in selected), default=0),
        "sft_spurious_cjk_space_count": sum(
            1
            for r in selected
            if has_spurious_cjk_punc_space(r["human_text"]) or has_spurious_cjk_punc_space(r["ai_text"])
        ),
        "gate_constants": {
            "bge_window": [BGE_MIN, BGE_MAX],
            "bigram_jaccard_max": BIGRAM_JACCARD_MAX,
            "nli_entail_min": NLI_ENTAIL_MIN,
            "nli_contra_max": NLI_CONTRA_MAX,
            "synth_len_ratio_window": [SYNTH_LEN_RATIO_MIN, SYNTH_LEN_RATIO_MAX],
            "copy_13gram_max": COPY_13GRAM_MAX,
            "max_train_tokens": MAX_TRAIN_TOKENS,
            "human_p_ai_max": HUMAN_P_AI_MAX,
            "ai_p_ai_min": AI_P_AI_MIN,
            "ai_p_margin_min": AI_P_MARGIN_MIN,
        },
        "zero_leakage_audit": raw_audit,
        "proxy_used": "frozen_old_v5_proxy_only (no V6 proxy self-filtering)",
    }
    _write_json(rep_dir / "stage2_sft_summary.json", summary)
    _record_run_manifest(rep_dir, "filter", args, extra={"sft_unique_messages": unique_msg_count, "meets_target": summary["meets_target_range"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if bool(getattr(args, "strict_target_gate", False)) and not summary["meets_target_range"]:
        raise RuntimeError(
            f"SFT target gate FAILED: unique_messages={unique_msg_count} (min={min_sft_unique}), "
            f"non_cs_shortfalls={non_cs_shortfalls}"
        )


# ---------------------------------------------------------------------------
# Phase conservative: DPO negative source A (skeleton-preserving mild tweaks)
# ---------------------------------------------------------------------------
def run_conservative(args: argparse.Namespace) -> None:
    data_dir, rep_dir, prefix = _resolve_paths(args)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    selected = _read_jsonl(data_dir / f"{prefix}_selected_pairs.jsonl")
    if not selected:
        raise RuntimeError(f"未找到 {data_dir / f'{prefix}_selected_pairs.jsonl'}，请先运行 --phase filter")

    from transformers import AutoTokenizer

    tok_dir = TOKENIZER_DIR if TOKENIZER_DIR.exists() else None
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir else cfg["models"]["base_model"])
    fit_pairs = [p for p in selected if _dpo_pair_fits(tokenizer, p)]

    raw_path = data_dir / f"{prefix}_conservative_raw.jsonl"
    done_ids = {str(r.get("task_id")) for r in _dedup_by(_read_jsonl(raw_path))}
    rng = random.Random(args.seed + 17)
    # Only generate conservative negatives for DPO-fit pairs (prompt<=410 & total<=664)
    pending_pool = [p for p in fit_pairs if p["task_id"] not in done_ids]
    rng.shuffle(pending_pool)
    pending = pending_pool[: max(0, int(args.conservative_candidates))]
    print(
        f"[{prefix.upper()} Conservative] selected_pool={len(selected)} dpo_fit_pairs={len(fit_pairs)} "
        f"cached={len(done_ids)} fit_pending={len(pending_pool)} run_now={len(pending)}",
        flush=True,
    )
    if not pending:
        print(f"[{prefix.upper()} Conservative] All target fit candidates already cached.", flush=True)
        return

    ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=int(args.budget_tokens))
    write_lock = threading.Lock()
    stats: Counter[str] = Counter()
    t0 = time.perf_counter()

    def _process_one(pair: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        ai_text = pair["ai_text"]
        masked_ai, mp = protect_with_placeholders(ai_text, terms=terms)
        max_tok = min(950, max(300, int(len(masked_ai) * 2.3)))
        try:
            raw = ds.chat(
                messages=[
                    {"role": "system", "content": CONSERVATIVE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"【待保守改写 AI 段落】\n{masked_ai}"},
                ],
                temperature=0.55,
                top_p=0.90,
                max_tokens=max_tok,
            )
            cons_clean_masked = _clean_out(raw)
            cons_text, intact = restore_placeholders(cons_clean_masked, mp)
            cons_text = _clean_cjk_spacing(cons_text)
            if not intact or len(cons_text) < 60:
                return None, "restore_or_len"
            if cons_text.strip() in (ai_text.strip(), pair["human_text"].strip()):
                return None, "identical_text"
            if has_cjk_typography_leak(cons_text, source=ai_text):
                return None, "typography_leak"
            if has_hallucinated_english_tokens(cons_text, source=ai_text):
                return None, "hallucinated_english_token"
            if not check_rigid_tokens(ai_text, cons_text, terms=terms).passed:
                return None, "rigid_fail"
            return (
                {
                    "task_id": pair["task_id"],
                    "chunk_id": pair["chunk_id"],
                    "doc_id": pair["doc_id"],
                    "discipline": pair["discipline"],
                    "style": pair["style"],
                    "conservative_text": cons_text,
                },
                "ok",
            )
        except DeepSeekBudgetExceededError:
            raise
        except Exception as exc:  # noqa: BLE001
            print(f"  [{prefix.upper()} Conservative warn] {pair['task_id']} failed: {type(exc).__name__}: {exc}", flush=True)
            return None, "api_error"

    budget_hit = False
    with raw_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futs = {pool.submit(_process_one, p): p for p in pending}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                try:
                    rec, reason = fut.result()
                except DeepSeekBudgetExceededError as be:
                    if not budget_hit:
                        print(f"[{prefix.upper()} Conservative] DeepSeek budget ceiling reached cleanly: {be}", flush=True)
                    budget_hit = True
                    continue
                except Exception as exc:  # noqa: BLE001
                    stats["api_error"] += 1
                    print(f"  [{prefix.upper()} Conservative warn] worker exception: {exc}", flush=True)
                    continue
                stats[reason] += 1
                if rec is not None:
                    with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                if i % 50 == 0 or i == len(pending):
                    u = ds.usage_summary()
                    print(
                        f"  [{prefix.upper()} Conservative] {i}/{len(pending)} done | ok={stats['ok']} reason={dict(stats)} "
                        f"| ds_tokens={u['session_total_tokens']:,} elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    usage = ds.usage_summary()
    cons_summary_path = rep_dir / "stage3_conservative_summary.json"
    prev_cons = json.loads(cons_summary_path.read_text(encoding="utf-8")) if cons_summary_path.exists() else {}
    cum_tokens = int(prev_cons.get("cumulative_session_total_tokens", 0)) + int(usage.get("session_total_tokens", 0))
    cum_calls = int(prev_cons.get("cumulative_api_calls", 0)) + int(usage.get("session_api_calls", 0))
    _write_json(
        cons_summary_path,
        {
            "pipeline_prefix": prefix,
            "phase": "conservative",
            "dpo_fit_pairs": len(fit_pairs),
            "generated_this_run": len(pending),
            "cached_raw_total": len(_dedup_by(_read_jsonl(raw_path))),
            "last_run_usage": usage,
            "last_run_stats": dict(stats),
            "last_run_budget_hit": budget_hit,
            "cumulative_session_total_tokens": cum_tokens,
            "cumulative_api_calls": cum_calls,
        },
    )
    _record_run_manifest(rep_dir, "conservative", args, extra={"generated": len(pending), "ok": stats["ok"]})
    print(f"[{prefix.upper()} Conservative DONE] usage={usage} cum_tokens={cum_tokens:,} stats={dict(stats)} budget_hit={budget_hit}", flush=True)


# ---------------------------------------------------------------------------
# Phase dpo: V6 GGUF real failures + proxy scoring + 3-source DPO assembly
# ---------------------------------------------------------------------------
def _dpo_pair_fits(tokenizer: Any, pair: dict[str, Any]) -> bool:
    prompt_str = format_dpo_prompt(
        tokenizer,
        source_para=pair["masked_ai"],
        system_prompt=PLACEHOLDER_SYSTEM_PROMPT,
    )
    p_len = len(tokenizer.encode(prompt_str, add_special_tokens=False))
    c_len = len(tokenizer.encode(pair["masked_human"], add_special_tokens=False))
    return p_len <= DPO_PROMPT_MAX_TOKENS and (p_len + c_len) <= DPO_TOTAL_MAX_TOKENS


def _sample_v6_outputs(
    fit_pairs: list[dict[str, Any]],
    args: argparse.Namespace,
    data_dir: Path,
    prefix: str,
) -> list[dict[str, Any]]:
    """Sample real V6 GGUF rewrites on DPO-fit selected pairs with multi-attempt support.

    Cache record shape: {task_id, attempt, cleaned_masked}. Legacy V6 records without `attempt` are treated as attempt 0.
    Attempts are spread round-robin and prioritized toward pairs containing rigid placeholders (higher real failure rate).
    """
    cache_path = data_dir / f"{prefix}_v6_raw_outputs.jsonl"
    cache_rows = _read_jsonl(cache_path)
    fit_ids = {p["task_id"] for p in fit_pairs}
    used_attempts: dict[str, set[int]] = {tid: set() for tid in fit_ids}
    for r in cache_rows:
        tid = str(r.get("task_id", ""))
        if tid in used_attempts:
            att = int(r.get("attempt", 0) or 0)
            used_attempts[tid].add(att)
    pre_cached_fit = sum(len(v) for v in used_attempts.values())

    rng = random.Random(args.seed + 29)
    tie_rank = {p["task_id"]: rng.random() for p in fit_pairs}
    pending_jobs: list[tuple[dict[str, Any], int]] = []

    def _alloc_attempt(pair: dict[str, Any]) -> int:
        used = used_attempts[pair["task_id"]]
        att = 0
        while att in used:
            att += 1
        used.add(att)
        return att

    # 1) Initial coverage: DPO-fit pairs with no cached V6 output yet (complex-placeholder pairs first)
    unsampled = [p for p in fit_pairs if not used_attempts[p["task_id"]]]
    unsampled.sort(key=lambda p: (-len(p.get("ph_map") or {}), tie_rank[p["task_id"]]))
    init_cap = int(args.v6_sample_count)
    if init_cap <= 0 or init_cap > len(unsampled):
        init_cap = len(unsampled)
    for p in unsampled[:init_cap]:
        pending_jobs.append((p, _alloc_attempt(p)))

    # 2) Extra round-robin attempts across placeholder-bearing pairs (equalize attempts per task)
    extra_target = max(0, int(args.v6_extra_samples))
    sched_pool = [p for p in fit_pairs if len(p.get("ph_map") or {}) >= 1]
    if not sched_pool:
        sched_pool = list(fit_pairs)
    for _ in range(extra_target):
        if not sched_pool:
            break
        best_p = min(
            sched_pool,
            key=lambda p: (
                len(used_attempts[p["task_id"]]),
                -len(p.get("ph_map") or {}),
                tie_rank[p["task_id"]],
            ),
        )
        pending_jobs.append((best_p, _alloc_attempt(best_p)))

    print(
        f"[{prefix.upper()} DPO] V6 GGUF sampling: fit_pairs={len(fit_pairs)} pre_cached_fit_attempts={pre_cached_fit} "
        f"pending_jobs={len(pending_jobs)} (init={min(init_cap, len(unsampled))}, extra={extra_target})",
        flush=True,
    )
    gguf_path = Path(str(getattr(args, "v6_gguf", "") or str(V6_GGUF_PATH)))
    if not gguf_path.is_absolute():
        gguf_path = PROJECT_ROOT / gguf_path
    if pending_jobs and (not gguf_path.exists()):
        raise FileNotFoundError(f"V6 GGUF 权重不存在: {gguf_path}")
    if pending_jobs:
        srv = find_llama_server_binary()
        if srv is None:
            raise FileNotFoundError("未找到 llama-server 可执行文件")
        batch_size = 32
        t0 = time.perf_counter()
        with LocalV5Generator(
            backend="llama_cpp",
            gguf_path=gguf_path,
            llama_server_bin=srv,
            parallel_slots=4,
        ) as gen, cache_path.open("a", encoding="utf-8") as fout:
            for start in range(0, len(pending_jobs), batch_size):
                batch = pending_jobs[start : start + batch_size]
                reqs = [
                    {"masked_src": p["masked_ai"], "n_seq": 1, "temp": 0.80, "top_p": 0.92, "rep_pen": 1.08}
                    for p, _ in batch
                ]
                outs = gen.generate_raw_batch(reqs)
                for (p, att), cand_list in zip(batch, outs):
                    if not cand_list:
                        continue
                    cleaned_masked = _clean_out(cand_list[0])
                    if not cleaned_masked:
                        continue
                    fout.write(
                        json.dumps(
                            {
                                "task_id": p["task_id"],
                                "attempt": att,
                                "cleaned_masked": cleaned_masked,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                fout.flush()
                done = min(start + len(batch), len(pending_jobs))
                print(
                    f"  [{prefix.upper()} DPO] V6 sampled {done}/{len(pending_jobs)} | tok={gen.total_gen_tokens} "
                    f"elapsed={time.perf_counter()-t0:.1f}s",
                    flush=True,
                )
        free_gpu_memory()
    return _read_jsonl(cache_path)


def _make_dpo_row(
    tokenizer: Any,
    pair: dict[str, Any],
    rejected_masked: str,
    neg_type: str,
    extra: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    if not rejected_masked or not rejected_masked.strip():
        return None, "empty_rejected"
    if rejected_masked.strip() == pair["masked_human"].strip():
        return None, "same_as_chosen"
    prompt_str = format_dpo_prompt(
        tokenizer,
        source_para=pair["masked_ai"],
        system_prompt=PLACEHOLDER_SYSTEM_PROMPT,
    )
    p_len = len(tokenizer.encode(prompt_str, add_special_tokens=False))
    c_len = len(tokenizer.encode(pair["masked_human"], add_special_tokens=False))
    r_len = len(tokenizer.encode(rejected_masked, add_special_tokens=False))
    if p_len > DPO_PROMPT_MAX_TOKENS:
        return None, "prompt_too_long"
    if (p_len + max(c_len, r_len)) > DPO_TOTAL_MAX_TOKENS:
        return None, "total_too_long"
    row = {
        "task_id": pair["task_id"],
        "doc_id": pair["doc_id"],
        "discipline": pair["discipline"],
        "style": pair["style"],
        "neg_type": neg_type,
        "prompt": prompt_str,
        "chosen": pair["masked_human"],
        "rejected": rejected_masked,
    }
    if extra:
        row.update(extra)
    return row, "ok"


def classify_v6_failure_item(
    *,
    cleaned_masked: str,
    masked_ai: str,
    restored: str,
    human_text: str,
    p_v6_out: float,
    p_chosen: float,
    nli_contra: float,
    nli_entail: float,
    placeholder_broken: bool,
    runon: bool,
    typo_leak: bool,
    rigid_bad: bool,
    copy_to_ai: float,
    require_elevated_ai_for_runon: bool = True,
) -> dict[str, Any]:
    """Zero-false-negative classifier for real V6 GGUF failure residuals.

    CRITICAL V6.2/V6.4 FIXES:
    - `len_ratio` is computed against prompt input `masked_ai` (NOT `masked_human`).
    - Low-AI clean rewrites are NEVER penalized as DPO negatives solely for length variance, copy ratio,
      or soft `runon_comma` alone when `p_v6_out <= p_chosen` (P1-5 hygiene).
    """
    len_ratio_to_ai = round(len(cleaned_masked) / max(len(masked_ai), 1), 4)
    det_ok, det_reasons, _, _ = run_deterministic_fact_guards(human_text, restored)
    det_fact_bad = not det_ok
    hallucinated_en = has_hallucinated_english_tokens(restored, source=human_text)
    high_ai = (p_v6_out >= DPO_V6_P_MIN) and (round(p_v6_out - p_chosen, 4) >= DPO_V6_MARGIN_MIN)
    nli_bad = nli_contra > DPO_V6_NLI_CONTRA_MAX
    runon_effective = bool(runon and ((not require_elevated_ai_for_runon) or (p_v6_out > p_chosen)))

    # Tier 1: unconditional real defects (residual high AI or hard safety/factual breakage)
    strict_fail = bool(
        high_ai
        or placeholder_broken
        or runon_effective
        or typo_leak
        or rigid_bad
        or nli_bad
        or det_fact_bad
        or hallucinated_en
    )

    # Tier 2: extended defects ONLY when AI risk is genuinely elevated (> p_chosen) or entailment collapsed
    low_rewrite = bool(
        copy_to_ai >= DPO_V6_LOWREWRITE_COPY_MIN
        and p_v6_out >= DPO_V6_EXT_P_MIN
        and round(p_v6_out - p_chosen, 4) >= DPO_V6_EXT_MARGIN_MIN
    )
    raw_len_drift = (len_ratio_to_ai < DPO_V6_LEN_RATIO_MIN) or (len_ratio_to_ai > DPO_V6_LEN_RATIO_MAX)
    len_drift = bool(
        raw_len_drift
        and (
            (p_v6_out >= DPO_V6_LEN_DRIFT_P_MIN and p_v6_out > p_chosen)
            or nli_entail < DPO_V6_NLI_ENTAIL_MIN
        )
    )
    extended_fail = bool(low_rewrite or len_drift)

    failure_types: list[str] = []
    if placeholder_broken:
        failure_types.append("placeholder_broken")
    if rigid_bad:
        failure_types.append("rigid_token_violation")
    if det_fact_bad:
        failure_types.append("det_fact_guard_fail")
    if hallucinated_en:
        failure_types.append("hallucinated_english_token")
    if nli_bad:
        failure_types.append("nli_contradiction")
    if high_ai:
        failure_types.append("high_ai_residual")
    if runon_effective:
        failure_types.append("runon_comma")
    if typo_leak:
        failure_types.append("typography_leak")
    if low_rewrite:
        failure_types.append("low_rewrite_copy")
    if len_drift:
        failure_types.append("severe_length_drift")

    if high_ai:
        v6_subbucket = "v6_high_ai_residual"
    elif strict_fail:
        v6_subbucket = "v6_quality_defect"
    elif extended_fail:
        v6_subbucket = "v6_extended_residual"
    else:
        v6_subbucket = "clean"

    priority = (
        (16 if high_ai else 0)
        + (8 if placeholder_broken else 0)
        + (8 if rigid_bad else 0)
        + (7 if hallucinated_en else 0)
        + (6 if det_fact_bad else 0)
        + (6 if nli_bad else 0)
        + (4 if runon_effective else 0)
        + (4 if typo_leak else 0)
        + (2 if low_rewrite else 0)
        + (1 if len_drift else 0)
    )
    return {
        "eligible": bool(strict_fail or extended_fail),
        "strict_fail": strict_fail,
        "extended_fail": extended_fail,
        "v6_subbucket": v6_subbucket,
        "high_ai": high_ai,
        "nli_bad": nli_bad,
        "det_fact_bad": det_fact_bad,
        "hallucinated_en": hallucinated_en,
        "det_reasons": det_reasons,
        "low_rewrite": low_rewrite,
        "len_drift": len_drift,
        "len_ratio_to_ai": len_ratio_to_ai,
        "failure_types": failure_types,
        "priority": priority,
    }


def assemble_dpo_rows(
    *,
    by_task: dict[str, dict[str, Any]],
    cons_eligible: list[dict[str, Any]],
    v6_eligible: list[dict[str, Any]],
    raw_eligible: list[dict[str, Any]],
    row_builder: Any,
    target_total: int,
    cons_quota: int = DPO_CONSERVATIVE_QUOTA,
    v6_quota: int = DPO_V6_QUOTA,
    raw_quota: int = DPO_RAW_QUOTA,
    v6_le_chosen_max_ratio: float | None = None,
) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
    """Assemble 3-source DPO pairs prioritizing unique tasks and preserving full metadata even during backfill."""
    dpo_rows: list[dict[str, Any]] = []
    dpo_counts: Counter[str] = Counter()
    fit_drop: Counter[str] = Counter()
    used_tasks: set[str] = set()
    seen_keys: set[str] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    v6_gt_added = 0
    v6_le_added = 0

    def _is_v6_le_chosen(item: dict[str, Any]) -> bool:
        pair = by_task[item["task_id"]]
        return float(item.get("p_v6_out", 0.0) or 0.0) <= float(pair.get("p_ai_human", 0.0) or 0.0)

    def _can_add_v6_le() -> bool:
        if v6_le_chosen_max_ratio is None:
            return True
        cap = max(0.0, min(1.0, float(v6_le_chosen_max_ratio)))
        if cap >= 1.0:
            return True
        if cap <= 0.0:
            return False
        # Enforce exact invariant: (v6_le_added + 1) / (v6_gt_added + v6_le_added + 1) <= cap
        # AND also never exceed floor(v6_quota * cap)
        next_le = v6_le_added + 1
        next_tot = v6_gt_added + next_le
        return (next_le / max(1, next_tot)) <= (cap + 1e-9) and next_le <= int(v6_quota * cap)

    def _try_add(pair: dict[str, Any], rej_masked: str, neg_type: str, extra: dict[str, Any] | None = None) -> bool:
        key = f"{pair['task_id']}__{neg_type}"
        if key in seen_keys:
            return False
        row, reason = row_builder(pair, rej_masked, neg_type, extra)
        if row is None:
            fit_drop[f"{neg_type}:{reason}"] += 1
            return False
        triple_sig = (
            _sha1_text(str(row.get("prompt") or pair.get("masked_ai", ""))),
            _sha1_text(str(row.get("chosen") or pair.get("masked_human", ""))),
            _sha1_text(str(row.get("rejected") or rej_masked)),
        )
        if triple_sig in seen_triples:
            seen_keys.add(key)
            fit_drop[f"{neg_type}:duplicate_triple"] += 1
            return False
        seen_triples.add(triple_sig)
        seen_keys.add(key)
        dpo_rows.append(row)
        dpo_counts[neg_type] += 1
        used_tasks.add(pair["task_id"])
        return True

    source_specs = [
        (
            "conservative_mild",
            cons_eligible,
            cons_quota,
            lambda c: c["masked_rej"],
            lambda c: {"p_rej": c["p_rej"], "copy_to_ai": c["copy_to_ai"]},
        ),
        (
            "v6_real_failure",
            v6_eligible,
            v6_quota,
            lambda v: v["masked_rej"],
            lambda v: {
                "p_v6_out": v["p_v6_out"],
                "placeholder_broken": bool(v["placeholder_broken"]),
                "runon_comma": bool(v["runon"]),
                "v6_attempt": int(v.get("attempt", 0) or 0),
                "v6_failure_types": list(v.get("failure_types") or []),
                "v6_strict_fail": bool(v.get("strict_fail", False)),
                "v6_subbucket": str(v.get("v6_subbucket") or "v6_quality_defect"),
                "v6_len_ratio_to_ai": v.get("len_ratio_to_ai"),
                "v6_nli_contra": v.get("nli_contra"),
                "v6_nli_entail": v.get("nli_entail"),
            },
        ),
        (
            "raw_strong_ai",
            raw_eligible,
            raw_quota,
            lambda p: p["masked_ai"],
            lambda p: {"p_ai_ai": p["p_ai_ai"], "p_margin": round(p["p_ai_ai"] - p["p_ai_human"], 4)},
        ),
    ]

    for neg_type, pool, quota, rej_getter, extra_getter in source_specs:
        if neg_type == "v6_real_failure" and v6_le_chosen_max_ratio is not None:
            # Always process p_v6_out > p_chosen BEFORE p_v6_out <= p_chosen so cap is computed against real gt count
            gt_pool = [x for x in pool if not _is_v6_le_chosen(x)]
            le_pool = [x for x in pool if _is_v6_le_chosen(x)]
            ordered = (
                [x for x in gt_pool if x["task_id"] not in used_tasks]
                + [x for x in gt_pool if x["task_id"] in used_tasks]
                + [x for x in le_pool if x["task_id"] not in used_tasks]
                + [x for x in le_pool if x["task_id"] in used_tasks]
            )
        else:
            ordered = [x for x in pool if x["task_id"] not in used_tasks] + [
                x for x in pool if x["task_id"] in used_tasks
            ]
        for item in ordered:
            if dpo_counts[neg_type] >= quota:
                break
            if neg_type == "v6_real_failure" and _is_v6_le_chosen(item) and not _can_add_v6_le():
                fit_drop["v6_real_failure:le_chosen_cap"] += 1
                continue
            pair = by_task[item["task_id"]]
            if _try_add(pair, rej_getter(item), neg_type, extra=extra_getter(item)):
                if neg_type == "v6_real_failure":
                    if _is_v6_le_chosen(item):
                        v6_le_added += 1
                    else:
                        v6_gt_added += 1

    # Backfill cleanly using the EXACT SAME extra_getter (preferring globally unused tasks first)
    cap_total = min(int(target_total), 560)
    if len(dpo_rows) < cap_total:
        for neg_type, pool, _, rej_getter, extra_getter in source_specs:
            if len(dpo_rows) >= cap_total:
                break
            ordered = [x for x in pool if x["task_id"] not in used_tasks] + [
                x for x in pool if x["task_id"] in used_tasks
            ]
            for item in ordered:
                if len(dpo_rows) >= cap_total:
                    break
                if neg_type == "v6_real_failure" and _is_v6_le_chosen(item) and not _can_add_v6_le():
                    fit_drop["v6_real_failure:le_chosen_cap"] += 1
                    continue
                pair = by_task[item["task_id"]]
                if _try_add(pair, rej_getter(item), neg_type, extra=extra_getter(item)):
                    if neg_type == "v6_real_failure":
                        if _is_v6_le_chosen(item):
                            v6_le_added += 1
                        else:
                            v6_gt_added += 1

    trimmed = dpo_rows[:cap_total]
    final_counts = Counter(r["neg_type"] for r in trimmed)
    return trimmed, final_counts, fit_drop


def run_dpo(args: argparse.Namespace) -> None:
    data_dir, rep_dir, prefix = _resolve_paths(args)
    data_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    manifest = _load_manifest()
    selected = _read_jsonl(data_dir / f"{prefix}_selected_pairs.jsonl")
    if not selected:
        raise RuntimeError(f"未找到 {data_dir / f'{prefix}_selected_pairs.jsonl'}，请先运行 --phase filter")
    by_task = {r["task_id"]: r for r in selected}
    print(f"[{prefix.upper()} DPO] selected_pairs={len(selected)}", flush=True)

    from transformers import AutoTokenizer

    tok_dir = TOKENIZER_DIR if TOKENIZER_DIR.exists() else None
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir else cfg["models"]["base_model"])

    # --- 1) Sample real V6 GGUF outputs (GPU llama.cpp) BEFORE loading proxy ---
    fit_pairs = [p for p in selected if _dpo_pair_fits(tokenizer, p)]
    by_task_fit = {p["task_id"]: p for p in fit_pairs}
    print(f"[{prefix.upper()} DPO] dpo_fit_pairs={len(fit_pairs)}/{len(selected)}", flush=True)
    v6_cache = _sample_v6_outputs(fit_pairs, args, data_dir=data_dir, prefix=prefix)
    extra_v6_path_str = str(getattr(args, "extra_v6_raw_outputs", "") or "").strip()
    if extra_v6_path_str:
        extra_v6_p = Path(extra_v6_path_str)
        if not extra_v6_p.is_absolute():
            extra_v6_p = PROJECT_ROOT / extra_v6_p
        if extra_v6_p.is_file():
            extra_rows = _read_jsonl(extra_v6_p)
            v6_cache = list(v6_cache) + extra_rows
            print(f"[{prefix.upper()} DPO] Merged {len(extra_rows)} extra real-model rows from {extra_v6_p.name}", flush=True)
    v6_by_task: dict[str, list[dict[str, Any]]] = {}
    for r in v6_cache:
        tid = str(r.get("task_id", ""))
        if tid not in by_task_fit:
            continue
        v6_by_task.setdefault(tid, []).append(r)

    # --- 2) Score conservative & V6 outputs with frozen V5 proxy in one GPU load ---
    cons_raw = _dedup_by(_read_jsonl(data_dir / f"{prefix}_conservative_raw.jsonl"))
    cons_candidates: list[dict[str, Any]] = []
    cons_pre_drop: Counter[str] = Counter()
    for rec in cons_raw:
        pair = by_task.get(rec["task_id"])
        if pair is None or pair["task_id"] not in by_task_fit:
            cons_pre_drop["not_dpo_fit_or_missing"] += 1
            continue
        cons_text = _clean_cjk_spacing(rec["conservative_text"])
        copy_to_ai = round(float(compute_copy_ratio(cons_text, [pair["ai_text"]], n=13)), 4)
        # CRITICAL FIX: pass terms=terms to match pair["masked_ai"] placeholder mapping!
        m_ai_cons, m_cons, _, ok_align = align_placeholders_pair(pair["ai_text"], cons_text, terms=terms)
        if not ok_align:
            cons_pre_drop["placeholder_align_fail"] += 1
            continue
        if m_ai_cons != pair["masked_ai"]:
            cons_pre_drop["placeholder_map_mismatch"] += 1
            continue
        cons_candidates.append({"task_id": rec["task_id"], "cons_text": cons_text, "masked_rej": m_cons, "copy_to_ai": copy_to_ai})

    v6_scored_items: list[dict[str, Any]] = []
    v6_pre_drop: Counter[str] = Counter()
    for pair in fit_pairs:
        attempts = v6_by_task.get(pair["task_id"]) or []
        seen_clean: set[str] = set()
        src_ph_cnt = Counter(re.findall(r"⟦[^⟧]*⟧", pair["masked_ai"]))
        ph_keys = set(src_ph_cnt.keys())
        for rec in sorted(attempts, key=lambda x: int(x.get("attempt", 0) or 0)):
            cleaned = rec["cleaned_masked"]
            if cleaned in seen_clean:
                continue
            seen_clean.add(cleaned)
            found_ph = re.findall(r"⟦[^⟧]*⟧", cleaned)
            if any(ph not in ph_keys for ph in found_ph):
                v6_pre_drop["unknown_placeholder"] += 1
                continue
            restored, _ = restore_placeholders(cleaned, pair["ph_map"])
            restored = _clean_cjk_spacing(restored)
            if len(restored.strip()) < 40:
                v6_pre_drop["too_short"] += 1
                continue
            # Correct placeholder-integrity check: compare placeholder multiset against masked source
            out_ph_cnt = Counter(found_ph)
            placeholder_broken = out_ph_cnt != src_ph_cnt
            runon = has_runon_comma_splice(restored, source=pair["human_text"])
            typo = has_cjk_typography_leak(restored, source=pair["human_text"])
            rigid_bad = not check_rigid_tokens(pair["human_text"], restored, terms=terms).passed
            copy_to_src = round(float(compute_copy_ratio(cleaned, [pair["masked_ai"]], n=13)), 4)
            v6_scored_items.append(
                {
                    "task_id": pair["task_id"],
                    "attempt": int(rec.get("attempt", 0) or 0),
                    "masked_rej": cleaned,
                    "restored": restored,
                    "placeholder_broken": placeholder_broken,
                    "runon": runon,
                    "typo_leak": typo,
                    "rigid_bad": rigid_bad,
                    "copy_to_ai": copy_to_src,
                }
            )

    if v6_scored_items:
        # Bidirectional NLI contradiction & entailment as objective real-failure signals
        nli_v6 = BidirectionalNliScorer(cfg["models"]["nli_model"])
        nli_v6_res = nli_v6.score_batch(
            [by_task_fit[v["task_id"]]["human_text"] for v in v6_scored_items],
            [v["restored"] for v in v6_scored_items],
        )
        for v, res in zip(v6_scored_items, nli_v6_res):
            v["nli_contra"] = round(float(res.max_contradiction), 4)
            v["nli_entail"] = round(float(res.bidirectional_entail), 4)
        del nli_v6
        free_gpu_memory()

    proxy_texts: list[str] = []
    proxy_owner: list[tuple[str, int]] = []
    for i, c in enumerate(cons_candidates):
        proxy_texts.append(c["cons_text"])
        proxy_owner.append(("cons", i))
    for i, v in enumerate(v6_scored_items):
        proxy_texts.append(v["restored"])
        proxy_owner.append(("v6", i))

    proxy = ProxyDetectorScorer(str(V5_PROXY_DIR))
    if proxy_texts:
        scores = proxy.predict_ai_probs(proxy_texts)
    else:
        scores = []
    del proxy
    free_gpu_memory()

    for (kind, idx), sc in zip(proxy_owner, scores):
        if kind == "cons":
            cons_candidates[idx]["p_rej"] = round(float(sc), 4)
        else:
            v6_scored_items[idx]["p_v6_out"] = round(float(sc), 4)

    # --- 3) Build 3 negative pools ---
    # Source A: conservative mild rewrites
    cons_eligible: list[dict[str, Any]] = []
    cons_gate_drop: Counter[str] = Counter()
    for c in cons_candidates:
        pair = by_task[c["task_id"]]
        p_chosen = float(pair["p_ai_human"])
        if c["copy_to_ai"] < DPO_CONSERVATIVE_COPY_MIN:
            cons_gate_drop["copy_to_ai_low"] += 1
            continue
        if c["p_rej"] < DPO_CONSERVATIVE_P_MIN:
            cons_gate_drop["p_rej_low"] += 1
            continue
        if round(c["p_rej"] - p_chosen, 4) < DPO_CONSERVATIVE_MARGIN_MIN:
            cons_gate_drop["margin_low"] += 1
            continue
        cons_eligible.append(c)

    # Source B: real V6 GGUF failure residuals (pick at most one best failure per task for distinct tasks)
    v6_eligible_by_task: dict[str, dict[str, Any]] = {}
    v6_elig_counts: Counter[str] = Counter()
    v6_strict_tasks: set[str] = set()
    v6_ext_tasks: set[str] = set()
    for v in v6_scored_items:
        pair = by_task[v["task_id"]]
        p_chosen = float(pair["p_ai_human"])
        cls = classify_v6_failure_item(
            cleaned_masked=v["masked_rej"],
            masked_ai=pair["masked_ai"],
            restored=v["restored"],
            human_text=pair["human_text"],
            p_v6_out=float(v["p_v6_out"]),
            p_chosen=p_chosen,
            nli_contra=float(v.get("nli_contra", 0.0) or 0.0),
            nli_entail=float(v.get("nli_entail", 1.0) or 1.0),
            placeholder_broken=bool(v["placeholder_broken"]),
            runon=bool(v["runon"]),
            typo_leak=bool(v["typo_leak"]),
            rigid_bad=bool(v["rigid_bad"]),
            copy_to_ai=float(v["copy_to_ai"]),
        )
        for ft in cls["failure_types"]:
            v6_elig_counts[ft] += 1
        if cls["strict_fail"]:
            v6_strict_tasks.add(v["task_id"])
        if not cls["eligible"]:
            continue
        v6_ext_tasks.add(v["task_id"])
        priority = int(cls["priority"])
        existing = v6_eligible_by_task.get(v["task_id"])
        if existing is None or priority > existing["priority"] or (
            priority == existing["priority"] and v["p_v6_out"] > existing["p_v6_out"]
        ):
            cur = dict(v)
            cur["priority"] = priority
            cur["strict_fail"] = cls["strict_fail"]
            cur["v6_subbucket"] = cls["v6_subbucket"]
            cur["high_ai"] = cls["high_ai"]
            cur["nli_bad"] = cls["nli_bad"]
            cur["len_ratio_to_ai"] = cls["len_ratio_to_ai"]
            cur["failure_types"] = cls["failure_types"]
            v6_eligible_by_task[v["task_id"]] = cur
    v6_eligible: list[dict[str, Any]] = list(v6_eligible_by_task.values())
    v6_elig_counts["strict_distinct_tasks"] = len(v6_strict_tasks)
    v6_elig_counts["extended_distinct_tasks"] = len(v6_ext_tasks)

    # Source C: raw strong AI drafts (DPO-fit pairs only)
    raw_eligible: list[dict[str, Any]] = []
    for pair in fit_pairs:
        p_ai = float(pair["p_ai_ai"])
        p_chosen = float(pair["p_ai_human"])
        if p_ai >= DPO_RAW_P_MIN and round(p_ai - p_chosen, 4) >= DPO_RAW_MARGIN_MIN:
            raw_eligible.append(pair)

    # Deterministic shuffle within each pool
    rng = random.Random(args.seed + 41)
    rng.shuffle(cons_eligible)
    rng.shuffle(v6_eligible)
    # Prioritize high-AI residuals first, then elevated-AI defects, then strict low-AI defects, preserving tie shuffle
    def _v6_bucket_rank(item: dict[str, Any]) -> tuple[int, float]:
        sb = str(item.get("v6_subbucket") or "")
        p_out = float(item.get("p_v6_out", 0.0) or 0.0)
        p_ch = float(by_task[item["task_id"]]["p_ai_human"])
        if sb == "v6_high_ai_residual":
            return (0, -p_out)
        if sb == "v6_quality_defect" and p_out > p_ch:
            return (1, -p_out)
        if sb == "v6_extended_residual":
            return (2, -p_out)
        return (3, -p_out)

    v6_eligible.sort(key=_v6_bucket_rank)
    rng.shuffle(raw_eligible)

    v6_le_cap = getattr(args, "v6_le_chosen_max_ratio", 0.25)
    dpo_rows, dpo_counts, fit_drop = assemble_dpo_rows(
        by_task=by_task,
        cons_eligible=cons_eligible,
        v6_eligible=v6_eligible,
        raw_eligible=raw_eligible,
        row_builder=lambda pair, rej_m, nt, ex: _make_dpo_row(tokenizer, pair, rej_m, nt, extra=ex),
        target_total=int(args.dpo_target_total),
        v6_le_chosen_max_ratio=(None if v6_le_cap is None or float(v6_le_cap) >= 1.0 else float(v6_le_cap)),
    )
    rng.shuffle(dpo_rows)

    # Audit BOTH actual DPO rows (chosen + restored rejected) AND selected source pairs!
    audit_texts = [p["human_text"] for p in selected] + [p["ai_text"] for p in selected]
    for row in dpo_rows:
        pair = by_task[row["task_id"]]
        audit_texts.append(row["chosen"])
        audit_texts.append(row["rejected"])
        rest_rej, _ = restore_placeholders(row["rejected"], pair["ph_map"])
        audit_texts.append(rest_rej)
    zero_leak_audit = _check_no_leakage_texts(audit_texts, manifest)

    # Contrast & length-bias health diagnostics (prevents V6.1 length-shortcut regressions)
    len_bias_by_type: dict[str, dict[str, float]] = {}
    for nt in ("conservative_mild", "v6_real_failure", "raw_strong_ai"):
        sub = [r for r in dpo_rows if r["neg_type"] == nt]
        if sub:
            ratios = [len(r["rejected"]) / max(len(r["chosen"]), 1) for r in sub]
            len_bias_by_type[nt] = {
                "n": len(sub),
                "mean_rej_over_chosen": round(statistics.mean(ratios), 4),
                "median_rej_over_chosen": round(statistics.median(ratios), 4),
            }
    v6_in_dpo = [r for r in dpo_rows if r["neg_type"] == "v6_real_failure"]
    v6_le_chosen_rows = [
        r for r in v6_in_dpo if float(r.get("p_v6_out", 0.0)) <= float(by_task[r["task_id"]]["p_ai_human"])
    ]
    v6_subbucket_counts = dict(Counter(str(r.get("v6_subbucket") or "unknown") for r in v6_in_dpo))
    v6_ft_distinct = Counter()
    for r in v6_in_dpo:
        for ft in (r.get("v6_failure_types") or []):
            v6_ft_distinct[ft] += 1
    v6_health = {
        "n": len(v6_in_dpo),
        "strict_fail_count": sum(1 for r in v6_in_dpo if r.get("v6_strict_fail")),
        "subbucket_breakdown": v6_subbucket_counts,
        "failure_types_distinct_tasks": dict(v6_ft_distinct),
        "mean_p_v6_out": round(statistics.mean(float(r.get("p_v6_out", 0.0)) for r in v6_in_dpo), 4) if v6_in_dpo else 0.0,
        "v6_le_chosen_count": len(v6_le_chosen_rows),
        "v6_le_chosen_strict_defect_count": sum(1 for r in v6_le_chosen_rows if r.get("v6_strict_fail")),
        "v6_le_chosen_non_strict_count": sum(1 for r in v6_le_chosen_rows if not r.get("v6_strict_fail")),
    }
    dpo_unique_triples = len({(_sha1_text(r["prompt"]), _sha1_text(r["chosen"]), _sha1_text(r["rejected"])) for r in dpo_rows})
    min_dpo_unique = int(getattr(args, "min_dpo_unique", 480) or 480)

    summary = {
        "pipeline_prefix": prefix,
        "phase": "dpo",
        "selected_pairs_total": len(selected),
        "dpo_fit_pairs_total": len(fit_pairs),
        "dpo_length_limits": {
            "prompt_max_tokens": DPO_PROMPT_MAX_TOKENS,
            "total_max_tokens": DPO_TOTAL_MAX_TOKENS,
        },
        "conservative_raw_records": len(cons_raw),
        "conservative_pre_drops": dict(cons_pre_drop),
        "conservative_eligible": len(cons_eligible),
        "conservative_gate_drops": dict(cons_gate_drop),
        "v6_cache_rows_total": len(v6_cache),
        "v6_dedup_scored_attempts": len(v6_scored_items),
        "v6_sampled_distinct_tasks": len(v6_by_task),
        "v6_attempts_per_task_mean": round(
            len(v6_scored_items) / max(len(v6_by_task), 1), 2
        ),
        "v6_pre_drops": dict(v6_pre_drop),
        "v6_eligibility_flags_attempts": dict(v6_elig_counts),
        "v6_failure_eligible": len(v6_eligible),
        "v6_failure_criteria_note": (
            "Tier 1 strict = high_ai_residual | placeholder_broken | rigid_token_violation | "
            "det_fact_guard_fail | nli_contradiction>0.25 | runon_comma | typography_leak; "
            "Tier 2 extended (never penalizes clean low-AI rewrites) = low_rewrite_copy(copy>=0.30 & p>=0.25 & margin>=0.12) "
            "| severe_length_drift_vs_masked_ai(ratio<0.72 or >1.32 & (p>=0.20 or nli_entail<0.35))"
        ),
        "raw_strong_pool_total": len(raw_eligible),
        "dpo_total": len(dpo_rows),
        "dpo_unique_triples": dpo_unique_triples,
        "dpo_duplicate_triples_in_output": len(dpo_rows) - dpo_unique_triples,
        "target_total": int(args.dpo_target_total),
        "target_range": [min_dpo_unique, 560],
        "meets_target_range": (
            min_dpo_unique <= dpo_unique_triples <= 560
            and (len(dpo_rows) - dpo_unique_triples) == 0
        ),
        "dpo_neg_breakdown": dict(dpo_counts),
        "dpo_discipline_breakdown": dict(Counter(r["discipline"] for r in dpo_rows)),
        "dpo_unique_tasks": len({r["task_id"] for r in dpo_rows}),
        "dpo_unique_chosen": len({_sha1_text(r["chosen"]) for r in dpo_rows}),
        "dpo_unique_docs": len({r.get("doc_id", "") for r in dpo_rows if r.get("doc_id")}),
        "dpo_length_bias_by_type": len_bias_by_type,
        "v6_negative_health": v6_health,
        "dpo_token_fit_drops": dict(fit_drop),
        "gate_constants": {
            "conservative_copy_to_ai_min": DPO_CONSERVATIVE_COPY_MIN,
            "conservative_p_rej_min": DPO_CONSERVATIVE_P_MIN,
            "conservative_margin_min": DPO_CONSERVATIVE_MARGIN_MIN,
            "v6_p_min": DPO_V6_P_MIN,
            "v6_margin_min": DPO_V6_MARGIN_MIN,
            "v6_ext_p_min": DPO_V6_EXT_P_MIN,
            "v6_ext_margin_min": DPO_V6_EXT_MARGIN_MIN,
            "v6_len_drift_p_min": DPO_V6_LEN_DRIFT_P_MIN,
            "v6_nli_entail_min": DPO_V6_NLI_ENTAIL_MIN,
            "raw_p_min": DPO_RAW_P_MIN,
            "raw_margin_min": DPO_RAW_MARGIN_MIN,
            "prompt_max_tokens": DPO_PROMPT_MAX_TOKENS,
            "total_max_tokens": DPO_TOTAL_MAX_TOKENS,
        },
        "zero_leakage_audit": zero_leak_audit,
        "chosen_source": "clean_human_academic_original",
    }
    _write_jsonl(data_dir / f"{prefix}_dpo_train.jsonl", dpo_rows)
    _write_json(rep_dir / "stage3_dpo_summary.json", summary)
    _record_run_manifest(rep_dir, "dpo", args, extra={"dpo_unique_triples": dpo_unique_triples, "meets_target": summary["meets_target_range"]})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    if bool(getattr(args, "strict_target_gate", False)) and not summary["meets_target_range"]:
        raise RuntimeError(f"DPO target gate FAILED: unique_triples={dpo_unique_triples} (min={min_dpo_unique})")


def main() -> None:
    parser = argparse.ArgumentParser(description="V6.2 Stage 1: Equal-Length Deep-Structure SFT/DPO data builder")
    parser.add_argument("--phase", choices=["prepare", "synthesize", "filter", "conservative", "dpo", "all"], default="all")
    parser.add_argument("--data-dir", type=str, default="data/v62", help="Output data directory (default: data/v62, preserves data/v61)")
    parser.add_argument("--rep-dir", type=str, default="reports/v62", help="Output reports directory (default: reports/v62, preserves reports/v61)")
    parser.add_argument("--prefix", type=str, default="v62", help="Filename prefix for generated artifacts (default: v62)")
    parser.add_argument("--corpus-dir", type=str, default="", help="External V6 raw corpus root (for prepare)")
    parser.add_argument("--from-chunks", type=str, default="", help="Optional existing sealed train chunks jsonl to clean & reuse instead of --corpus-dir")
    parser.add_argument("--v6-gguf", type=str, default="checkpoints/gguf_v6/sinphony_qwen3_4b_v6_Q8_0.gguf", help="Reference GGUF model to mine real failures from")
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--flat-cv-min", type=float, default=FLAT_CV_MIN)
    parser.add_argument("--non-cs-min-chars", type=int, default=MIN_CHUNK_CHARS, help="Minimum chunk char len for scarce non-CS disciplines")
    parser.add_argument("--non-cs-min-sentences", type=int, default=MIN_SENTENCES, help="Minimum sentences per chunk for scarce non-CS disciplines")
    parser.add_argument("--target-sft-max", type=int, default=900)
    parser.add_argument("--min-discipline-quota", type=int, default=60, help="Minimum protected SFT quota per scarce non-CS discipline")
    parser.add_argument("--non-cs-styles", type=int, default=3, help="Number of styles synthesized per non-CS chunk (1-3, default 3)")
    parser.add_argument("--non-cs-extra-variants", type=int, default=0, help="Optional extra synthesis variant passes on non-CS chunks")
    parser.add_argument("--cs-extra-variants", type=int, default=0, help="Optional extra synthesis variant passes on CS chunks")
    parser.add_argument("--topup-tasks", type=int, default=0, help="Additional synth tasks prioritizing CS chunks / style balance")
    parser.add_argument("--synth-limit", type=int, default=0, help="Only run the first N pending synth tasks (0=all; for smoke tests)")
    parser.add_argument("--budget-tokens", type=int, default=2_000_000, help="Hard DeepSeek token cap per API phase")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--conservative-candidates", type=int, default=320, help="Max NEW conservative tasks to generate per run (DPO-fit pairs only)")
    parser.add_argument("--v6-sample-count", type=int, default=400, help="Initial V6 sample coverage across DPO-fit pairs (<=0 = all unsampled)")
    parser.add_argument("--v6-extra-samples", type=int, default=0, help="Extra round-robin V6 sampling attempts across DPO-fit placeholder-bearing pairs")
    parser.add_argument("--extra-v6-raw-outputs", type=str, default="", help="Optional extra real-model raw outputs jsonl to merge into DPO failure mining")
    parser.add_argument("--v6-le-chosen-max-ratio", type=float, default=0.25, help="P1-5 hard cap on p_v6_out<=p_chosen quality-defect share inside v6_real_failure (default 0.25)")
    parser.add_argument("--dpo-target-total", type=int, default=DPO_TARGET_TOTAL)
    parser.add_argument("--min-sft-unique", type=int, default=750, help="Minimum unique SFT messages target lower bound")
    parser.add_argument("--min-dpo-unique", type=int, default=480, help="Minimum unique DPO triples target lower bound")
    parser.add_argument("--min-non-cs-unique", type=int, default=0, help="Optional minimum unique SFT messages per non-CS discipline")
    parser.add_argument("--strict-target-gate", action="store_true", help="Fail fast in filter/dpo if unique counts fall below target bounds")
    args = parser.parse_args()

    if args.phase in ("prepare", "all"):
        run_prepare(args)
    if args.phase in ("synthesize", "all"):
        run_synthesize(args)
    if args.phase in ("filter", "all"):
        run_filter(args)
    if args.phase in ("conservative", "all"):
        run_conservative(args)
    if args.phase in ("dpo", "all"):
        run_dpo(args)


if __name__ == "__main__":
    main()
