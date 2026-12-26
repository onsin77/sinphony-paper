"""Stage 5 of V6 Plan C: Sealed 9-Paper Cross-Discipline Blind A/B Benchmark (V5 GGUF vs V6 GGUF).

Definitive anti-circularity & anti-leakage benchmark resolving R-15:
1. Evaluates strictly on the 9 sealed unseen papers (`data/v6/v6_blind_test_docs.jsonl`) across 6 disciplines:
   - AI Top Journals (1 《计算机学报》 + 1 《软件学报》)
   - Computer Science & Applications (2)
   - Data Mining (1)
   - Finance / ESG (1)
   - Psychology (1)
   - Management / E-Commerce (2)
2. Hard-asserts 0% overlap between all 9 blind documents and V6 SFT / DPO / Proxy Stage A & Stage B datasets.
3. Synthesizes realistic high-AI blind input drafts (3 classic_ai + 3 punchy_ai + 3 overpolished_ai) via DeepSeek
   with strict PlaceholderGuard lock (cached to `data/v6/v6_blind_ai_inputs.jsonl`).
4. Runs BOTH Arm V5 and Arm V6 through the identical production CLI (`scripts/release_deaigc.py`) under identical
   parameters, gates, and rigid data locks (zero unilateral privileges).
5. Evaluates AI Draft vs Arm V5 vs Arm V6 using the official external Tencent Zhuque whole-document merged API
   (`is_merge=True`, hard-capped at `--zhuque-budget 185000`), and emits sanitized benchmark reports.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import (
    find_hallucinated_english_tokens,
    has_cjk_typography_leak,
    has_spurious_cjk_punc_space,
    normalize_cjk_punctuation,
)
from src.deepseek_client import DeepSeekClient
from src.placeholder_guard import check_rigid_tokens, protect_with_placeholders, restore_placeholders
from src.zhuque_client import ZhuqueClient, _cache_key as _zq_cache_key
from src.zhuque_eval import score_whole_doc_with_zhuque

BLIND_STYLE_PROMPTS: dict[str, str] = {
    "classic_ai": (
        "你是一名中文大模型学术写作助手。请将用户提供的学术论文段落改写为典型的大语言模型规整学术生成风格"
        "（结构对称、句长均匀、自然使用“值得注意的是/此外/与此同时/具体而言/从而/具有重要意义”等常见书面过渡）。\n"
        "硬性要求：\n"
        "1. 保持与原文完全一致的核心事实、实验数据归属、因果方向与论点，严禁编造或删减信息；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.90~1.18 倍之间。"
    ),
    "punchy_ai": (
        "你是一名顶尖前沿大模型论文写手。请将用户提供的学术论文段落改写为“零套话、硬核紧凑剖析风”的现代 AI 论文段落："
        "避免“综上所述/值得注意的是/不仅如此”等老套话，改用干脆利落的主题断言句开篇，随后紧凑平行地展开论据与数据，最后用一句凝练总结收尾。\n"
        "硬性要求：\n"
        "1. 忠实保留原文核心事实与主体数据对应关系，严禁编造或遗漏；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.90~1.18 倍之间。"
    ),
    "overpolished_ai": (
        "你是一名通用大模型学术润色工具。请对用户提供的学术原文进行全面“书面润色与规范化改写”，"
        "使其语态高度流畅工整、词汇抽象规范（自然使用“旨在/依托/围绕/呈现出/显著提升了/提供了重要支撑”等润色表达）。\n"
        "硬性要求：\n"
        "1. 严格忠实原文事实、限定条件与主体数据绑定，严禁增删论据；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.90~1.18 倍之间。"
    ),
}


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def _char_ngrams(text: str, n: int = 30, stride: int = 1) -> set[str]:
    t = _norm_key(text)
    if len(t) < n:
        return set()
    return {t[i : i + n] for i in range(0, len(t) - n + 1, stride)}


def _safe_conf(val: float | None) -> float:
    """Null-safe confidence extractor (preserves literal 0.0 instead of turning 0.0 into 1.0)."""
    return 1.0 if val is None else float(val)


def _normalize_rel_path(raw: str | Path | None) -> str:
    if not raw:
        return ""
    s = str(raw).strip()
    if not s:
        return ""
    p = Path(s)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            return p.name
    return s.replace("\\", "/")


def _get_current_pipeline_fingerprint() -> tuple[str, str]:
    """Return (PIPELINE_GATE_VERSION, pipeline_code_sha256) from current scripts/release_deaigc.py."""
    rel_path = PROJECT_ROOT / "scripts" / "release_deaigc.py"
    spec = importlib.util.spec_from_file_location("release_deaigc_fp_30", str(rel_path))
    if spec is None or spec.loader is None:
        return "", ""
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str(getattr(mod, "PIPELINE_GATE_VERSION", "")), str(mod.compute_pipeline_code_sha256())


def _get_current_phase4_code_sha256() -> str:
    """Return full verification code_sha256 (incl. 30_eval, 32_verify, 33_audit, tests) from 32_run_phase4_verify.py."""
    p4_path = PROJECT_ROOT / "scripts" / "32_run_phase4_verify.py"
    if not p4_path.is_file():
        return ""
    spec = importlib.util.spec_from_file_location("phase4_verify_fp_30", str(p4_path))
    if spec is None or spec.loader is None:
        return ""
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return str((mod.compute_code_hashes() or {}).get("code_sha256") or "")


def _compute_arm_qa_manifest_sha256(arm_dir: Path) -> tuple[str, int]:
    """Deterministic full SHA-256 over all `*_qa.json` files inside `arm_dir` (matches 32_run_phase4_verify.py)."""
    if not arm_dir.is_dir():
        return "", 0
    qa_files = sorted(arm_dir.glob("*_qa.json"))
    if not qa_files:
        return "", 0
    combined = hashlib.sha256()
    for fp in qa_files:
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        combined.update(f"{fp.name}:{digest}\n".encode("utf-8"))
    return combined.hexdigest(), len(qa_files)


def _load_manifest_val_hashes(v6_dir: Path) -> set[str]:
    manifest_fp = v6_dir / "split_manifest.json"
    if not manifest_fp.is_file():
        return set()
    try:
        m = json.loads(manifest_fp.read_text(encoding="utf-8"))
        return {str(h) for h in (m.get("sealed_val_para_hashes") or []) if str(h).strip()}
    except Exception:
        return set()


def verify_phase4_gate7(
    phase4_data: dict[str, Any] | None,
    *,
    expected_arm_dir: Path | None = None,
    expected_pipeline_code_sha256: str = "",
    expected_code_sha256: str = "",
    cand_tag: str = "v63",
    require_timestamp: bool = True,
) -> tuple[bool, list[str]]:
    """Strict fail-closed verification of Gate 7 (`phase4_verification.json` provenance + freshness + qualitative pass)."""
    reasons: list[str] = []
    if not isinstance(phase4_data, dict) or not phase4_data:
        return False, ["phase4_json_missing"]
    if require_timestamp and not str(phase4_data.get("timestamp_utc") or "").strip():
        reasons.append("missing_timestamp_utc")
    if phase4_data.get("all_phase4_gates_passed") is not True:
        reasons.append("all_phase4_gates_passed_not_true")
    if phase4_data.get("full_pytest_passed") is not True:
        reasons.append("full_pytest_not_passed")
    if int(phase4_data.get("pytest_passed_count", 0) or 0) <= 0:
        reasons.append("pytest_passed_count_zero")
    if int(phase4_data.get("pytest_failed_count", 1) or 0) != 0:
        reasons.append("pytest_failed_count_nonzero")
    if int(phase4_data.get("privacy_gate_violations", 1)) != 0:
        reasons.append("privacy_gate_violations_nonzero")
    if phase4_data.get("qualitative_audit_passed") is not True:
        reasons.append(f"qualitative_audit_not_passed:{phase4_data.get('qualitative_audit_status')}")
    if int(phase4_data.get("arm_qa_count", 0) or 0) <= 0:
        reasons.append("arm_qa_count_zero")
    if phase4_data.get(f"{cand_tag}_qualitative_hallucinated_en_paras") not in (0,):
        reasons.append(f"hallucinated_en_not_zero:{phase4_data.get(f'{cand_tag}_qualitative_hallucinated_en_paras')}")
    if phase4_data.get(f"{cand_tag}_qualitative_spurious_cjk_spaces") not in (0,):
        reasons.append(f"spurious_cjk_space_not_zero:{phase4_data.get(f'{cand_tag}_qualitative_spurious_cjk_spaces')}")
    if expected_pipeline_code_sha256:
        recorded_code_sha = str(phase4_data.get("pipeline_code_sha256") or "")
        if not recorded_code_sha:
            reasons.append("missing_pipeline_code_sha256")
        elif recorded_code_sha != expected_pipeline_code_sha256:
            reasons.append("stale_pipeline_code_sha256_mismatch")
    if expected_code_sha256:
        recorded_full_sha = str(phase4_data.get("code_sha256") or "")
        if not recorded_full_sha:
            reasons.append("missing_phase4_code_sha256")
        elif recorded_full_sha != expected_code_sha256:
            reasons.append("stale_phase4_code_sha256_mismatch")
    if expected_arm_dir is not None:
        cur_qa_sha, cur_qa_cnt = _compute_arm_qa_manifest_sha256(expected_arm_dir)
        recorded_qa_sha = str(phase4_data.get("arm_qa_sha256") or "")
        if cur_qa_cnt <= 0:
            reasons.append("expected_arm_dir_has_no_qa")
        elif not recorded_qa_sha:
            reasons.append("missing_arm_qa_sha256")
        elif recorded_qa_sha != cur_qa_sha:
            reasons.append("stale_arm_qa_sha256_mismatch")
    return (len(reasons) == 0), reasons


def verify_fact_audit_gate8(
    fact_audit_data: dict[str, Any] | None,
    *,
    cand_tag: str,
    expected_arm_dir: Path | None = None,
    min_factual_ok_rate: float = 0.97,
    min_fully_clean_rate: float = 0.95,
    baseline_tag: str = "v5",
    require_independent_auditor: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Strict fail-closed verification of Gate 8 (versioned DeepSeek LLM Fact Fidelity Audit)."""
    reasons: list[str] = []
    if not isinstance(fact_audit_data, dict) or not fact_audit_data:
        return False, ["fact_audit_json_missing"], {}
    if str(fact_audit_data.get("schema_version") or "") != "fact_audit_v1":
        reasons.append(f"unexpected_schema_version:{fact_audit_data.get('schema_version')}")
    prov = fact_audit_data.get("provenance") or {}
    is_independent = bool(prov.get("independent_auditor", False))
    if require_independent_auditor and not is_independent:
        reasons.append("circular_same_critic_audit_rejected")
    arms_map = fact_audit_data.get("arms") or {}
    arm_rec = arms_map.get(cand_tag)
    if not isinstance(arm_rec, dict):
        reasons.append(f"arm_missing_in_fact_audit:{cand_tag}")
        return False, reasons, {}
    rew_total = int(arm_rec.get("rewritten_total", 0) or 0)
    audited = int(arm_rec.get("audited", 0) or 0)
    unaudited = int(arm_rec.get("unaudited_count", max(0, rew_total - audited)) or 0)
    if rew_total <= 0:
        reasons.append("rewritten_total_zero")
    if unaudited != 0 or audited != rew_total:
        reasons.append(f"incomplete_fact_audit:{audited}/{rew_total}")
    if expected_arm_dir is not None:
        cur_qa_sha, cur_qa_cnt = _compute_arm_qa_manifest_sha256(expected_arm_dir)
        rec_qa_sha = str(arm_rec.get("arm_qa_sha256") or "")
        if cur_qa_cnt <= 0:
            reasons.append("expected_arm_dir_has_no_qa")
        elif not rec_qa_sha:
            reasons.append("missing_fact_audit_arm_qa_sha256")
        elif rec_qa_sha != cur_qa_sha:
            reasons.append("stale_fact_audit_arm_qa_sha256_mismatch")
    f_ok_rate = float(arm_rec.get("factual_ok_rate", 0.0) or 0.0)
    clean_rate = float(arm_rec.get("fully_clean_rate", 0.0) or 0.0)
    if f_ok_rate < float(min_factual_ok_rate):
        reasons.append(f"factual_ok_below_threshold:{f_ok_rate:.4f}<{min_factual_ok_rate:.2f}")
    if clean_rate < float(min_fully_clean_rate):
        reasons.append(f"fully_clean_below_threshold:{clean_rate:.4f}<{min_fully_clean_rate:.2f}")
    base_rec = arms_map.get(baseline_tag)
    if isinstance(base_rec, dict) and int(base_rec.get("rewritten_total", 0) or 0) > 0:
        base_f_ok = float(base_rec.get("factual_ok_rate", 0.0) or 0.0)
        if f_ok_rate < base_f_ok:
            reasons.append(f"factual_ok_below_{baseline_tag}:{f_ok_rate:.4f}<{base_f_ok:.4f}")
    summary = {
        "auditor_mode": str(prov.get("auditor_mode") or "same_critic"),
        "auditor_model": str(prov.get("model") or ""),
        "independent_auditor": is_independent,
        "rewritten_total": rew_total,
        "audited": audited,
        "factual_ok_count": int(arm_rec.get("factual_ok_count", 0) or 0),
        "factual_ok_rate": round(f_ok_rate, 4),
        "fully_clean_count": int(arm_rec.get("fully_clean_count", 0) or 0),
        "fully_clean_rate": round(clean_rate, 4),
        "fact_fail_count": int(arm_rec.get("fact_fail_count", 0) or 0),
        "tone_only_count": int(arm_rec.get("tone_only_count", 0) or 0),
        "severe_colloquial_count": int(arm_rec.get("severe_colloquial_count", 0) or 0),
        "severe_colloquial_in_fact_fail": int(arm_rec.get("severe_colloquial_in_fact_fail", 0) or 0),
        "severe_colloquial_in_tone_only": int(arm_rec.get("severe_colloquial_in_tone_only", 0) or 0),
        "active_cache_tokens": int(arm_rec.get("active_cache_tokens", 0) or 0),
        "session_new_api_calls": int(arm_rec.get("session_new_api_calls", 0) or 0),
        "session_cache_hits": int(arm_rec.get("session_cache_hits", 0) or 0),
        "session_new_billed_tokens": int(arm_rec.get("session_new_billed_tokens", 0) or 0),
        "arm_qa_sha256": str(arm_rec.get("arm_qa_sha256") or ""),
    }
    return (len(reasons) == 0), reasons, summary


def evaluate_unified_promotion_gates(
    *,
    cand_tag: str,
    arm_summary: dict[str, dict[str, Any]],
    leak_overlaps: int,
    g7_ok: bool | None = None,
    g7_reasons: list[str] | None = None,
    g8_ok: bool | None = None,
    g8_reasons: list[str] | None = None,
    n_papers: int = 9,
) -> dict[str, Any]:
    """Compute unified fail-closed promotion gates (Gate 1–Gate 8 + verdict) for `cand_tag` vs V5.

    Strictly preserves rewritten-paragraph macro-averaged NLI for Gate 4 (<=0.015) and Gate 4b (<=0.009)
    so gate definitions are never silently relaxed post-hoc.
    """
    cand = arm_summary.get(cand_tag) or {}
    v5 = arm_summary.get("v5") or {}
    qual = cand.get("qualitative_audit") or {}

    cand_zq = cand.get("zhuque_mean_pct")
    v5_zq = v5.get("zhuque_mean_pct")
    cand_conf = cand.get("zhuque_mean_conf")
    v5_conf = v5.get("zhuque_mean_conf")
    cand_scored = int(cand.get("zhuque_scored_papers", 0) or 0)
    cand_zero = int(cand.get("zhuque_zero_pct_papers", 0) or 0)
    cand_bge = float(cand.get("bge_mean", 0.0) or 0.0)
    cand_nli = float(cand.get("nli_contra_mean", 1.0) if cand.get("nli_contra_mean") is not None else 1.0)
    cand_rigid = float(cand.get("rigid_pass_rate", 0.0) or 0.0)
    cand_typo = int(cand.get("typo_leaks_total", 1) or 0)

    # Gate 1: strictly better Zhuque mean than V5 (and <4.33%); if V5 itself hits exact 0.00% floor,
    # candidate must also hit 0.00% floor with non-worse/lower softmax confidence.
    if cand_scored == n_papers and cand_zq is not None and v5_zq is not None:
        if float(v5_zq) > 0.0:
            g1_pass = bool(float(cand_zq) < float(v5_zq) and float(cand_zq) < 4.33)
        else:
            g1_pass = bool(
                abs(float(cand_zq)) < 1e-6
                and cand_conf is not None
                and v5_conf is not None
                and float(cand_conf) <= float(v5_conf)
            )
    else:
        g1_pass = False

    gate_checks: dict[str, bool] = {
        "gate_1_zhuque_mean_lt_v5_and_lt_4_33": g1_pass,
        "gate_2_zero_pct_papers_ge_8_of_9": bool(cand_scored == n_papers and cand_zero >= 8),
        "gate_3_bge_ge_094": bool(cand_bge >= 0.94),
        "gate_4_nli_contra_le_0015": bool(cand_nli <= 0.015),
        "gate_4b_nli_contra_le_0009": bool(cand_nli <= 0.009),
        "gate_5_rigid_100_and_zero_typo": bool(cand_rigid >= 0.9999 and cand_typo == 0),
        "gate_5b_zero_hallucinated_en_and_cjk_space": bool(
            int(qual.get("hallucinated_en_paras", 1)) == 0 and int(qual.get("spurious_cjk_space_paras", 1)) == 0
        ),
        "gate_6_zero_leakage_overlaps_0": bool(int(leak_overlaps) == 0),
        "gate_7_phase4_regression_privacy_verified": bool(g7_ok is True),
        "gate_8_fact_fidelity_verified": bool(g8_ok is True),
    }
    failed_gates = [k for k, v in gate_checks.items() if not v]
    all_passed = len(failed_gates) == 0
    return {
        "candidate": cand_tag,
        "nli_metric_basis": "rewritten_para_macro_mean",
        "supplementary_nli_all_para_mean": cand.get("all_para_nli_contra_mean"),
        "supplementary_nli_rew_micro_mean": cand.get("nli_contra_rew_micro_mean"),
        **gate_checks,
        "all_passed": all_passed,
        "failed_gates": failed_gates,
        "gate_7_failure_reasons": list(g7_reasons or ([] if g7_ok is True else ["phase4_json_not_provided_for_arm"])),
        "gate_8_failure_reasons": list(g8_reasons or ([] if g8_ok is True else ["fact_audit_json_not_provided"])),
        "verdict": "PROMOTE_ELIGIBLE" if all_passed else "HOLD_DEFAULT_V5",
    }


def _validate_cached_arm_qa(
    qa_json: Path,
    *,
    expected_engine: str,
    expected_mode: str,
    expected_fact_check: bool,
    expected_gguf: str,
    expected_n_paras: int,
    expected_proxy_dir: str = "",
    expected_lora: str = "",
    expected_pipeline_gate_version: str = "",
    expected_pipeline_code_sha256: str = "",
    expected_input_sha256: str = "",
) -> tuple[bool, str]:
    """Verify cached arm QA matches current benchmark parameters before reuse (prevents silent mixed-arm bias)."""
    if not qa_json.exists():
        return False, "qa_missing"
    try:
        qa = json.loads(qa_json.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, f"qa_unreadable:{type(exc).__name__}"
    summary = qa.get("summary") or {}
    if summary.get("engine") != expected_engine:
        return False, f"engine_mismatch:{summary.get('engine')}!={expected_engine}"
    if summary.get("mode") != expected_mode:
        return False, f"mode_mismatch:{summary.get('mode')}!={expected_mode}"
    if bool(summary.get("fact_check_enabled", False)) != bool(expected_fact_check):
        return False, f"fact_check_mismatch:{summary.get('fact_check_enabled')}!={expected_fact_check}"
    if expected_n_paras > 0 and int(summary.get("n_paras", -1) or -1) != int(expected_n_paras):
        return False, f"n_paras_mismatch:{summary.get('n_paras')}!={expected_n_paras}"
    if expected_gguf and expected_engine in ("local", "cascade"):
        cached_gguf = str(summary.get("local_gguf") or "")
        if not cached_gguf:
            return False, "gguf_missing"
        if Path(cached_gguf).name != Path(expected_gguf).name:
            return False, f"gguf_mismatch:{cached_gguf}!={Path(expected_gguf).name}"
    if expected_proxy_dir:
        cached_proxy = _normalize_rel_path(summary.get("proxy_dir"))
        exp_proxy = _normalize_rel_path(expected_proxy_dir)
        if not cached_proxy:
            return False, "proxy_dir_missing"
        if cached_proxy != exp_proxy:
            return False, f"proxy_dir_mismatch:{cached_proxy}!={exp_proxy}"
    if expected_lora:
        cached_lora = _normalize_rel_path(summary.get("local_lora"))
        exp_lora = _normalize_rel_path(expected_lora)
        if not cached_lora:
            return False, "lora_missing"
        if cached_lora != exp_lora:
            return False, f"lora_mismatch:{cached_lora}!={exp_lora}"
    if expected_pipeline_gate_version:
        cached_gv = str(summary.get("pipeline_gate_version") or "")
        if not cached_gv:
            return False, "pipeline_gate_version_missing"
        if cached_gv != expected_pipeline_gate_version:
            return False, f"pipeline_gate_version_mismatch:{cached_gv}!={expected_pipeline_gate_version}"
    if expected_pipeline_code_sha256:
        cached_sha = str(summary.get("pipeline_code_sha256") or "")
        if not cached_sha:
            return False, "pipeline_code_sha256_missing"
        if cached_sha != expected_pipeline_code_sha256:
            return False, "pipeline_code_sha256_mismatch"
    if expected_input_sha256:
        cached_in_sha = str(summary.get("input_sha256") or "")
        if not cached_in_sha:
            return False, "input_sha256_missing"
        if cached_in_sha != expected_input_sha256:
            return False, "input_sha256_mismatch"
    return True, "ok"


def _clean_out(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = re.sub(r"^(?:改写后[：:]|改写结果[：:]|输出[：:]|润色后[：:])\s*", "", s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return normalize_cjk_punctuation(" ".join(lines)).strip()


_V6_NON_TRAIN_SKIP_FILES = frozenset(
    {
        "v6_blind_test_docs.jsonl",
        "v6_blind_ai_inputs.jsonl",
        "v6_val_human.jsonl",
        "v6_proxy_val_base.jsonl",
        "v6_zhuque_val.jsonl",
    }
)


def verify_zero_blind_leakage(
    v6_dir: Path,
    blind_docs: list[dict[str, Any]],
    *,
    ngram_len: int = 30,
    extra_val_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Hard-assert zero blind leakage (exact SHA-1 + 30-char n-gram) across ALL V6 training/distillation/intermediate files.

    Also checks all V6 train-only files against:
    - All sealed validation exact hashes (443 hashes from split_manifest.json + v6_val_human.jsonl).
    - Validation chunk 30-char n-grams (61,033 n-grams from v6_val_human.jsonl): hard-fails on any prose overlap
      (>=15 CJK chars), and transparently logs short bilingual terminology gloss collisions (<15 CJK chars) so
      historical V6 datasets are audited with full honesty.
    """
    blind_hashes: set[str] = set()
    blind_ngrams: set[str] = set()
    for d in blind_docs:
        for p in d.get("full_body_paras", []) + d.get("train_chunks", []):
            blind_hashes.add(_sha1_text(p))
            blind_ngrams |= _char_ngrams(p, n=ngram_len)

    val_hashes: set[str] = set(extra_val_hashes or set()) | _load_manifest_val_hashes(v6_dir)
    val_ngrams: set[str] = set()
    val_chunk_count = 0
    val_fp = v6_dir / "v6_val_human.jsonl"
    if val_fp.is_file():
        for line in val_fp.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                if isinstance(rec.get("text"), str) and rec["text"].strip():
                    val_chunk_count += 1
                    val_hashes.add(_sha1_text(rec["text"]))
                    val_ngrams |= _char_ngrams(rec["text"], n=ngram_len)

    checked_files: dict[str, int] = {}
    val_exact_skipped_val_split_rows = 0
    val_terminology_gloss_notes: list[dict[str, Any]] = []
    for fp in sorted(v6_dir.glob("*.jsonl")):
        if fp.name in _V6_NON_TRAIN_SKIP_FILES:
            continue
        blind_exact = 0
        blind_ngram = 0
        val_exact = 0
        val_ngram_non_gloss = 0
        total_rows = 0
        allow_val_split_rows = fp.name == "v6_synth_raw.jsonl"
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total_rows += 1
            rec = json.loads(line)
            rec_tid = str(rec.get("task_id") or rec.get("chunk_id") or rec.get("doc_id") or "").strip()
            texts: list[str] = []
            for key in (
                "text",
                "human_text",
                "ai_text",
                "masked_human",
                "masked_ai",
                "conservative_text",
                "v5_output",
                "v6_output",
                "cleaned_masked",
                "chosen",
                "rejected",
                "prompt",
            ):
                if isinstance(rec.get(key), str):
                    texts.append(rec[key])
            for m in rec.get("messages") or []:
                if isinstance(m.get("content"), str):
                    texts.append(m["content"])
            row_is_intentional_val = allow_val_split_rows and str(rec.get("split") or "").strip().lower() == "val"
            if row_is_intentional_val:
                val_exact_skipped_val_split_rows += 1
            row_gloss_recorded = False
            for t in texts:
                h = _sha1_text(t)
                if h in blind_hashes:
                    blind_exact += 1
                ngs = _char_ngrams(t, n=ngram_len) if (blind_ngrams or (val_ngrams and not row_is_intentional_val)) else set()
                if blind_ngrams and (ngs & blind_ngrams):
                    blind_ngram += 1
                if (not row_is_intentional_val) and val_hashes and h in val_hashes:
                    val_exact += 1
                if (not row_is_intentional_val) and val_ngrams and (ngs & val_ngrams):
                    matched_val_ngs = sorted(ngs & val_ngrams)
                    max_cjk_in_match = max(
                        len(re.findall(r"[\u4e00-\u9fff]", ng)) for ng in matched_val_ngs
                    )
                    if max_cjk_in_match < 15:
                        if not row_gloss_recorded:
                            val_terminology_gloss_notes.append(
                                {
                                    "file": fp.name,
                                    "row_idx": total_rows,
                                    "task_id": rec_tid,
                                    "sample_ngram": matched_val_ngs[0],
                                    "cjk_chars": max_cjk_in_match,
                                    "matched_ngrams_count": len(matched_val_ngs),
                                    "active_training_file": not allow_val_split_rows,
                                }
                            )
                            row_gloss_recorded = True
                    else:
                        val_ngram_non_gloss += 1
        total_ov = blind_exact + blind_ngram + val_exact + val_ngram_non_gloss
        assert total_ov == 0, (
            f"CRITICAL LEAKAGE: {fp.name} had blind_exact={blind_exact}, "
            f"blind_{ngram_len}char_ngram={blind_ngram}, val_exact={val_exact}, "
            f"val_{ngram_len}char_ngram_non_gloss={val_ngram_non_gloss} overlaps!"
        )
        checked_files[fp.name] = total_rows
    gloss_active_rows = [n for n in val_terminology_gloss_notes if n["active_training_file"]]
    gloss_active_files = sorted({n["file"] for n in gloss_active_rows})
    return {
        "blind_unique_para_hashes": len(blind_hashes),
        "blind_ngram_len": int(ngram_len),
        "blind_unique_ngrams": len(blind_ngrams),
        "val_unique_para_hashes": len(val_hashes),
        "val_chunk_count": val_chunk_count,
        "val_chunk_unique_ngrams": len(val_ngrams),
        "val_ngram_coverage_note": (
            f"val exact covers {len(val_hashes)} manifest+chunk hashes; "
            f"val {ngram_len}-gram covers {val_chunk_count} val chunks ({len(val_ngrams):,} n-grams; "
            f"{max(0, len(val_hashes) - val_chunk_count)} non-chunk manifest paras exact-hash only)"
        ),
        "val_exact_skipped_val_split_rows": val_exact_skipped_val_split_rows,
        "checked_training_files": checked_files,
        "blind_exact_overlaps": 0,
        "blind_ngram_overlaps": 0,
        "val_exact_overlaps": 0,
        "val_ngram_non_gloss_overlaps": 0,
        "val_terminology_gloss_active_rows": len(gloss_active_rows),
        "val_terminology_gloss_active_files": gloss_active_files,
        "val_terminology_gloss_notes": val_terminology_gloss_notes,
        "overlaps": 0,
    }


def select_core_slice(paras: list[str], target_min: int = 2900, target_max: int = 3700) -> list[str]:
    """Select a contiguous core-body slice of paragraphs (~3,000-3,600 chars) for Zhuque-budget-safe whole-doc A/B."""
    clean_p = [p.strip() for p in paras if len((p or "").strip()) >= 85]
    if not clean_p:
        return paras[:12]
    # Skip leading single-paragraph abstract if doc is long enough, so we evaluate core body prose
    start_idx = 1 if (len(clean_p) >= 12 and clean_p[0].startswith(("摘要", "摘 要"))) else 0
    picked: list[str] = []
    total_c = 0
    for p in clean_p[start_idx:]:
        if picked and total_c + len(p) > target_max:
            if total_c >= target_min:
                break
        picked.append(p)
        total_c += len(p)
        if total_c >= target_min and len(picked) >= 8:
            break
    return picked


def prepare_blind_ai_drafts(
    blind_docs: list[dict[str, Any]],
    cache_path: Path,
    docx_dir: Path,
    terms: list[str],
) -> list[dict[str, Any]]:
    docx_dir.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                cached[rec["doc_id"]] = rec

    styles = ["classic_ai", "punchy_ai", "overpolished_ai"]
    ds: DeepSeekClient | None = None
    ready: list[dict[str, Any]] = []

    for idx, doc in enumerate(blind_docs):
        doc_id = doc["doc_id"]
        style = styles[idx % len(styles)]
        if doc_id in cached:
            entry = cached[doc_id]
        else:
            if ds is None:
                ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=1_500_000)
            core_paras = select_core_slice(doc["full_body_paras"])
            ai_paras: list[str] = []
            for _p_i, h_para in enumerate(core_paras):
                masked_h, mp = protect_with_placeholders(h_para, terms=terms)
                max_tok = min(1100, max(320, int(len(masked_h) * 2.2)))
                best_ai = h_para
                for attempt in range(2):
                    try:
                        raw = ds.chat(
                            messages=[
                                {"role": "system", "content": BLIND_STYLE_PROMPTS[style]},
                                {"role": "user", "content": f"【学术原文】\n{masked_h}"},
                            ],
                            temperature=0.82 if attempt == 0 else 0.65,
                            top_p=0.92,
                            max_tokens=max_tok,
                        )
                        rest, intact = restore_placeholders(_clean_out(raw), mp)
                        rest = normalize_cjk_punctuation(rest)
                        if (
                            intact
                            and len(rest) >= 70
                            and not has_cjk_typography_leak(rest, source=h_para)
                            and check_rigid_tokens(h_para, rest, terms=terms).passed
                        ):
                            best_ai = rest
                            break
                    except Exception:
                        continue
                ai_paras.append(best_ai)
            entry = {
                "doc_id": doc_id,
                "discipline": doc["discipline"],
                "style": style,
                "n_paras": len(ai_paras),
                "total_chars": sum(len(p) for p in ai_paras),
                "human_paras": core_paras,
                "ai_paras": ai_paras,
            }
            with cache_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(
                f"[Blind Draft] Synthesized {idx+1}/{len(blind_docs)} {doc_id} ({doc['discipline']}, {style}) | "
                f"{entry['n_paras']} paras, {entry['total_chars']} chars",
                flush=True,
            )

        # Materialize clean .docx input file
        in_docx = docx_dir / f"{doc_id}_ai_input.docx"
        if not in_docx.exists():
            d = Document()
            d.add_heading(f"学术盲测文档 {doc_id}", level=1)
            for p in entry["ai_paras"]:
                d.add_paragraph(p)
            d.save(str(in_docx))
        entry["input_docx"] = str(in_docx)
        ready.append(entry)

    return ready


def extract_docx_body_paras(docx_path: Path) -> list[str]:
    d = Document(str(docx_path))
    paras = []
    for p in d.paragraphs:
        st = ((p.style.name if p.style else "") or "").lower()
        if "heading" in st or "title" in st:
            continue
        t = (p.text or "").strip()
        if len(t) >= 40:
            paras.append(t)
    return paras


def run_arm_on_doc(
    arm_name: str,
    entry: dict[str, Any],
    out_dir: Path,
    gguf_path: str,
    proxy_dir: str,
    local_lora: str,
    engine: str,
    mode: str,
    use_fact_check: bool,
    *,
    strict_pipeline_cache: bool = False,
    pipeline_gate_version: str = "",
    pipeline_code_sha256: str = "",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc_id = entry["doc_id"]
    out_docx = out_dir / f"{doc_id}_{arm_name}.docx"
    rep_prefix = out_dir / f"{doc_id}_{arm_name}"
    qa_json = Path(str(rep_prefix) + "_qa.json")
    in_p = Path(entry["input_docx"])
    input_sha256 = hashlib.sha256(in_p.read_bytes()).hexdigest() if in_p.is_file() else ""

    cache_valid = False
    cache_reason = "missing"
    if out_docx.exists() and qa_json.exists():
        cache_valid, cache_reason = _validate_cached_arm_qa(
            qa_json,
            expected_engine=engine,
            expected_mode=mode,
            expected_fact_check=use_fact_check,
            expected_gguf=gguf_path,
            expected_n_paras=int(entry.get("n_paras", 0) or 0),
            expected_proxy_dir=proxy_dir if strict_pipeline_cache else "",
            expected_lora=local_lora if strict_pipeline_cache else "",
            expected_pipeline_gate_version=pipeline_gate_version if strict_pipeline_cache else "",
            expected_pipeline_code_sha256=pipeline_code_sha256 if strict_pipeline_cache else "",
            expected_input_sha256=input_sha256 if strict_pipeline_cache else "",
        )
        if not cache_valid:
            print(
                f"  [Cache Invalidate] {doc_id} ({arm_name}) cached QA rejected ({cache_reason}); re-running cleanly...",
                flush=True,
            )

    if not cache_valid:
        cmd = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "release_deaigc.py"),
            "--input",
            entry["input_docx"],
            "--output",
            str(out_docx),
            "--report-prefix",
            str(rep_prefix),
            "--mode",
            mode,
            "--engine",
            engine,
            "--local-backend",
            "llama_cpp",
            "--llama-parallel",
            "4",
            "--gguf-path",
            gguf_path,
            "--proxy-dir",
            proxy_dir,
            "--local-lora",
            local_lora,
            "--zhuque-eval",
            "off",
        ]
        if not use_fact_check:
            cmd.append("--no-fact-check")
        t0 = time.perf_counter()
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
        elapsed = round(time.perf_counter() - t0, 2)
    else:
        elapsed = None

    qa = json.loads(qa_json.read_text(encoding="utf-8"))
    summary = qa.get("summary") or {}
    out_paras = extract_docx_body_paras(out_docx)

    # Compute exact typography leak count on output paragraphs against AI input paragraphs
    typo_leaks = sum(
        1
        for src, out in zip(entry["ai_paras"], out_paras)
        if has_cjk_typography_leak(out, source=src)
    )
    rew_bge = summary.get("rewritten_mean_bge_sim")
    if rew_bge is None:
        rew_bge = summary.get("mean_bge_sim", 0.0)
    rew_nli = summary.get("rewritten_mean_nli_contra")
    if rew_nli is None:
        rew_nli = summary.get("mean_nli_contra", 0.0)
    all_bge = summary.get("mean_bge_sim", rew_bge)
    all_nli = summary.get("mean_nli_contra", rew_nli)
    rew_nli_vals = [
        float(p.get("nli_contra", 0.0) or 0.0)
        for p in (qa.get("paragraphs") or [])
        if (p.get("source") or "").strip() != (p.get("output") or "").strip()
    ]
    return {
        "doc_id": doc_id,
        "arm": arm_name,
        "out_docx": str(out_docx),
        "out_paras": out_paras,
        "elapsed_sec": float(summary.get("elapsed_sec", elapsed or 0.0) or 0.0),
        "rewritten_paras": int(summary.get("rewritten_count", 0) or 0),
        "total_paras": int(summary.get("n_paras", len(out_paras)) or len(out_paras)),
        "high_risk_para_count": int(summary.get("high_risk_para_count", 0) or 0),
        "high_risk_rewritten_count": int(summary.get("high_risk_rewritten_count", 0) or 0),
        "high_risk_kept_original_count": max(
            0,
            int(summary.get("high_risk_para_count", 0) or 0) - int(summary.get("high_risk_rewritten_count", 0) or 0),
        ),
        "bge_mean": float(rew_bge or 0.0),
        "all_para_bge_mean": float(all_bge or 0.0),
        "nli_contra_mean": float(rew_nli or 0.0),
        "all_para_nli_contra_mean": float(all_nli or 0.0),
        "rewritten_nli_sum": round(sum(rew_nli_vals), 6),
        "rewritten_nli_count": len(rew_nli_vals),
        "rigid_pass_rate": float(summary.get("rigid_ok_rate", 1.0) if summary.get("rigid_ok_rate") is not None else 1.0),
        "typo_leaks": max(typo_leaks, int(summary.get("ascii_cjk_punc_leaks", 0) or 0)),
        "proxy_orig_mean": float(summary.get("orig_v5_mean", 0.0) or 0.0),
        "proxy_final_mean": float(summary.get("final_v5_mean", 0.0) or 0.0),
        "pipeline_gate_version": str(summary.get("pipeline_gate_version") or ""),
        "pipeline_code_sha256": str(summary.get("pipeline_code_sha256") or ""),
        "proxy_dir": str(summary.get("proxy_dir") or ""),
        "model_version": str(summary.get("model_version") or ""),
    }


def verify_candidate_zero_blind_leakage(
    cand_dir: Path,
    blind_docs: list[dict[str, Any]],
    *,
    ngram_len: int = 30,
    val_rows: list[dict[str, Any]] | None = None,
    extra_val_hashes: set[str] | None = None,
) -> dict[str, Any]:
    """Hard-assert zero blind (and optional val) leakage into ANY jsonl under `cand_dir` (exact SHA-1 + 30-char n-gram)."""
    blind_hashes: set[str] = set()
    blind_ngrams: set[str] = set()
    for d in blind_docs:
        for p in d.get("full_body_paras", []) + d.get("train_chunks", []):
            blind_hashes.add(_sha1_text(p))
            blind_ngrams |= _char_ngrams(p, n=ngram_len)
    val_hashes: set[str] = set(extra_val_hashes or set())
    val_ngrams: set[str] = set()
    for r in (val_rows or []):
        t = r.get("text") if isinstance(r, dict) else None
        if isinstance(t, str) and t.strip():
            val_hashes.add(_sha1_text(t))
            val_ngrams |= _char_ngrams(t, n=ngram_len)

    active_task_ids: set[str] = set()
    active_text_hashes: set[str] = set()
    for fp in sorted(cand_dir.glob("*.jsonl")):
        if fp.name.endswith("_synth_raw.jsonl"):
            continue
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tid = str(rec.get("task_id") or "").strip()
            if tid:
                active_task_ids.add(tid)
            for key in ("text", "human_text", "ai_text", "masked_human", "masked_ai", "chosen", "rejected", "prompt"):
                if isinstance(rec.get(key), str):
                    active_text_hashes.add(_sha1_text(rec[key]))
            for m in rec.get("messages") or []:
                if isinstance(m.get("content"), str):
                    active_text_hashes.add(_sha1_text(m["content"]))

    checked_files: dict[str, int] = {}
    val_raw_terminology_gloss_notes: list[dict[str, Any]] = []
    for fp in sorted(cand_dir.glob("*.jsonl")):
        exact_overlaps = 0
        ngram_overlaps = 0
        val_exact_overlaps = 0
        val_ngram_overlaps = 0
        is_raw_synth_cache = fp.name.endswith("_synth_raw.jsonl")
        total_rows = 0
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            total_rows += 1
            rec = json.loads(line)
            rec_tid = str(rec.get("task_id") or "").strip()
            texts: list[str] = []
            for key in (
                "text",
                "human_text",
                "ai_text",
                "masked_human",
                "masked_ai",
                "conservative_text",
                "v6_output",
                "cleaned_masked",
                "chosen",
                "rejected",
                "prompt",
            ):
                if isinstance(rec.get(key), str):
                    texts.append(rec[key])
            if "messages" in rec:
                for m in rec["messages"]:
                    if isinstance(m.get("content"), str):
                        texts.append(m["content"])
            for t in texts:
                h = _sha1_text(t)
                if h in blind_hashes:
                    exact_overlaps += 1
                ngs = _char_ngrams(t, n=ngram_len) if (blind_ngrams or val_ngrams) else set()
                if blind_ngrams and (ngs & blind_ngrams):
                    ngram_overlaps += 1
                if val_hashes and h in val_hashes:
                    val_exact_overlaps += 1
                if val_ngrams and (ngs & val_ngrams):
                    matched_val_ngs = sorted(ngs & val_ngrams)
                    max_cjk_in_match = max(
                        len(re.findall(r"[\u4e00-\u9fff]", ng)) for ng in matched_val_ngs
                    )
                    # In discarded raw synthesis caches only, a single bilingual terminology gloss
                    # like "循环神经网络（recurrentneuralnetwork，" (6 CJK + 22 ASCII) can reach 30 chars
                    # across unrelated papers. Keep all active training/chunk files and >=15-CJK matches strict,
                    # and transparently record short bilingual gloss collisions in raw caches.
                    in_active = (bool(rec_tid) and rec_tid in active_task_ids) or (h in active_text_hashes)
                    if is_raw_synth_cache and max_cjk_in_match < 15 and not in_active:
                        val_raw_terminology_gloss_notes.append(
                            {
                                "file": fp.name,
                                "task_id": rec_tid,
                                "sample_ngram": matched_val_ngs[0],
                                "cjk_chars": max_cjk_in_match,
                                "matched_ngrams_count": len(matched_val_ngs),
                                "present_in_active_training": False,
                            }
                        )
                    else:
                        val_ngram_overlaps += 1
        total_ov = exact_overlaps + ngram_overlaps + val_exact_overlaps + val_ngram_overlaps
        assert total_ov == 0, (
            f"CRITICAL LEAKAGE: {fp.name} had blind_exact={exact_overlaps}, "
            f"blind_{ngram_len}char_ngram={ngram_overlaps}, val_exact={val_exact_overlaps}, "
            f"val_{ngram_len}char_ngram={val_ngram_overlaps} overlaps!"
        )
        checked_files[fp.name] = total_rows
    return {
        "blind_unique_para_hashes": len(blind_hashes),
        "blind_ngram_len": int(ngram_len),
        "blind_unique_ngrams": len(blind_ngrams),
        "val_unique_para_hashes": len(val_hashes),
        "val_chunk_count": len(val_rows or []),
        "val_unique_ngrams": len(val_ngrams),
        "val_ngram_coverage_note": (
            f"val exact covers {len(val_hashes)} manifest+chunk hashes; "
            f"val {ngram_len}-gram covers {len(val_rows or [])} val chunks ({len(val_ngrams):,} n-grams; "
            f"{max(0, len(val_hashes) - len(val_rows or []))} non-chunk manifest paras exact-hash only)"
        ),
        "checked_training_files": checked_files,
        "exact_overlaps": 0,
        "ngram_overlaps": 0,
        "val_exact_overlaps": 0,
        "val_ngram_overlaps": 0,
        "val_raw_terminology_gloss_notes": val_raw_terminology_gloss_notes,
        "overlaps": 0,
    }


def verify_v61_zero_blind_leakage(v61_dir: Path, blind_docs: list[dict[str, Any]]) -> dict[str, Any]:
    """Backward-compatible alias scanning ALL jsonl artifacts in `v61_dir` (exact + 30-char n-gram)."""
    return verify_candidate_zero_blind_leakage(v61_dir, blind_docs)


def audit_arm_qualitative(qa_dir: Path) -> dict[str, Any]:
    """Reproducible qualitative & NLI-tail audit directly over an arm's `*_qa.json` artifacts."""
    hallucinated_hits: list[dict[str, Any]] = []
    spurious_space_paras = 0
    nli_vals: list[float] = []
    rewritten_total = 0
    for fp in sorted(qa_dir.glob("*_qa.json")):
        qa = json.loads(fp.read_text(encoding="utf-8"))
        for p in qa.get("paragraphs") or []:
            src = str(p.get("source") or "")
            out = str(p.get("output") or "")
            if out == src:
                continue
            rewritten_total += 1
            added = find_hallucinated_english_tokens(src, out)
            if added:
                hallucinated_hits.append(
                    {
                        "qa_file": fp.name,
                        "body_idx": int(p.get("body_idx", -1)),
                        "added_tokens": added,
                    }
                )
            if has_spurious_cjk_punc_space(out):
                spurious_space_paras += 1
            if p.get("nli_contra") is not None:
                nli_vals.append(float(p["nli_contra"]))
    s_nli = sorted(nli_vals)
    return {
        "rewritten_paras_scanned": rewritten_total,
        "hallucinated_en_paras": len(hallucinated_hits),
        "hallucinated_en_details": hallucinated_hits,
        "spurious_cjk_space_paras": spurious_space_paras,
        "nli_contra_median": round(statistics.median(s_nli), 4) if s_nli else 0.0,
        "nli_contra_p95": round(s_nli[min(len(s_nli) - 1, int(0.95 * len(s_nli)))], 4) if s_nli else 0.0,
        "nli_contra_max": round(max(s_nli), 4) if s_nli else 0.0,
        "nli_gt_005_count": sum(1 for x in s_nli if x > 0.05),
    }


def compute_nli_degradation_warning(
    cand_nli_mean: float,
    v5_nli_mean: float,
    *,
    nli_gt_005_count: int = 0,
    nli_contra_p95: float = 0.0,
) -> dict[str, Any]:
    """Compute crash-guard (<=0.009) and degradation-warning (<= max(V5*1.15, 0.0065)) NLI indicators."""
    cand_val = round(float(cand_nli_mean), 4)
    v5_val = round(float(v5_nli_mean), 4)
    warn_thresh = round(max(v5_val * 1.15, 0.0065), 4)
    return {
        "candidate_nli_mean": cand_val,
        "v5_nli_mean": v5_val,
        "crash_guard_threshold": 0.009,
        "crash_guard_passed": bool(cand_val <= 0.009),
        "warning_threshold": warn_thresh,
        "within_warning_threshold": bool(cand_val <= warn_thresh),
        "nli_gt_005_count": int(nli_gt_005_count),
        "nli_contra_p95": round(float(nli_contra_p95), 4),
    }


def audit_arm_pre_gate_stage_cache(qa_dir: Path) -> dict[str, Any]:
    """Audit raw pre-gate local candidates in `*_stage_cache.json` to separate model propensity from gate blocking."""
    total_cands = 0
    en_cands = 0
    en_paras = 0
    sp_cands = 0
    sp_paras = 0
    for qa_fp in sorted(qa_dir.glob("*_qa.json")):
        sc_fp = qa_fp.with_name(qa_fp.name.replace("_qa.json", "_stage_cache.json"))
        if not sc_fp.is_file():
            continue
        qa = json.loads(qa_fp.read_text(encoding="utf-8"))
        orig_by_idx: dict[int, str] = {}
        for pos, p in enumerate(qa.get("paragraphs") or []):
            idx = int(p.get("body_idx", pos))
            orig_by_idx[idx] = str(p.get("source") or "")
        sc = json.loads(sc_fp.read_text(encoding="utf-8"))
        for k, cand_list in (sc.get("local_cands") or {}).items():
            idx = int(k)
            orig = orig_by_idx.get(idx, "")
            if not orig:
                continue
            p_en = False
            p_sp = False
            for _cname, ctext in cand_list:
                total_cands += 1
                if find_hallucinated_english_tokens(orig, str(ctext or "")):
                    en_cands += 1
                    p_en = True
                if has_spurious_cjk_punc_space(str(ctext or "")):
                    sp_cands += 1
                    p_sp = True
            if p_en:
                en_paras += 1
            if p_sp:
                sp_paras += 1
    return {
        "raw_candidates_scanned": total_cands,
        "raw_hallucinated_en_cands": en_cands,
        "raw_hallucinated_en_paras": en_paras,
        "raw_hallucinated_en_rate": round(en_cands / max(1, total_cands), 4) if total_cands else 0.0,
        "raw_spurious_cjk_space_cands": sp_cands,
        "raw_spurious_cjk_space_paras": sp_paras,
    }


def run_candidate_three_arm_benchmark(
    args: argparse.Namespace,
    entries: list[dict[str, Any]],
    v6_leak_audit: dict[str, Any],
    *,
    cand_tag: str,
    cand_label: str,
    cand_gguf: str,
    cand_proxy: str,
    cand_lora: str,
    cand_data_dir: Path,
    cand_rep_dir: Path,
) -> None:
    """Three-arm sealed 9-paper blind benchmark: Arm V5 vs Arm V6 vs Arm <cand_label> (+ V6 calibrated proxy)."""
    v6_dir = PROJECT_ROOT / "data" / "v6"
    bench_dir = PROJECT_ROOT / "docs" / "benchmarks"
    cand_rep_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    blind_docs = [
        json.loads(l)
        for l in (v6_dir / "v6_blind_test_docs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    val_fp = v6_dir / "v6_val_human.jsonl"
    val_rows = (
        [json.loads(l) for l in val_fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if val_fp.exists()
        else []
    )
    manifest_val_hashes = _load_manifest_val_hashes(v6_dir)
    cand_leak_audit = verify_candidate_zero_blind_leakage(
        cand_data_dir,
        blind_docs,
        val_rows=val_rows,
        extra_val_hashes=manifest_val_hashes,
    )
    print(f"[Stage 5 · {cand_label}] {cand_label} zero-leakage audit PASSED: {json.dumps(cand_leak_audit)}", flush=True)
    leak_audit = {"v6_data": v6_leak_audit, f"{cand_tag}_data": cand_leak_audit, "overlaps": 0}

    # Reuse the existing sealed V6 run's cached outputs for Arm V5 & Arm V6 (validated for matching params)
    legacy_arm_root = PROJECT_ROOT / "reports" / "v6" / f"blind_ab_{args.engine}_{args.mode}"
    v5_out_dir = legacy_arm_root / "arm_v5"
    v6_out_dir = legacy_arm_root / "arm_v6"
    cand_out_dir = cand_rep_dir / f"blind_ab_{args.engine}_{args.mode}" / f"arm_{cand_tag}"

    v5_runs: list[dict[str, Any]] = []
    v6_runs: list[dict[str, Any]] = []
    cand_runs: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries, start=1):
        print(f"[Stage 5 · {cand_label}] Arm V5 {idx}/{len(entries)} {entry['doc_id']}", flush=True)
        v5_runs.append(
            run_arm_on_doc(
                arm_name="v5",
                entry=entry,
                out_dir=v5_out_dir,
                gguf_path=args.v5_gguf,
                proxy_dir=args.v5_proxy,
                local_lora=args.v5_lora,
                engine=args.engine,
                mode=args.mode,
                use_fact_check=args.with_fact_check,
            )
        )
    for idx, entry in enumerate(entries, start=1):
        print(f"[Stage 5 · {cand_label}] Arm V6 {idx}/{len(entries)} {entry['doc_id']}", flush=True)
        v6_runs.append(
            run_arm_on_doc(
                arm_name="v6",
                entry=entry,
                out_dir=v6_out_dir,
                gguf_path=args.v6_gguf,
                proxy_dir=args.v6_proxy,
                local_lora=args.v6_lora,
                engine=args.engine,
                mode=args.mode,
                use_fact_check=args.with_fact_check,
            )
        )
    print(f"[Stage 5 · {cand_label}] Running Arm {cand_label} ({args.engine}/{args.mode}) across {len(entries)} sealed blind papers...", flush=True)
    for idx, entry in enumerate(entries, start=1):
        print(f"  -> [Arm {cand_label}] {idx}/{len(entries)} {entry['doc_id']} ({entry['discipline']}, {entry['style']})", flush=True)
        cand_runs.append(
            run_arm_on_doc(
                arm_name=cand_tag,
                entry=entry,
                out_dir=cand_out_dir,
                gguf_path=cand_gguf,
                proxy_dir=cand_proxy,
                local_lora=cand_lora,
                engine=args.engine,
                mode=args.mode,
                use_fact_check=args.with_fact_check,
            )
        )

    zq = ZhuqueClient(
        max_tokens_budget=int(args.zhuque_budget),
        min_interval_sec=0.25,
        cache_only=bool(getattr(args, "zhuque_cache_only", False)),
    )
    per_doc_rows: list[dict[str, Any]] = []
    print(f"[Stage 5 · {cand_label}] Evaluating AI Draft vs V5 vs V6 vs {cand_label} on OFFICIAL Tencent Zhuque (cap={args.zhuque_budget:,})...", flush=True)
    for idx, (entry, r5, r6, rc) in enumerate(zip(entries, v5_runs, v6_runs, cand_runs), start=1):
        sc_ai = score_whole_doc_with_zhuque(entry["ai_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
        sc_v5 = score_whole_doc_with_zhuque(r5["out_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
        sc_v6 = score_whole_doc_with_zhuque(r6["out_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
        sc_c = score_whole_doc_with_zhuque(rc["out_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))

        def _pct(res: dict[str, Any]) -> float | None:
            return float(res["metrics"]["ai_pct"]) if res.get("ok") else None

        def _conf(res: dict[str, Any]) -> float | None:
            return float(res["metrics"]["confidence"]) if res.get("ok") else None

        ai_pct, v5_pct, v6_pct, cand_pct = _pct(sc_ai), _pct(sc_v5), _pct(sc_v6), _pct(sc_c)
        row = {
            "paper_slot": f"blind_{idx:02d}",
            "doc_id": entry["doc_id"],
            "discipline": entry["discipline"],
            "ai_style": entry["style"],
            "n_paras": entry["n_paras"],
            "chars": entry["total_chars"],
            "zhuque_ai_draft_pct": ai_pct,
            "zhuque_ai_draft_conf": _conf(sc_ai),
            "zhuque_v5_pct": v5_pct,
            "zhuque_v5_conf": _conf(sc_v5),
            "zhuque_v6_pct": v6_pct,
            "zhuque_v6_conf": _conf(sc_v6),
            f"zhuque_{cand_tag}_pct": cand_pct,
            f"zhuque_{cand_tag}_conf": _conf(sc_c),
            "v5_drop_pp": round(ai_pct - v5_pct, 2) if (ai_pct is not None and v5_pct is not None) else None,
            "v6_drop_pp": round(ai_pct - v6_pct, 2) if (ai_pct is not None and v6_pct is not None) else None,
            f"{cand_tag}_drop_pp": round(ai_pct - cand_pct, 2) if (ai_pct is not None and cand_pct is not None) else None,
            f"{cand_tag}_vs_v5_delta_pp": round(cand_pct - v5_pct, 2) if (cand_pct is not None and v5_pct is not None) else None,
            "v5_metrics": {k: v for k, v in r5.items() if k not in ("out_paras", "out_docx")},
            "v6_metrics": {k: v for k, v in r6.items() if k not in ("out_paras", "out_docx")},
            f"{cand_tag}_metrics": {k: v for k, v in rc.items() if k not in ("out_paras", "out_docx")},
        }
        per_doc_rows.append(row)
        print(
            f"  [{idx}/9 {entry['discipline']:13s} | {entry['style']:15s}] "
            f"AI={ai_pct}% -> V5={v5_pct}% (BGE={r5['bge_mean']:.3f}) | V6={v6_pct}% (BGE={r6['bge_mean']:.3f}) | "
            f"{cand_label}={cand_pct}% (BGE={rc['bge_mean']:.3f}, rew={rc['rewritten_paras']}/{rc['total_paras']})",
            flush=True,
        )

    zq_usage = zq.usage_summary()

    def _mean_nonnull(vals: list[float | None]) -> float:
        xs = [float(v) for v in vals if v is not None]
        return round(statistics.mean(xs), 4) if xs else 0.0

    by_disc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_doc_rows:
        by_disc[r["discipline"]].append(r)
    disc_summary = {}
    for disc, items in sorted(by_disc.items()):
        disc_summary[disc] = {
            "n_papers": len(items),
            "zhuque_ai_draft_mean_pct": _mean_nonnull([x["zhuque_ai_draft_pct"] for x in items]),
            "zhuque_v5_mean_pct": _mean_nonnull([x["zhuque_v5_pct"] for x in items]),
            "zhuque_v6_mean_pct": _mean_nonnull([x["zhuque_v6_pct"] for x in items]),
            f"zhuque_{cand_tag}_mean_pct": _mean_nonnull([x[f"zhuque_{cand_tag}_pct"] for x in items]),
            "v5_bge_mean": _mean_nonnull([x["v5_metrics"]["bge_mean"] for x in items]),
            "v6_bge_mean": _mean_nonnull([x["v6_metrics"]["bge_mean"] for x in items]),
            f"{cand_tag}_bge_mean": _mean_nonnull([x[f"{cand_tag}_metrics"]["bge_mean"] for x in items]),
        }

    v5_zero_papers = sum(
        1 for x in per_doc_rows if x["zhuque_v5_pct"] is not None and abs(float(x["zhuque_v5_pct"])) < 1e-6
    )
    v6_zero_papers = sum(
        1 for x in per_doc_rows if x["zhuque_v6_pct"] is not None and abs(float(x["zhuque_v6_pct"])) < 1e-6
    )
    cand_zero_papers = sum(
        1
        for x in per_doc_rows
        if x[f"zhuque_{cand_tag}_pct"] is not None and abs(float(x[f"zhuque_{cand_tag}_pct"])) < 1e-6
    )
    cand_wins_vs_v5 = sum(
        1
        for x in per_doc_rows
        if x[f"zhuque_{cand_tag}_pct"] is not None
        and x["zhuque_v5_pct"] is not None
        and (
            x[f"zhuque_{cand_tag}_pct"] < x["zhuque_v5_pct"]
            or (
                x[f"zhuque_{cand_tag}_pct"] == x["zhuque_v5_pct"]
                and _safe_conf(x[f"zhuque_{cand_tag}_conf"]) < _safe_conf(x["zhuque_v5_conf"])
            )
        )
    )
    strict_pct_wins = sum(
        1
        for x in per_doc_rows
        if x[f"zhuque_{cand_tag}_pct"] is not None
        and x["zhuque_v5_pct"] is not None
        and float(x[f"zhuque_{cand_tag}_pct"]) < float(x["zhuque_v5_pct"])
    )
    strict_pct_losses = sum(
        1
        for x in per_doc_rows
        if x[f"zhuque_{cand_tag}_pct"] is not None
        and x["zhuque_v5_pct"] is not None
        and float(x[f"zhuque_{cand_tag}_pct"]) > float(x["zhuque_v5_pct"])
    )
    strict_pct_ties = sum(
        1
        for x in per_doc_rows
        if x[f"zhuque_{cand_tag}_pct"] is not None
        and x["zhuque_v5_pct"] is not None
        and abs(float(x[f"zhuque_{cand_tag}_pct"]) - float(x["zhuque_v5_pct"])) < 1e-6
    )
    conf_tiebreak_wins = sum(
        1
        for x in per_doc_rows
        if x[f"zhuque_{cand_tag}_pct"] is not None
        and x["zhuque_v5_pct"] is not None
        and abs(float(x[f"zhuque_{cand_tag}_pct"]) - float(x["zhuque_v5_pct"])) < 1e-6
        and _safe_conf(x[f"zhuque_{cand_tag}_conf"]) < _safe_conf(x["zhuque_v5_conf"])
    )
    qual_v5 = audit_arm_qualitative(v5_out_dir)
    qual_v6 = audit_arm_qualitative(v6_out_dir)
    qual_cand = audit_arm_qualitative(cand_out_dir)
    total_paras_all = sum(int(x["n_paras"]) for x in per_doc_rows)
    v5_rew_tot = sum(int(x["v5_metrics"]["rewritten_paras"]) for x in per_doc_rows)
    v6_rew_tot = sum(int(x["v6_metrics"]["rewritten_paras"]) for x in per_doc_rows)
    cand_rew_tot = sum(int(x[f"{cand_tag}_metrics"]["rewritten_paras"]) for x in per_doc_rows)

    overall = {
        "engine": args.engine,
        "mode": args.mode,
        "with_fact_check": bool(args.with_fact_check),
        "n_blind_papers": len(per_doc_rows),
        "total_paras_all": total_paras_all,
        "zero_leakage_audit": leak_audit,
        "zhuque_usage": zq_usage,
        "zhuque_ai_draft_mean_pct": _mean_nonnull([x["zhuque_ai_draft_pct"] for x in per_doc_rows]),
        "zhuque_v5_mean_pct": _mean_nonnull([x["zhuque_v5_pct"] for x in per_doc_rows]),
        "zhuque_v6_mean_pct": _mean_nonnull([x["zhuque_v6_pct"] for x in per_doc_rows]),
        f"zhuque_{cand_tag}_mean_pct": _mean_nonnull([x[f"zhuque_{cand_tag}_pct"] for x in per_doc_rows]),
        "zhuque_ai_draft_mean_conf": _mean_nonnull([x["zhuque_ai_draft_conf"] for x in per_doc_rows]),
        "zhuque_v5_mean_conf": _mean_nonnull([x["zhuque_v5_conf"] for x in per_doc_rows]),
        "zhuque_v6_mean_conf": _mean_nonnull([x["zhuque_v6_conf"] for x in per_doc_rows]),
        f"zhuque_{cand_tag}_mean_conf": _mean_nonnull([x[f"zhuque_{cand_tag}_conf"] for x in per_doc_rows]),
        "v5_mean_drop_pp": _mean_nonnull([x["v5_drop_pp"] for x in per_doc_rows]),
        "v6_mean_drop_pp": _mean_nonnull([x["v6_drop_pp"] for x in per_doc_rows]),
        f"{cand_tag}_mean_drop_pp": _mean_nonnull([x[f"{cand_tag}_drop_pp"] for x in per_doc_rows]),
        "v5_bge_mean": _mean_nonnull([x["v5_metrics"]["bge_mean"] for x in per_doc_rows]),
        "v6_bge_mean": _mean_nonnull([x["v6_metrics"]["bge_mean"] for x in per_doc_rows]),
        f"{cand_tag}_bge_mean": _mean_nonnull([x[f"{cand_tag}_metrics"]["bge_mean"] for x in per_doc_rows]),
        "v5_nli_contra_mean": _mean_nonnull([x["v5_metrics"]["nli_contra_mean"] for x in per_doc_rows]),
        "v6_nli_contra_mean": _mean_nonnull([x["v6_metrics"]["nli_contra_mean"] for x in per_doc_rows]),
        f"{cand_tag}_nli_contra_mean": _mean_nonnull([x[f"{cand_tag}_metrics"]["nli_contra_mean"] for x in per_doc_rows]),
        "v5_rigid_pass_rate": _mean_nonnull([x["v5_metrics"]["rigid_pass_rate"] for x in per_doc_rows]),
        "v6_rigid_pass_rate": _mean_nonnull([x["v6_metrics"]["rigid_pass_rate"] for x in per_doc_rows]),
        f"{cand_tag}_rigid_pass_rate": _mean_nonnull([x[f"{cand_tag}_metrics"]["rigid_pass_rate"] for x in per_doc_rows]),
        "v5_typo_leaks_total": sum(x["v5_metrics"]["typo_leaks"] for x in per_doc_rows),
        "v6_typo_leaks_total": sum(x["v6_metrics"]["typo_leaks"] for x in per_doc_rows),
        f"{cand_tag}_typo_leaks_total": sum(x[f"{cand_tag}_metrics"]["typo_leaks"] for x in per_doc_rows),
        "v5_rewritten_paras_total": v5_rew_tot,
        "v6_rewritten_paras_total": v6_rew_tot,
        f"{cand_tag}_rewritten_paras_total": cand_rew_tot,
        "v5_zero_pct_papers_count": v5_zero_papers,
        "v6_zero_pct_papers_count": v6_zero_papers,
        "v5_elapsed_mean_sec": _mean_nonnull([x["v5_metrics"]["elapsed_sec"] for x in per_doc_rows]),
        "v6_elapsed_mean_sec": _mean_nonnull([x["v6_metrics"]["elapsed_sec"] for x in per_doc_rows]),
        f"{cand_tag}_elapsed_mean_sec": _mean_nonnull([x[f"{cand_tag}_metrics"]["elapsed_sec"] for x in per_doc_rows]),
        f"{cand_tag}_wins_zhuque_count": cand_wins_vs_v5,
        f"{cand_tag}_vs_v5_strict_pct_wins": strict_pct_wins,
        f"{cand_tag}_vs_v5_strict_pct_losses": strict_pct_losses,
        f"{cand_tag}_vs_v5_strict_pct_ties": strict_pct_ties,
        f"{cand_tag}_vs_v5_conf_tiebreak_wins": conf_tiebreak_wins,
        f"{cand_tag}_zero_pct_papers_count": cand_zero_papers,
        "qualitative_audit": {
            "v5": qual_v5,
            "v6": qual_v6,
            cand_tag: qual_cand,
        },
        "discipline_summary": disc_summary,
    }

    # Optional native Phase 4 regression & privacy payload merge (never lost on re-run!)
    phase4_data: dict[str, Any] | None = None
    p4_arg = str(getattr(args, "phase4_json", "") or "").strip()
    if p4_arg:
        p4_path = Path(p4_arg)
        if not p4_path.is_absolute():
            p4_path = PROJECT_ROOT / p4_path
        if p4_path.is_file():
            phase4_data = json.loads(p4_path.read_text(encoding="utf-8"))

    # Promotion hard gates (strictly beats V5 + fidelity + zero leakage)
    gates = {
        "gate_1_zhuque_mean_lt_v5_and_lt_4_33": (
            overall[f"zhuque_{cand_tag}_mean_pct"] < overall["zhuque_v5_mean_pct"]
            and overall[f"zhuque_{cand_tag}_mean_pct"] < 4.33
        ),
        "gate_2_zero_pct_papers_ge_8_of_9": cand_zero_papers >= 8,
        "gate_3_bge_ge_094": overall[f"{cand_tag}_bge_mean"] >= 0.94,
        "gate_4_nli_contra_le_0015": overall[f"{cand_tag}_nli_contra_mean"] <= 0.015,
        "gate_4b_nli_contra_le_0009": overall[f"{cand_tag}_nli_contra_mean"] <= 0.009,
        "gate_5_rigid_100_and_zero_typo": (
            overall[f"{cand_tag}_rigid_pass_rate"] >= 0.9999 and overall[f"{cand_tag}_typo_leaks_total"] == 0
        ),
        "gate_5b_zero_hallucinated_en_and_cjk_space": (
            qual_cand["hallucinated_en_paras"] == 0 and qual_cand["spurious_cjk_space_paras"] == 0
        ),
        "gate_6_zero_leakage_overlaps_0": leak_audit["overlaps"] == 0,
    }
    if phase4_data is not None:
        _, cur_code_sha = _get_current_pipeline_fingerprint()
        g7_ok, g7_reasons = verify_phase4_gate7(
            phase4_data,
            expected_arm_dir=cand_out_dir,
            expected_pipeline_code_sha256=cur_code_sha,
            cand_tag=cand_tag,
        )
        gates["gate_7_full_regression_tests_100pct"] = g7_ok
        overall["gate_7_failure_reasons"] = g7_reasons
        overall["phase4_verification"] = phase4_data
    gates["all_passed"] = all(gates.values())
    overall["promotion_gates"] = gates
    overall["nli_degradation_warning"] = compute_nli_degradation_warning(
        overall[f"{cand_tag}_nli_contra_mean"],
        overall["v5_nli_contra_mean"],
        nli_gt_005_count=qual_cand["nli_gt_005_count"],
        nli_contra_p95=qual_cand["nli_contra_p95"],
    )

    full_payload = {"overall": overall, "per_paper": per_doc_rows}
    (cand_rep_dir / f"{cand_tag}_blind_ab_full.json").write_text(
        json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sanitized = {
        "benchmark_id": f"{cand_tag}_blind_9paper_cross_discipline_ab_3arm",
        "overall": overall,
        "per_paper": [
            {
                "paper_slot": r["paper_slot"],
                "discipline": r["discipline"],
                "ai_style": r["ai_style"],
                "n_paras": r["n_paras"],
                "chars": r["chars"],
                "zhuque_ai_draft_pct": r["zhuque_ai_draft_pct"],
                "zhuque_v5_pct": r["zhuque_v5_pct"],
                "zhuque_v6_pct": r["zhuque_v6_pct"],
                f"zhuque_{cand_tag}_pct": r[f"zhuque_{cand_tag}_pct"],
                "v5_bge_mean": r["v5_metrics"]["bge_mean"],
                "v6_bge_mean": r["v6_metrics"]["bge_mean"],
                f"{cand_tag}_bge_mean": r[f"{cand_tag}_metrics"]["bge_mean"],
                "v5_nli_contra_mean": r["v5_metrics"]["nli_contra_mean"],
                "v6_nli_contra_mean": r["v6_metrics"]["nli_contra_mean"],
                f"{cand_tag}_nli_contra_mean": r[f"{cand_tag}_metrics"]["nli_contra_mean"],
                "v5_typo_leaks": r["v5_metrics"]["typo_leaks"],
                "v6_typo_leaks": r["v6_metrics"]["typo_leaks"],
                f"{cand_tag}_typo_leaks": r[f"{cand_tag}_metrics"]["typo_leaks"],
            }
            for r in per_doc_rows
        ],
    }
    (bench_dir / f"{cand_tag}_blind_9paper_ab_summary.json").write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    tag_upper = cand_tag.upper()
    v62_ref_note = ""
    v62_ov: dict[str, Any] | None = None
    v62_by_slot: dict[str, Any] = {}
    v62_ref_fp = PROJECT_ROOT / "reports" / "v62" / "v62_blind_ab_full.json"
    if cand_tag != "v62" and v62_ref_fp.is_file():
        try:
            v62_payload = json.loads(v62_ref_fp.read_text(encoding="utf-8"))
            v62_ov = v62_payload.get("overall") or {}
            v62_by_slot = {p["paper_slot"]: p for p in (v62_payload.get("per_paper") or [])}
            w62 = l62 = t62 = 0
            for r in per_doc_rows:
                p62 = (v62_by_slot.get(r["paper_slot"]) or {}).get("zhuque_v62_pct")
                pc = r.get(f"zhuque_{cand_tag}_pct")
                if p62 is not None and pc is not None:
                    if float(pc) < float(p62):
                        w62 += 1
                    elif float(pc) > float(p62):
                        l62 += 1
                    else:
                        t62 += 1
            v62_mean = v62_ov.get("zhuque_v62_mean_pct")
            if v62_mean is not None:
                delta_v62 = round(float(overall[f"zhuque_{cand_tag}_mean_pct"]) - float(v62_mean), 4)
                overall["v62_historical_comparison"] = {
                    "v62_zhuque_mean_pct": v62_mean,
                    "delta_vs_v62_pp": delta_v62,
                    "strict_pct_wins_vs_v62": w62,
                    "strict_pct_ties_vs_v62": t62,
                    "strict_pct_losses_vs_v62": l62,
                    "v62_bge_mean": v62_ov.get("v62_bge_mean"),
                    "v62_nli_contra_mean": v62_ov.get("v62_nli_contra_mean"),
                }
                v62_ref_note = (
                    f"- 对比 V6.2（历史参考均值 `{float(v62_mean):.2f}%`，BGE `{v62_ov.get('v62_bge_mean')}`，"
                    f"NLI `{v62_ov.get('v62_nli_contra_mean')}`）：{cand_label} 均值差 `{delta_v62:+.2f} pp`，"
                    f"逐篇严格胜/平/负 **{w62} 胜 / {t62} 平 / {l62} 负**"
                )
        except Exception:
            pass
    arm_fp_set = {
        (r["pipeline_gate_version"], r["pipeline_code_sha256"])
        for r in (v5_runs + v6_runs + cand_runs)
    }
    same_pipeline_all = (len(arm_fp_set) == 1) and all(bool(gv) and bool(sha) for gv, sha in arm_fp_set)
    pipeline_parity_note = (
        "三臂均在同一代码快照与同一门禁版本下生成（注：V5 臂使用 V5 Proxy，V6/候选臂使用 V6 Proxy）"
        if same_pipeline_all
        else "警告：V5/V6 复用历史旧管线缓存，与候选臂存在管线/门禁版本差异（请使用 `--unified-fair` 进行同管线公平对比）"
    )
    raw_gloss_notes = cand_leak_audit.get("val_raw_terminology_gloss_notes") or []
    leak_scope_note = (
        f"V6 训练/中间文件（{len(v6_leak_audit.get('checked_training_files') or {})} 个）blind {v6_leak_audit.get('blind_unique_para_hashes', 0)} 哈希/{v6_leak_audit.get('blind_unique_ngrams', 0):,} {v6_leak_audit.get('blind_ngram_len', 30)}字 n-gram 重叠=0、"
        f"val {v6_leak_audit.get('val_unique_para_hashes', 0)} 哈希精确重叠=0（`v6_synth_raw.jsonl` {v6_leak_audit.get('val_exact_skipped_val_split_rows', 0)} 条显式 `split=val` 除外）；"
        f"{cand_label} 全目录（{len(cand_leak_audit.get('checked_training_files') or {})} 个文件）相对 blind {cand_leak_audit.get('blind_unique_para_hashes', 0)} 哈希/{cand_leak_audit.get('blind_unique_ngrams', 0):,} n-gram 与 "
        f"val {cand_leak_audit.get('val_unique_para_hashes', 0)} 哈希/{cand_leak_audit.get('val_unique_ngrams', 0):,} n-gram 活跃训练集重叠=0"
        + (f"（废弃 raw 缓存有 {len(raw_gloss_notes)} 条短双语术语注记未进入活跃训练集）" if raw_gloss_notes else "")
    )
    has_v62_col = bool(v62_ov and v62_ov.get("zhuque_v62_mean_pct") is not None)
    v62_qual = ((v62_ov or {}).get("qualitative_audit") or {}).get("v62") or {}
    nli_warn = overall["nli_degradation_warning"]
    md_lines = [
        f"# Sinphony Paper {cand_label} vs V6 vs V5 封印 9 篇跨学科盲测三臂 A/B 报告",
        "",
        f"- 评测模式：`--engine {args.engine} --mode {args.mode} --local-backend llama_cpp`（{pipeline_parity_note}）",
        f"- 零泄漏硬审计：{leak_scope_note}",
        f"- 官方腾讯朱雀计费：本次新增 `{zq_usage.get('session_billed_tokens', 0):,}` tokens（API calls={zq_usage.get('session_api_calls', 0)}, cache hits={zq_usage.get('session_cache_hits', 0)}）；含缓存命中折合全量评估原始 tokens=`{zq_usage.get('session_total_evaluated_tokens', zq_usage.get('session_billed_tokens', 0)):,}`（其中缓存原计费 `{zq_usage.get('session_cached_original_tokens', 0):,}`）",
        f"- 对比 V5 逐篇严格胜/平/负（按朱雀 AIGC%）：**{strict_pct_wins} 胜 / {strict_pct_ties} 平 / {strict_pct_losses} 负**（平局中 {cand_label} 置信度更低 {conf_tiebreak_wins} 篇，合计胜+置信度优势={cand_wins_vs_v5}）",
        *([v62_ref_note] if v62_ref_note else []),
        "",
        "## 一、总体对比（9 篇封印跨学科盲测均值）",
        "",
        (
            f"| 指标 | AI 原稿 | Arm V5（V5 Q8_0 + V5 Proxy） | Arm V6（V6 Q8_0 + V6 Proxy） | 参考 V6.2（历史对照） | Arm {cand_label}（{cand_label} Q8_0 + V6 Proxy） |"
            if has_v62_col
            else f"| 指标 | AI 原稿 | Arm V5（V5 Q8_0 + V5 Proxy） | Arm V6（V6 Q8_0 + V6 Proxy） | Arm {cand_label}（{cand_label} Q8_0 + V6 Proxy） |"
        ),
        ("|---|---:|---:|---:|---:|---:|" if has_v62_col else "|---|---:|---:|---:|---:|"),
        (
            f"| **腾讯朱雀整篇 AIGC 率均值** | {overall['zhuque_ai_draft_mean_pct']:.2f}% | {overall['zhuque_v5_mean_pct']:.2f}% | {overall['zhuque_v6_mean_pct']:.2f}% | {float(v62_ov['zhuque_v62_mean_pct']):.2f}% | **{overall[f'zhuque_{cand_tag}_mean_pct']:.2f}%** |"
            if has_v62_col
            else f"| **腾讯朱雀整篇 AIGC 率均值** | {overall['zhuque_ai_draft_mean_pct']:.2f}% | {overall['zhuque_v5_mean_pct']:.2f}% | {overall['zhuque_v6_mean_pct']:.2f}% | **{overall[f'zhuque_{cand_tag}_mean_pct']:.2f}%** |"
        ),
        (
            f"| 腾讯朱雀平均降幅（pp） | — | -{overall['v5_mean_drop_pp']:.2f} pp | -{overall['v6_mean_drop_pp']:.2f} pp | -{float(v62_ov.get('v62_mean_drop_pp', 0.0)):.2f} pp | **-{overall[f'{cand_tag}_mean_drop_pp']:.2f} pp** |"
            if has_v62_col
            else f"| 腾讯朱雀平均降幅（pp） | — | -{overall['v5_mean_drop_pp']:.2f} pp | -{overall['v6_mean_drop_pp']:.2f} pp | **-{overall[f'{cand_tag}_mean_drop_pp']:.2f} pp** |"
        ),
        (
            f"| 腾讯朱雀 Softmax 置信度均值 | {overall['zhuque_ai_draft_mean_conf']:.4f} | {overall['zhuque_v5_mean_conf']:.4f} | {overall['zhuque_v6_mean_conf']:.4f} | {float(v62_ov.get('zhuque_v62_mean_conf', 0.0)):.4f} | **{overall[f'zhuque_{cand_tag}_mean_conf']:.4f}** |"
            if has_v62_col
            else f"| 腾讯朱雀 Softmax 置信度均值 | {overall['zhuque_ai_draft_mean_conf']:.4f} | {overall['zhuque_v5_mean_conf']:.4f} | {overall['zhuque_v6_mean_conf']:.4f} | **{overall[f'zhuque_{cand_tag}_mean_conf']:.4f}** |"
        ),
        (
            f"| 0.00% 达标篇数 | — | {v5_zero_papers} / 9 | {v6_zero_papers} / 9 | {int(v62_ov.get('v62_zero_pct_papers_count', 0))} / 9 | **{cand_zero_papers} / 9** |"
            if has_v62_col
            else f"| 0.00% 达标篇数 | — | {v5_zero_papers} / 9 | {v6_zero_papers} / 9 | **{cand_zero_papers} / 9** |"
        ),
        (
            f"| 改写覆盖段数 | — | {v5_rew_tot} / {total_paras_all} | {v6_rew_tot} / {total_paras_all} | {int(v62_ov.get('v62_rewritten_paras_total', 0))} / {total_paras_all} | **{cand_rew_tot} / {total_paras_all}** |"
            if has_v62_col
            else f"| 改写覆盖段数 | — | {v5_rew_tot} / {total_paras_all} | {v6_rew_tot} / {total_paras_all} | **{cand_rew_tot} / {total_paras_all}** |"
        ),
        (
            f"| BGE 语义保真度均值 | 1.0000 | {overall['v5_bge_mean']:.4f} | {overall['v6_bge_mean']:.4f} | {float(v62_ov.get('v62_bge_mean', 0.0)):.4f} | **{overall[f'{cand_tag}_bge_mean']:.4f}** |"
            if has_v62_col
            else f"| BGE 语义保真度均值 | 1.0000 | {overall['v5_bge_mean']:.4f} | {overall['v6_bge_mean']:.4f} | **{overall[f'{cand_tag}_bge_mean']:.4f}** |"
        ),
        (
            f"| NLI 双向矛盾度（篇均 / 段中位 / 最大） | 0.0000 | {overall['v5_nli_contra_mean']:.4f} / {qual_v5['nli_contra_median']:.4f} / {qual_v5['nli_contra_max']:.4f} | {overall['v6_nli_contra_mean']:.4f} / {qual_v6['nli_contra_median']:.4f} / {qual_v6['nli_contra_max']:.4f} | {float(v62_ov.get('v62_nli_contra_mean', 0.0)):.4f} / {float(v62_qual.get('nli_contra_median', 0.0)):.4f} / {float(v62_qual.get('nli_contra_max', 0.0)):.4f} | **{overall[f'{cand_tag}_nli_contra_mean']:.4f} / {qual_cand['nli_contra_median']:.4f} / {qual_cand['nli_contra_max']:.4f}** |"
            if has_v62_col
            else f"| NLI 双向矛盾度（篇均 / 段中位 / 最大） | 0.0000 | {overall['v5_nli_contra_mean']:.4f} / {qual_v5['nli_contra_median']:.4f} / {qual_v5['nli_contra_max']:.4f} | {overall['v6_nli_contra_mean']:.4f} / {qual_v6['nli_contra_median']:.4f} / {qual_v6['nli_contra_max']:.4f} | **{overall[f'{cand_tag}_nli_contra_mean']:.4f} / {qual_cand['nli_contra_median']:.4f} / {qual_cand['nli_contra_max']:.4f}** |"
        ),
        (
            f"| 刚性数据锁通过率 | — | {overall['v5_rigid_pass_rate']*100:.2f}% | {overall['v6_rigid_pass_rate']*100:.2f}% | {float(v62_ov.get('v62_rigid_pass_rate', 1.0))*100:.2f}% | **{overall[f'{cand_tag}_rigid_pass_rate']*100:.2f}%** |"
            if has_v62_col
            else f"| 刚性数据锁通过率 | — | {overall['v5_rigid_pass_rate']*100:.2f}% | {overall['v6_rigid_pass_rate']*100:.2f}% | **{overall[f'{cand_tag}_rigid_pass_rate']*100:.2f}%** |"
        ),
        (
            f"| 排版/半角标点泄露总数 | — | {overall['v5_typo_leaks_total']} | {overall['v6_typo_leaks_total']} | {int(v62_ov.get('v62_typo_leaks_total', 0))} | **{overall[f'{cand_tag}_typo_leaks_total']}** |"
            if has_v62_col
            else f"| 排版/半角标点泄露总数 | — | {overall['v5_typo_leaks_total']} | {overall['v6_typo_leaks_total']} | **{overall[f'{cand_tag}_typo_leaks_total']}** |"
        ),
        (
            f"| 自动定性扫描（新增幻觉英文段 / 标点多余空格段） | — | {qual_v5['hallucinated_en_paras']} / {qual_v5['spurious_cjk_space_paras']} | {qual_v6['hallucinated_en_paras']} / {qual_v6['spurious_cjk_space_paras']} | {v62_qual.get('hallucinated_en_paras', '—')} / {v62_qual.get('spurious_cjk_space_paras', '—')} | **{qual_cand['hallucinated_en_paras']} / {qual_cand['spurious_cjk_space_paras']}** |"
            if has_v62_col
            else f"| 自动定性扫描（新增幻觉英文段 / 标点多余空格段） | — | {qual_v5['hallucinated_en_paras']} / {qual_v5['spurious_cjk_space_paras']} | {qual_v6['hallucinated_en_paras']} / {qual_v6['spurious_cjk_space_paras']} | **{qual_cand['hallucinated_en_paras']} / {qual_cand['spurious_cjk_space_paras']}** |"
        ),
        (
            f"| 单篇平均耗时（秒） | — | {overall['v5_elapsed_mean_sec']:.1f}s | {overall['v6_elapsed_mean_sec']:.1f}s | {float(v62_ov.get('v62_elapsed_mean_sec', 0.0)):.1f}s | {overall[f'{cand_tag}_elapsed_mean_sec']:.1f}s |"
            if has_v62_col
            else f"| 单篇平均耗时（秒） | — | {overall['v5_elapsed_mean_sec']:.1f}s | {overall['v6_elapsed_mean_sec']:.1f}s | {overall[f'{cand_tag}_elapsed_mean_sec']:.1f}s |"
        ),
        "",
        "## 二、分学科对比",
        "",
        f"| 学科桶 | 篇数 | AI 原稿朱雀% | V5 朱雀% | V6 朱雀% | {cand_label} 朱雀% | V5 BGE | V6 BGE | {cand_label} BGE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for disc, d in disc_summary.items():
        md_lines.append(
            f"| `{disc}` | {d['n_papers']} | {d['zhuque_ai_draft_mean_pct']:.2f}% | "
            f"{d['zhuque_v5_mean_pct']:.2f}% | {d['zhuque_v6_mean_pct']:.2f}% | **{d[f'zhuque_{cand_tag}_mean_pct']:.2f}%** | "
            f"{d['v5_bge_mean']:.4f} | {d['v6_bge_mean']:.4f} | {d[f'{cand_tag}_bge_mean']:.4f} |"
        )
    md_lines += [
        "",
        "## 三、逐篇明细（脱敏编号）",
        "",
        (
            f"| 盲测槽位 | 学科 | AI 源风格 | 字数 | AI 原稿朱雀% | V5 朱雀% | V6 朱雀% | V6.2 参考% | {cand_label} 朱雀% | {cand_label} BGE |"
            if has_v62_col
            else f"| 盲测槽位 | 学科 | AI 源风格 | 字数 | AI 原稿朱雀% | V5 朱雀% | V6 朱雀% | {cand_label} 朱雀% | {cand_label} BGE |"
        ),
        ("|---|---|---|---:|---:|---:|---:|---:|---:|---:|" if has_v62_col else "|---|---|---|---:|---:|---:|---:|---:|---:|"),
    ]
    for r in per_doc_rows:
        if has_v62_col:
            p62 = (v62_by_slot.get(r["paper_slot"]) or {}).get("zhuque_v62_pct")
            p62_str = f"{float(p62):.2f}%" if p62 is not None else "—"
            md_lines.append(
                f"| {r['paper_slot']} | `{r['discipline']}` | `{r['ai_style']}` | {r['chars']} | "
                f"{r['zhuque_ai_draft_pct']:.2f}% | {r['zhuque_v5_pct']:.2f}% | {r['zhuque_v6_pct']:.2f}% | "
                f"{p62_str} | **{r[f'zhuque_{cand_tag}_pct']:.2f}%** | {r[f'{cand_tag}_metrics']['bge_mean']:.4f} |"
            )
        else:
            md_lines.append(
                f"| {r['paper_slot']} | `{r['discipline']}` | `{r['ai_style']}` | {r['chars']} | "
                f"{r['zhuque_ai_draft_pct']:.2f}% | {r['zhuque_v5_pct']:.2f}% | {r['zhuque_v6_pct']:.2f}% | "
                f"**{r[f'zhuque_{cand_tag}_pct']:.2f}%** | {r[f'{cand_tag}_metrics']['bge_mean']:.4f} |"
            )
    md_lines += [
        "",
        f"## 四、{cand_label} 晋级门禁判定",
        "",
        f"- Gate 1（外部朱雀均值严格反超 V5 且 < 4.33%）：`{gates['gate_1_zhuque_mean_lt_v5_and_lt_4_33']}`",
        f"- Gate 2（0.00% 达标篇数 ≥ 8/9）：`{gates['gate_2_zero_pct_papers_ge_8_of_9']}`（实际 {cand_zero_papers}/9）",
        f"- Gate 3（改写段 BGE 均值 ≥ 0.94）：`{gates['gate_3_bge_ge_094']}`",
        f"- Gate 4（改写段 NLI 双向矛盾 ≤ 0.015）：`{gates['gate_4_nli_contra_le_0015']}`",
        f"- Gate 4b（改写段 NLI 双向矛盾防崩溃硬门禁 ≤ 0.009）：`{gates['gate_4b_nli_contra_le_0009']}`（实际 {overall[f'{cand_tag}_nli_contra_mean']:.4f}）",
        f"- NLI 防退化警戒项（`<= max(V5×1.15, 0.0065) = {nli_warn['warning_threshold']:.4f}`；`nli_gt_005_count={nli_warn['nli_gt_005_count']}`，`p95={nli_warn['nli_contra_p95']:.4f}`）：`{'OK' if nli_warn['within_warning_threshold'] else 'WARN'}`（实际 {nli_warn['candidate_nli_mean']:.4f} vs V5 {nli_warn['v5_nli_mean']:.4f}）",
        f"- Gate 5（刚性数据锁 100% 且零排版泄露）：`{gates['gate_5_rigid_100_and_zero_typo']}`",
        f"- Gate 5b（零新增幻觉英文段且零标点多余空格段）：`{gates['gate_5b_zero_hallucinated_en_and_cjk_space']}`（EN={qual_cand['hallucinated_en_paras']}, space={qual_cand['spurious_cjk_space_paras']}）",
        f"- Gate 6（33/6/9 零泄漏 overlaps=0）：`{gates['gate_6_zero_leakage_overlaps_0']}`",
    ]
    if phase4_data is not None:
        md_lines += [
            f"- Gate 7（全量回归单测 + 隐私门禁）：`{gates['gate_7_full_regression_tests_100pct']}`",
            f"- **最终判定**：`{'PROMOTE_' + tag_upper if gates['all_passed'] else 'KEEP_V5_DEFAULT_REVIEW_' + tag_upper}`",
            "",
            "## 五、Phase 4 回归验证",
            "",
            f"- 全量单测：`{'PASS' if phase4_data.get('full_pytest_passed') else 'FAIL'}`（{phase4_data.get('pytest_passed_count', 0)} passed, {phase4_data.get('pytest_failed_count', 0)} failed）",
            f"- 隐私/密钥门禁：`{'PASS' if int(phase4_data.get('privacy_gate_violations', 1)) == 0 else 'FAIL'}`（{phase4_data.get('privacy_gate_source_files_scanned', 0)} 个源文件，{phase4_data.get('privacy_gate_violations', 0)} 违规）",
            "",
        ]
    else:
        md_lines += [
            f"- **评估门禁判定**：`{'PROMOTE_' + tag_upper + '_PENDING_PHASE4_REGRESSION' if gates['all_passed'] else 'KEEP_V5_DEFAULT_REVIEW_' + tag_upper}`",
            "",
        ]
    (cand_rep_dir / f"{cand_tag}_blind_ab_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\n=== STAGE 5 {cand_label} THREE-ARM BLIND A/B SUMMARY ===")
    print(json.dumps(overall, ensure_ascii=False, indent=2), flush=True)


def run_v61_three_arm_benchmark(
    args: argparse.Namespace,
    entries: list[dict[str, Any]],
    v6_leak_audit: dict[str, Any],
) -> None:
    """Backward-compatible wrapper for V6.1 three-arm benchmark."""
    run_candidate_three_arm_benchmark(
        args,
        entries,
        v6_leak_audit,
        cand_tag="v61",
        cand_label="V6.1",
        cand_gguf=args.v61_gguf,
        cand_proxy=args.v61_proxy,
        cand_lora=args.v61_lora,
        cand_data_dir=PROJECT_ROOT / args.v61_data_dir,
        cand_rep_dir=PROJECT_ROOT / args.v61_rep_dir,
    )


def _extract_zq_resp_tokens(sc: dict[str, Any]) -> int:
    raw = sc.get("raw_resp") if isinstance(sc, dict) else None
    if not isinstance(raw, dict):
        return 0
    for key in ("makers_models_usage", "usage"):
        u = raw.get(key)
        if isinstance(u, dict):
            tt = u.get("total_tokens")
            if isinstance(tt, int) and tt > 0:
                return tt
    return 0


def _summarize_unused_recent_zhuque_cache(
    cache_path: Path,
    active_keys: set[str],
    since_ts: float = 1797987600.0,  # 2026-12-22 17:00 local / PST baseline for V6.3.1+ runs
) -> dict[str, Any]:
    """List recent Zhuque cache entries not consumed by the active evaluated key set (for full cost auditability)."""
    if not cache_path.is_file():
        return {"count": 0, "tokens": 0, "entries": []}
    unused: list[dict[str, Any]] = []
    for raw_ln in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not raw_ln.strip():
            continue
        try:
            rec = json.loads(raw_ln)
        except Exception:
            continue
        ts = float(rec.get("ts") or 0.0)
        key = str(rec.get("key") or "")
        if ts < since_ts or not key or key in active_keys:
            continue
        resp = rec.get("response") or {}
        tok = 0
        for uk in ("makers_models_usage", "usage"):
            u = resp.get(uk)
            if isinstance(u, dict) and isinstance(u.get("total_tokens"), int) and u["total_tokens"] > 0:
                tok = int(u["total_tokens"])
                break
        unused.append(
            {
                "timestamp_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                "key_prefix": key[:10],
                "tokens": tok,
            }
        )
    return {
        "count": len(unused),
        "tokens": sum(x["tokens"] for x in unused),
        "entries": unused,
    }


def run_unified_fair_benchmark(
    args: argparse.Namespace,
    entries: list[dict[str, Any]],
    v6_leak_audit: dict[str, Any],
) -> None:
    """Run ALL selected arms through the EXACT SAME current pipeline snapshot with Gate 1–Gate 8 governance.

    Eliminates P1-1 pipeline/gate-version confounding cleanly without touching historical report archives.
    Supports `--zhuque-cache-only` for 0-paid-API verification and `--fact-audit-json` for Gate 8.
    """
    v6_dir = PROJECT_ROOT / "data" / "v6"
    bench_dir = PROJECT_ROOT / "docs" / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    gate_ver, code_sha = _get_current_pipeline_fingerprint()
    phase4_full_code_sha = _get_current_phase4_code_sha256()
    blind_docs = [
        json.loads(l)
        for l in (v6_dir / "v6_blind_test_docs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    val_fp = v6_dir / "v6_val_human.jsonl"
    val_rows = (
        [json.loads(l) for l in val_fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        if val_fp.exists()
        else []
    )
    manifest_val_hashes = _load_manifest_val_hashes(v6_dir)
    include_v64 = bool(getattr(args, "include_v64", False))
    include_v64_ckpt50 = bool(getattr(args, "include_v64_ckpt50", False))
    include_v65 = bool(getattr(args, "include_v65", False))
    include_v66 = bool(getattr(args, "include_v66", False))
    include_v7 = bool(getattr(args, "include_v7", False))

    explicit_primary = str(getattr(args, "primary_candidate", "") or "").strip()
    if explicit_primary:
        primary_tag = explicit_primary
    elif include_v7:
        primary_tag = "v7"
    elif include_v66:
        primary_tag = "v66"
    elif include_v65:
        primary_tag = "v65"
    elif include_v64_ckpt50 and not include_v64:
        primary_tag = "v64_ckpt50"
    elif include_v64:
        primary_tag = "v64"
    else:
        primary_tag = "v63"

    label_map = {
        "v5": "V5",
        "v5_v6p": "V5+V6P",
        "v6": "V6",
        "v62": "V6.2",
        "v63": "V6.3",
        "v64": "V6.4",
        "v64_ckpt50": "V6.4-ckpt50",
        "v65": "V6.5",
        "v66": "V6.6",
        "v7": "V7",
    }
    primary_label = label_map.get(primary_tag, primary_tag.upper())
    out_rep_override = str(getattr(args, "out_rep_dir", "") or "").strip()
    if out_rep_override:
        rep_dir = PROJECT_ROOT / out_rep_override
    elif include_v7:
        rep_dir = PROJECT_ROOT / args.v7_rep_dir
    elif include_v66:
        rep_dir = PROJECT_ROOT / args.v66_rep_dir
    elif include_v65:
        rep_dir = PROJECT_ROOT / args.v65_rep_dir
    elif include_v64 or include_v64_ckpt50:
        rep_dir = PROJECT_ROOT / args.v64_rep_dir
    else:
        rep_dir = PROJECT_ROOT / args.v63_rep_dir
    rep_dir.mkdir(parents=True, exist_ok=True)
    report_prefix = str(getattr(args, "report_prefix", "") or "").strip() or primary_tag

    cand_data_key = (
        "v7"
        if primary_tag == "v7"
        else (
            "v66"
            if primary_tag == "v66"
            else (
                "v65"
                if primary_tag == "v65"
                else ("v64" if primary_tag in ("v64", "v64_ckpt50") else ("v63" if primary_tag == "v63" else ("v62" if primary_tag == "v62" else "v64")))
            )
        )
    )
    primary_data_dir = PROJECT_ROOT / (
        args.v7_data_dir
        if cand_data_key == "v7"
        else (
            args.v66_data_dir
            if cand_data_key == "v66"
            else (
                args.v65_data_dir
                if cand_data_key == "v65"
                else (args.v64_data_dir if cand_data_key == "v64" else (args.v63_data_dir if cand_data_key == "v63" else args.v62_data_dir))
            )
        )
    )
    cand_leak_audit = verify_candidate_zero_blind_leakage(
        primary_data_dir,
        blind_docs,
        val_rows=val_rows,
        extra_val_hashes=manifest_val_hashes,
    )
    leak_audit: dict[str, Any] = {"v6_data": v6_leak_audit, f"{cand_data_key}_data": cand_leak_audit, "overlaps": 0}
    if cand_data_key != "v63" and (PROJECT_ROOT / args.v63_data_dir).is_dir():
        leak_audit["v63_data"] = verify_candidate_zero_blind_leakage(
            PROJECT_ROOT / args.v63_data_dir,
            blind_docs,
            val_rows=val_rows,
            extra_val_hashes=manifest_val_hashes,
        )

    arm_specs: list[dict[str, str]] = [
        {
            "tag": "v5",
            "label": "V5 (V5 Q8_0 + V5 Proxy)",
            "short": "V5",
            "gguf": args.v5_gguf,
            "proxy": args.v5_proxy,
            "lora": args.v5_lora,
            "legacy_dir": str(PROJECT_ROOT / "reports" / "v6" / f"blind_ab_{args.engine}_{args.mode}" / "arm_v5"),
        },
    ]
    if bool(getattr(args, "include_v5_v6proxy", False)):
        arm_specs.append(
            {
                "tag": "v5_v6p",
                "label": "V5+V6P (V5 Q8_0 + V6 Proxy)",
                "short": "V5+V6P",
                "gguf": args.v5_gguf,
                "proxy": args.v6_proxy,
                "lora": args.v5_lora,
                "legacy_dir": "",
            }
        )
    arm_specs += [
        {
            "tag": "v6",
            "label": "V6 (V6 Q8_0 + V6 Proxy)",
            "short": "V6",
            "gguf": args.v6_gguf,
            "proxy": args.v6_proxy,
            "lora": args.v6_lora,
            "legacy_dir": str(PROJECT_ROOT / "reports" / "v6" / f"blind_ab_{args.engine}_{args.mode}" / "arm_v6"),
        },
        {
            "tag": "v62",
            "label": "V6.2 (V6.2 Q8_0 + V6 Proxy)",
            "short": "V6.2",
            "gguf": args.v62_gguf,
            "proxy": args.v62_proxy,
            "lora": args.v62_lora,
            "legacy_dir": str(PROJECT_ROOT / "reports" / "v62" / f"blind_ab_{args.engine}_{args.mode}" / "arm_v62"),
        },
        {
            "tag": "v63",
            "label": "V6.3 (V6.3 Q8_0 + V6 Proxy)",
            "short": "V6.3",
            "gguf": args.v63_gguf,
            "proxy": args.v63_proxy,
            "lora": args.v63_lora,
            "legacy_dir": str(PROJECT_ROOT / "reports" / "v63" / f"blind_ab_{args.engine}_{args.mode}" / "arm_v63"),
        },
    ]
    if include_v64:
        arm_specs.append(
            {
                "tag": "v64",
                "label": "V6.4 (V6.4 Q8_0 + V6 Proxy)",
                "short": "V6.4",
                "gguf": args.v64_gguf,
                "proxy": args.v64_proxy,
                "lora": args.v64_lora,
                "legacy_dir": "",
            }
        )
    if include_v64_ckpt50:
        arm_specs.append(
            {
                "tag": "v64_ckpt50",
                "label": "V6.4-ckpt50 (V6.4 ckpt-50 Q8_0 + V6 Proxy)",
                "short": "V6.4-ckpt50",
                "gguf": args.v64_ckpt50_gguf,
                "proxy": args.v64_ckpt50_proxy,
                "lora": args.v64_ckpt50_lora,
                "legacy_dir": "",
            }
        )
    if include_v65:
        arm_specs.append(
            {
                "tag": "v65",
                "label": "V6.5 (V6.5 Q8_0 + V6 Proxy)",
                "short": "V6.5",
                "gguf": args.v65_gguf,
                "proxy": args.v65_proxy,
                "lora": args.v65_lora,
                "legacy_dir": "",
            }
        )
    if include_v66:
        arm_specs.append(
            {
                "tag": "v66",
                "label": "V6.6 (V6.6 Q8_0 + V6 Proxy)",
                "short": "V6.6",
                "gguf": args.v66_gguf,
                "proxy": args.v66_proxy,
                "lora": args.v66_lora,
                "legacy_dir": "",
            }
        )
    if include_v7:
        arm_specs.append(
            {
                "tag": "v7",
                "label": "V7 (V7 Q8_0 + V6 Proxy)",
                "short": "V7",
                "gguf": args.v7_gguf,
                "proxy": args.v7_proxy,
                "lora": args.v7_lora,
                "legacy_dir": "",
            }
        )
    arms_filter_raw = str(getattr(args, "arms", "") or "").strip()
    if arms_filter_raw:
        allowed_tags = [x.strip() for x in re.split(r"[\s,]+", arms_filter_raw) if x.strip()]
        arm_specs = [s for s in arm_specs if s["tag"] in allowed_tags]
        if not arm_specs:
            raise ValueError(f"--arms filter matched no configured arms: {arms_filter_raw!r}")
    if primary_tag not in {s["tag"] for s in arm_specs}:
        primary_tag = arm_specs[-1]["tag"]
        primary_label = label_map.get(primary_tag, primary_tag.upper())

    unified_root = rep_dir / f"blind_ab_unified_{args.engine}_{args.mode}"
    arm_runs: dict[str, list[dict[str, Any]]] = {}
    arm_dirs: dict[str, Path] = {}
    for spec in arm_specs:
        tag = spec["tag"]
        out_dir = unified_root / f"arm_{tag}"
        arm_dirs[tag] = out_dir
        runs: list[dict[str, Any]] = []
        print(
            f"[Unified Fair] Running Arm {spec['short']} (gate={gate_ver}, sha={code_sha[:12]}) across {len(entries)} papers...",
            flush=True,
        )
        for idx, entry in enumerate(entries, start=1):
            print(f"  -> [Unified {spec['short']}] {idx}/{len(entries)} {entry['doc_id']}", flush=True)
            runs.append(
                run_arm_on_doc(
                    arm_name=tag,
                    entry=entry,
                    out_dir=out_dir,
                    gguf_path=spec["gguf"],
                    proxy_dir=spec["proxy"],
                    local_lora=spec["lora"],
                    engine=args.engine,
                    mode=args.mode,
                    use_fact_check=args.with_fact_check,
                    strict_pipeline_cache=True,
                    pipeline_gate_version=gate_ver,
                    pipeline_code_sha256=code_sha,
                )
            )
        arm_runs[tag] = runs

    cache_only = bool(getattr(args, "zhuque_cache_only", False))
    zq = ZhuqueClient(
        max_tokens_budget=int(args.zhuque_budget),
        min_interval_sec=0.25,
        cache_only=cache_only,
    )

    def _pct(res: dict[str, Any]) -> float | None:
        return float(res["metrics"]["ai_pct"]) if res.get("ok") else None

    def _conf(res: dict[str, Any]) -> float | None:
        return float(res["metrics"]["confidence"]) if res.get("ok") else None

    def _mean_nonnull(vals: list[float | None]) -> float | None:
        xs = [float(v) for v in vals if v is not None]
        return round(statistics.mean(xs), 4) if xs else None

    per_doc_rows: list[dict[str, Any]] = []
    uncached_items: list[dict[str, Any]] = []
    zhuque_stop_reason = ""
    active_zq_keys: set[str] = set()
    ai_draft_zq_tokens = 0
    per_arm_zq_tokens: dict[str, int] = {s["tag"]: 0 for s in arm_specs}
    for idx, entry in enumerate(entries, start=1):
        sc_ai = score_whole_doc_with_zhuque(entry["ai_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
        if sc_ai.get("ok"):
            clean_ai = "\n".join(p.strip() for p in entry["ai_paras"] if p and p.strip())
            active_zq_keys.add(_zq_cache_key(clean_ai, True, zq.endpoint))
            ai_draft_zq_tokens += _extract_zq_resp_tokens(sc_ai)
        if (not cache_only) and (not sc_ai.get("ok")) and sc_ai.get("status") in ("quota_exceeded", "missing_key", "local_budget_exceeded"):
            if not zhuque_stop_reason:
                zhuque_stop_reason = str(sc_ai.get("status"))
            zq.cache_only = True
        row: dict[str, Any] = {
            "paper_slot": f"blind_{idx:02d}",
            "doc_id": entry["doc_id"],
            "discipline": entry["discipline"],
            "ai_style": entry["style"],
            "n_paras": entry["n_paras"],
            "chars": entry["total_chars"],
            "zhuque_ai_draft_pct": _pct(sc_ai),
            "zhuque_ai_draft_conf": _conf(sc_ai),
        }
        for spec in arm_specs:
            tag = spec["tag"]
            r = arm_runs[tag][idx - 1]
            sc = score_whole_doc_with_zhuque(r["out_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
            if sc.get("ok"):
                clean_out = "\n".join(p.strip() for p in r["out_paras"] if p and p.strip())
                active_zq_keys.add(_zq_cache_key(clean_out, True, zq.endpoint))
                per_arm_zq_tokens[tag] += _extract_zq_resp_tokens(sc)
            if (not cache_only) and (not sc.get("ok")) and sc.get("status") in ("quota_exceeded", "missing_key", "local_budget_exceeded"):
                if not zhuque_stop_reason:
                    zhuque_stop_reason = str(sc.get("status"))
                    print(f"  [Zhuque Fail-Fast] Stopped live API calls on {row['paper_slot']} ({tag}): {zhuque_stop_reason}; switching remaining docs to cache-only.", flush=True)
                zq.cache_only = True
            pct_v, conf_v = _pct(sc), _conf(sc)
            row[f"zhuque_{tag}_pct"] = pct_v
            row[f"zhuque_{tag}_conf"] = conf_v
            row[f"{tag}_metrics"] = {k: v for k, v in r.items() if k not in ("out_paras", "out_docx")}
            # Check exact output parity against legacy historical arm output if available
            legacy_same = None
            if spec["legacy_dir"]:
                leg_docx = Path(spec["legacy_dir"]) / f"{entry['doc_id']}_{tag}.docx"
                if leg_docx.is_file():
                    leg_paras = extract_docx_body_paras(leg_docx)
                    legacy_same = (leg_paras == r["out_paras"])
            row[f"{tag}_same_as_legacy_output"] = legacy_same
            if pct_v is None:
                merged_chars = sum(len(p) for p in r["out_paras"])
                uncached_items.append(
                    {
                        "paper_slot": row["paper_slot"],
                        "arm": tag,
                        "chars": merged_chars,
                        "est_zhuque_tokens": max(1, int(merged_chars * 1.35) + 16),
                    }
                )
        per_doc_rows.append(row)

    zq_usage = zq.usage_summary()
    arms_zq_tokens_total = sum(per_arm_zq_tokens.values())
    unused_recent_zq = _summarize_unused_recent_zhuque_cache(zq.cache_path, active_zq_keys)
    zq_active_accounting: dict[str, Any] = {
        "evaluated_ai_docs": len(per_doc_rows),
        "evaluated_arm_docs": len(per_doc_rows) * len(arm_specs),
        "active_cache_keys_scored": len(active_zq_keys),
        "ai_draft_tokens": ai_draft_zq_tokens,
        "per_arm_tokens": per_arm_zq_tokens,
        "arms_total_tokens": arms_zq_tokens_total,
        "all_active_keys_total_tokens": ai_draft_zq_tokens + arms_zq_tokens_total,
        "recent_unused_cache_entries_since_2026_12_22_1700": unused_recent_zq,
    }

    fact_audit_data: dict[str, Any] | None = None
    fa_arg = str(getattr(args, "fact_audit_json", "") or "").strip()
    if fa_arg:
        fa_path = Path(fa_arg)
        if not fa_path.is_absolute():
            fa_path = PROJECT_ROOT / fa_path
        if fa_path.is_file():
            fact_audit_data = json.loads(fa_path.read_text(encoding="utf-8"))

    gate8_policy = str(getattr(args, "gate8_policy", "online_strict") or "online_strict").strip().lower()
    if gate8_policy == "local_relative":
        g8_min_f_ok, g8_min_clean = 0.95, 0.92
    else:
        gate8_policy = "online_strict"
        g8_min_f_ok, g8_min_clean = 0.97, 0.95

    total_paras_all = sum(int(x["n_paras"]) for x in per_doc_rows)
    arm_summary: dict[str, dict[str, Any]] = {}
    for spec in arm_specs:
        tag = spec["tag"]
        qual = audit_arm_qualitative(arm_dirs[tag])
        pre_gate = audit_arm_pre_gate_stage_cache(arm_dirs[tag])
        qa_sha, qa_cnt = _compute_arm_qa_manifest_sha256(arm_dirs[tag])
        zq_pcts = [x[f"zhuque_{tag}_pct"] for x in per_doc_rows]
        zq_confs = [x[f"zhuque_{tag}_conf"] for x in per_doc_rows]
        zq_scored = sum(1 for v in zq_pcts if v is not None)
        nli_mean = _mean_nonnull([x[f"{tag}_metrics"]["nli_contra_mean"] for x in per_doc_rows])
        all_nli_mean = _mean_nonnull([x[f"{tag}_metrics"].get("all_para_nli_contra_mean") for x in per_doc_rows])
        rew_nli_sum_tot = sum(float(x[f"{tag}_metrics"].get("rewritten_nli_sum", 0.0) or 0.0) for x in per_doc_rows)
        rew_nli_cnt_tot = sum(int(x[f"{tag}_metrics"].get("rewritten_nli_count", 0) or 0) for x in per_doc_rows)
        nli_rew_micro = round(rew_nli_sum_tot / rew_nli_cnt_tot, 4) if rew_nli_cnt_tot > 0 else nli_mean
        arm_summary[tag] = {
            "label": spec["label"],
            "short": spec["short"],
            "gguf": Path(spec["gguf"]).name,
            "proxy_dir": _normalize_rel_path(spec["proxy"]),
            "pipeline_gate_version": gate_ver,
            "pipeline_code_sha256": code_sha,
            "arm_qa_count": qa_cnt,
            "arm_qa_sha256": qa_sha,
            "zhuque_scored_papers": zq_scored,
            "zhuque_mean_pct": _mean_nonnull(zq_pcts) if zq_scored == len(per_doc_rows) else None,
            "zhuque_scored_subset_mean_pct": _mean_nonnull(zq_pcts),
            "zhuque_mean_conf": _mean_nonnull(zq_confs) if zq_scored == len(per_doc_rows) else None,
            "zhuque_zero_pct_papers": sum(1 for v in zq_pcts if v is not None and abs(float(v)) < 1e-6),
            "zhuque_active_tokens": per_arm_zq_tokens[tag],
            "rewritten_paras_total": sum(int(x[f"{tag}_metrics"]["rewritten_paras"]) for x in per_doc_rows),
            "high_risk_para_total": sum(int(x[f"{tag}_metrics"]["high_risk_para_count"]) for x in per_doc_rows),
            "high_risk_kept_original_total": sum(int(x[f"{tag}_metrics"]["high_risk_kept_original_count"]) for x in per_doc_rows),
            "bge_mean": _mean_nonnull([x[f"{tag}_metrics"]["bge_mean"] for x in per_doc_rows]),
            "all_para_bge_mean": _mean_nonnull([x[f"{tag}_metrics"].get("all_para_bge_mean") for x in per_doc_rows]),
            "nli_contra_mean": nli_mean,
            "nli_contra_rew_micro_mean": nli_rew_micro,
            "all_para_nli_contra_mean": all_nli_mean,
            "rigid_pass_rate": _mean_nonnull([x[f"{tag}_metrics"]["rigid_pass_rate"] for x in per_doc_rows]),
            "typo_leaks_total": sum(int(x[f"{tag}_metrics"]["typo_leaks"]) for x in per_doc_rows),
            "elapsed_mean_sec": _mean_nonnull([x[f"{tag}_metrics"]["elapsed_sec"] for x in per_doc_rows]),
            "proxy_orig_mean": _mean_nonnull([x[f"{tag}_metrics"]["proxy_orig_mean"] for x in per_doc_rows]),
            "proxy_final_mean": _mean_nonnull([x[f"{tag}_metrics"]["proxy_final_mean"] for x in per_doc_rows]),
            "same_as_legacy_count": sum(1 for x in per_doc_rows if x.get(f"{tag}_same_as_legacy_output") is True),
            "qualitative_audit": qual,
            "pre_gate_audit": pre_gate,
        }
        if fact_audit_data is not None:
            g8_arm_ok, g8_arm_reasons, g8_arm_summary = verify_fact_audit_gate8(
                fact_audit_data,
                cand_tag=tag,
                expected_arm_dir=arm_dirs[tag],
                min_factual_ok_rate=g8_min_f_ok,
                min_fully_clean_rate=g8_min_clean,
                require_independent_auditor=bool(args.with_fact_check),
            )
            if g8_arm_summary:
                arm_summary[tag]["fact_fidelity_audit"] = {
                    **g8_arm_summary,
                    "gate_8_policy": gate8_policy,
                    "gate_8_min_factual_ok_rate": g8_min_f_ok,
                    "gate_8_min_fully_clean_rate": g8_min_clean,
                    "gate_8_passed": g8_arm_ok,
                    "gate_8_failure_reasons": g8_arm_reasons,
                }
    v5_nli_base = float((arm_summary.get("v5") or {}).get("nli_contra_mean") or 0.0)
    for spec in arm_specs:
        tag = spec["tag"]
        q_arm = arm_summary[tag]["qualitative_audit"]
        arm_summary[tag]["nli_degradation_warning_vs_v5"] = compute_nli_degradation_warning(
            float(arm_summary[tag]["nli_contra_mean"] or 0.0),
            v5_nli_base,
            nli_gt_005_count=int(q_arm["nli_gt_005_count"]),
            nli_contra_p95=float(q_arm["nli_contra_p95"]),
        )

    def _strict_wlt(tag_a: str, tag_b: str) -> dict[str, int]:
        w = l = t = ctb = pairs = 0
        for x in per_doc_rows:
            pa, pb = x.get(f"zhuque_{tag_a}_pct"), x.get(f"zhuque_{tag_b}_pct")
            if pa is None or pb is None:
                continue
            pairs += 1
            if float(pa) < float(pb):
                w += 1
            elif float(pa) > float(pb):
                l += 1
            else:
                t += 1
                if _safe_conf(x.get(f"zhuque_{tag_a}_conf")) < _safe_conf(x.get(f"zhuque_{tag_b}_conf")):
                    ctb += 1
        return {"scored_pairs": pairs, "wins": w, "ties": t, "losses": l, "conf_tiebreak_wins": ctb}

    phase4_data: dict[str, Any] | None = None
    phase4_arm_tag = ""
    g7_ok: bool | None = None
    g7_reasons: list[str] = []
    p4_arg = str(getattr(args, "phase4_json", "") or "").strip()
    if p4_arg:
        p4_path = Path(p4_arg)
        if not p4_path.is_absolute():
            p4_path = PROJECT_ROOT / p4_path
        if p4_path.is_file():
            phase4_data = json.loads(p4_path.read_text(encoding="utf-8"))
            phase4_arm_tag = str(phase4_data.get("cand_tag") or primary_tag)
            g7_ok, g7_reasons = verify_phase4_gate7(
                phase4_data,
                expected_arm_dir=arm_dirs[primary_tag],
                expected_pipeline_code_sha256=code_sha,
                expected_code_sha256=phase4_full_code_sha,
                cand_tag=primary_tag,
            )

    # Compute formal Gate 1–Gate 8 + verdict for every non-V5 candidate arm
    per_arm_promotion_gates: dict[str, dict[str, Any]] = {}
    for spec in arm_specs:
        tag = spec["tag"]
        if tag == "v5":
            continue
        arm_g7_ok: bool | None = None
        arm_g7_reasons: list[str] = []
        if phase4_data is not None and phase4_arm_tag == tag:
            arm_g7_ok, arm_g7_reasons = verify_phase4_gate7(
                phase4_data,
                expected_arm_dir=arm_dirs[tag],
                expected_pipeline_code_sha256=code_sha,
                expected_code_sha256=phase4_full_code_sha,
                cand_tag=tag,
            )
        elif phase4_data is not None:
            arm_g7_ok = False
            arm_g7_reasons = [f"phase4_json_verified_different_arm:{phase4_arm_tag}"]

        arm_g8_ok: bool | None = None
        arm_g8_reasons: list[str] = []
        if fact_audit_data is not None:
            arm_g8_ok, arm_g8_reasons, _ = verify_fact_audit_gate8(
                fact_audit_data,
                cand_tag=tag,
                expected_arm_dir=arm_dirs[tag],
                min_factual_ok_rate=g8_min_f_ok,
                min_fully_clean_rate=g8_min_clean,
                require_independent_auditor=bool(args.with_fact_check),
            )
        per_arm_promotion_gates[tag] = evaluate_unified_promotion_gates(
            cand_tag=tag,
            arm_summary=arm_summary,
            leak_overlaps=int(leak_audit.get("overlaps", 0)),
            g7_ok=arm_g7_ok,
            g7_reasons=arm_g7_reasons,
            g8_ok=arm_g8_ok,
            g8_reasons=arm_g8_reasons,
            n_papers=len(per_doc_rows),
        )

    primary_gates = per_arm_promotion_gates.get(primary_tag) or evaluate_unified_promotion_gates(
        cand_tag=primary_tag,
        arm_summary=arm_summary,
        leak_overlaps=int(leak_audit.get("overlaps", 0)),
        g7_ok=g7_ok,
        g7_reasons=g7_reasons,
        g8_ok=None,
        n_papers=len(per_doc_rows),
    )
    promote_eligible_arms = [t for t, g in per_arm_promotion_gates.items() if g.get("all_passed") is True]

    present_tags = {s["tag"] for s in arm_specs}
    pairwise_block: dict[str, Any] = {}
    for a, b in [
        ("v7", "v5"),
        ("v7", "v5_v6p"),
        ("v5_v6p", "v5"),
        ("v66", "v5"),
        ("v66", "v65"),
        ("v66", "v64_ckpt50"),
        ("v65", "v5"),
        ("v65", "v64_ckpt50"),
        ("v65", "v62"),
        ("v63", "v5"),
        ("v63", "v62"),
        ("v64", "v5"),
        ("v64", "v62"),
        ("v64", "v63"),
        ("v64_ckpt50", "v5"),
        ("v64_ckpt50", "v62"),
        ("v64_ckpt50", "v6"),
        ("v64_ckpt50", "v64"),
        ("v62", "v5"),
        ("v6", "v5"),
    ]:
        if a in present_tags and b in present_tags:
            pairwise_block[f"pairwise_{a}_vs_{b}"] = _strict_wlt(a, b)

    overall: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_mode": "unified_fair_same_pipeline",
        "primary_candidate": primary_tag,
        "engine": args.engine,
        "mode": args.mode,
        "with_fact_check": bool(args.with_fact_check),
        "gate8_policy": gate8_policy,
        "gate8_thresholds": {"min_factual_ok_rate": g8_min_f_ok, "min_fully_clean_rate": g8_min_clean},
        "pipeline_gate_version": gate_ver,
        "pipeline_code_sha256": code_sha,
        "phase4_full_code_sha256": phase4_full_code_sha,
        "n_blind_papers": len(per_doc_rows),
        "total_paras_all": total_paras_all,
        "zhuque_cache_only": cache_only,
        "zhuque_stop_reason": zhuque_stop_reason,
        "zhuque_usage": zq_usage,
        "zhuque_active_key_accounting": zq_active_accounting,
        "zhuque_uncached_count": len(uncached_items),
        "zhuque_uncached_est_tokens": sum(x["est_zhuque_tokens"] for x in uncached_items),
        "zhuque_uncached_items": uncached_items,
        "zhuque_ai_draft_mean_pct": _mean_nonnull([x["zhuque_ai_draft_pct"] for x in per_doc_rows]),
        "zhuque_ai_draft_mean_conf": _mean_nonnull([x["zhuque_ai_draft_conf"] for x in per_doc_rows]),
        "zero_leakage_audit": leak_audit,
        "arms": arm_summary,
        **pairwise_block,
        "promotion_gates": primary_gates,
        "per_arm_promotion_gates": per_arm_promotion_gates,
        "verdict": primary_gates["verdict"],
        "promote_eligible_arms": promote_eligible_arms,
        "any_arm_promote_eligible": len(promote_eligible_arms) > 0,
        "gate_7_verified": g7_ok,
        "gate_7_failure_reasons": g7_reasons,
        "gate_8_verified": primary_gates["gate_8_fact_fidelity_verified"],
        "gate_8_failure_reasons": primary_gates["gate_8_failure_reasons"],
    }
    if phase4_data is not None:
        overall["phase4_verification"] = phase4_data
    if fact_audit_data is not None:
        overall["fact_audit_provenance"] = {
            "schema_version": fact_audit_data.get("schema_version"),
            "timestamp_utc": fact_audit_data.get("timestamp_utc"),
            "active_cache_tokens_total": fact_audit_data.get("active_cache_tokens_total"),
            "session_deepseek_usage": fact_audit_data.get("session_deepseek_usage"),
            "provenance": fact_audit_data.get("provenance"),
            "set_definitions": fact_audit_data.get("set_definitions"),
        }

    (rep_dir / f"{report_prefix}_unified_fair_full.json").write_text(
        json.dumps({"overall": overall, "per_paper": per_doc_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    sanitized = {
        "benchmark_id": f"{report_prefix}_unified_fair_9paper_ab",
        "overall": overall,
        "per_paper": [
            {
                "paper_slot": r["paper_slot"],
                "discipline": r["discipline"],
                "ai_style": r["ai_style"],
                "n_paras": r["n_paras"],
                "chars": r["chars"],
                "zhuque_ai_draft_pct": r["zhuque_ai_draft_pct"],
                **{f"zhuque_{s['tag']}_pct": r[f"zhuque_{s['tag']}_pct"] for s in arm_specs},
                **{f"{s['tag']}_bge_mean": r[f"{s['tag']}_metrics"]["bge_mean"] for s in arm_specs},
                **{f"{s['tag']}_nli_contra_mean": r[f"{s['tag']}_metrics"]["nli_contra_mean"] for s in arm_specs},
            }
            for r in per_doc_rows
        ],
    }
    (bench_dir / f"{report_prefix}_unified_fair_ab_summary.json").write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    def _fmt_pct(v: float | None) -> str:
        return f"{v:.2f}%" if v is not None else "未缓存(0 API)"

    raw_notes = cand_leak_audit.get("val_raw_terminology_gloss_notes") or []
    v6_gloss_rows = int(v6_leak_audit.get("val_terminology_gloss_active_rows", 0) or 0)
    v6_gloss_files = v6_leak_audit.get("val_terminology_gloss_active_files") or []
    header_cols = " | ".join(s["label"] for s in arm_specs)
    sep_cols = " | ".join("---:" for _ in arm_specs)
    arm_title_str = " vs ".join(s["short"] for s in arm_specs)
    v6p_arms_str = " / ".join(s["short"] for s in arm_specs if s["tag"] != "v5")
    md_lines = [
        f"# Sinphony Paper 同管线公平盲测对照报告（{arm_title_str}）",
        "",
        f"- 评测模式：`--engine {args.engine} --mode {args.mode} --local-backend llama_cpp --unified-fair`（主候选：`{primary_label}`）",
        f"- **管线一致性指纹（P1-1 消除混杂）**：全部 {len(arm_specs)} 个对比臂均在同一代码快照运行——`pipeline_gate_version={gate_ver}`，`pipeline_code_sha256={code_sha}`",
        f"- **Proxy 混杂透明披露**：`V5` 臂使用原生 `V5 Proxy`；`{v6p_arms_str}` 统一使用 `V6 Proxy`。",
        f"- **数据防泄漏审计（按版本与字段显式分列覆盖范围）**："
        f"`data/v6`（{len(v6_leak_audit['checked_training_files'])} 文件）blind {v6_leak_audit['blind_unique_para_hashes']} 哈希/{v6_leak_audit['blind_unique_ngrams']:,} 30字 n-gram = `0`、"
        f"val {v6_leak_audit['val_unique_para_hashes']} 精确哈希 = `0`（跳过 `v6_synth_raw.jsonl` 显式 `split=val` {v6_leak_audit.get('val_exact_skipped_val_split_rows', 0)} 行）、"
        f"val chunk 30字 n-gram（覆盖 {v6_leak_audit.get('val_chunk_count', 0)} chunk / {v6_leak_audit.get('val_chunk_unique_ngrams', 0):,} n-gram，不含 manifest 其余非 chunk 全文段）非术语正文重叠 = `0`"
        + (f"（另显式披露历史共享双语术语注记碰撞：{v6_gloss_rows} 行 / {len(v6_gloss_files)} 活跃文件，均为短术语“循环神经网络（RNN）”窗口）" if v6_gloss_rows else "")
        + f"；`{primary_data_dir.relative_to(PROJECT_ROOT).as_posix()}`（{len(cand_leak_audit['checked_training_files'])} 文件）活跃训练集 blind + val（{cand_leak_audit['val_unique_para_hashes']} 精确哈希 + {cand_leak_audit['val_unique_ngrams']:,} val chunk 30字 n-gram）重叠 = `0`"
        + (f"（废弃 `{cand_data_key}_synth_raw.jsonl` 有 {len(raw_notes)} 条未入训短术语注记碰撞）" if raw_notes else "")
        + "。",
        f"- **腾讯朱雀精确账目（按激活缓存键复算）**：`cache_only={cache_only}`"
        + (f"（熔断原因：`{zhuque_stop_reason}`）" if zhuque_stop_reason else "")
        + f"；本轮评测 `{zq_active_accounting['evaluated_arm_docs']}` 臂篇 + `{zq_active_accounting['evaluated_ai_docs']}` 篇 AI 原稿 = `{zq_active_accounting['active_cache_keys_scored']}` 个激活缓存键，"
        f"合计原计费 `{zq_active_accounting['all_active_keys_total_tokens']:,}` tokens（AI 原稿 `{ai_draft_zq_tokens:,}` + {len(arm_specs)} 臂 `{arms_zq_tokens_total:,}`）；"
        f"本次会话新增 API calls=`{zq_usage.get('session_api_calls', 0)}` / `{zq_usage.get('session_billed_tokens', 0):,}` tokens，"
        f"缓存命中 `{zq_usage.get('session_cache_hits', 0)}` 次；未命中缓存臂篇=`{len(uncached_items)}`。"
        + (
            f"另盘存自 2026-12-22 17:00 以来未用于当前激活键的历史探测/旧版付费条目 `{unused_recent_zq['count']}` 条（合计 `{unused_recent_zq['tokens']:,}` tokens）。"
            if unused_recent_zq["count"] > 0
            else ""
        ),
    ]
    if fact_audit_data is not None:
        fa_prov = fact_audit_data.get("provenance") or {}
        fa_ta = fact_audit_data.get("token_accounting") or {}
        fa_su = fact_audit_data.get("session_deepseek_usage") or {}
        fa_active = int(fact_audit_data.get("active_cache_tokens_total", 0) or 0)
        fa_new_calls = int(fa_ta.get("session_api_calls", fa_su.get("session_api_calls", 0)) or 0)
        fa_hits = int(fa_ta.get("session_cache_hits", fa_su.get("session_cache_hits", 0)) or 0)
        fa_new_tok = int(fa_ta.get("session_billed_tokens", fa_su.get("session_total_tokens", 0)) or 0)
        fa_cached_orig = int(fa_ta.get("cached_original_tokens", max(0, fa_active - fa_new_tok)) or 0)
        md_lines.append(
            f"- **DeepSeek LLM 事实审计（版本化 `scripts/33_audit_fact_fidelity.py`）**："
            f"`schema={fact_audit_data.get('schema_version')}`，`mode={fa_prov.get('auditor_mode', 'same_critic')}`，"
            f"`model={fa_prov.get('model', 'deepseek-chat')}`，`independent_auditor={bool(fa_prov.get('independent_auditor', False))}`；"
            f"激活缓存原计费合计 `{fa_active:,}` tokens（本次会话新增 `{fa_new_calls}` calls / `{fa_new_tok:,}` tokens + "
            f"`{fa_hits}` 次缓存命中 / 历史原计费 `{fa_cached_orig:,}` tokens；"
            f"`rewritten_total == fully_clean + tone_only + fact_fail`，`severe_colloquial` 可与 `fact_fail/tone_only` 重叠但与 `fully_clean` 零交集）。"
        )
    md_lines += [
        "",
        "## 一、同管线公平总体对比（9 篇封印跨学科盲测）",
        "",
        f"| 指标 | {header_cols} |",
        f"|---| {sep_cols} |",
        "| **改写覆盖段数 / 121** | " + " | ".join(f"{arm_summary[s['tag']]['rewritten_paras_total']} / {total_paras_all}" for s in arm_specs) + " |",
        "| 高风险段原样保留数（kept_original） | " + " | ".join(str(arm_summary[s["tag"]]["high_risk_kept_original_total"]) for s in arm_specs) + " |",
        "| **BGE 语义保真度（改写段 / 全段均值）** | " + " | ".join(
            f"{arm_summary[s['tag']]['bge_mean']:.4f} / {(arm_summary[s['tag']].get('all_para_bge_mean') or arm_summary[s['tag']]['bge_mean']):.4f}"
            for s in arm_specs
        ) + " |",
        "| **NLI 双向矛盾（改写段篇均[门禁口径] / 改写段微均 / 全段篇均）** | " + " | ".join(
            f"{arm_summary[s['tag']]['nli_contra_mean']:.4f} / {(arm_summary[s['tag']].get('nli_contra_rew_micro_mean') or arm_summary[s['tag']]['nli_contra_mean']):.4f} / {(arm_summary[s['tag']].get('all_para_nli_contra_mean') or arm_summary[s['tag']]['nli_contra_mean']):.4f}"
            for s in arm_specs
        ) + " |",
        "| NLI 改写段分布（中位 / p95 / 最大 / >0.05 段数） | " + " | ".join(
            f"{arm_summary[s['tag']]['qualitative_audit']['nli_contra_median']:.4f} / {arm_summary[s['tag']]['qualitative_audit']['nli_contra_p95']:.4f} / {arm_summary[s['tag']]['qualitative_audit']['nli_contra_max']:.4f} / {arm_summary[s['tag']]['qualitative_audit']['nli_gt_005_count']}"
            for s in arm_specs
        ) + " |",
        "| NLI Gate 4b 硬门禁（改写段篇均 ≤0.009） / 防退化警戒 | " + " | ".join(
            f"{'PASS' if arm_summary[s['tag']]['nli_degradation_warning_vs_v5']['crash_guard_passed'] else 'FAIL'} / "
            f"{'OK' if arm_summary[s['tag']]['nli_degradation_warning_vs_v5']['within_warning_threshold'] else 'WARN'} "
            f"(≤{arm_summary[s['tag']]['nli_degradation_warning_vs_v5']['warning_threshold']:.4f})"
            for s in arm_specs
        ) + " |",
        "| 刚性数据锁通过率 / 排版泄露 | " + " | ".join(
            f"{arm_summary[s['tag']]['rigid_pass_rate']*100:.2f}% / {arm_summary[s['tag']]['typo_leaks_total']}" for s in arm_specs
        ) + " |",
        "| **stage_cache local_cands 门禁前幻觉英文（候选 / 总数，段数）** | " + " | ".join(
            f"{arm_summary[s['tag']]['pre_gate_audit']['raw_hallucinated_en_cands']}/{arm_summary[s['tag']]['pre_gate_audit']['raw_candidates_scanned']} "
            f"({arm_summary[s['tag']]['pre_gate_audit']['raw_hallucinated_en_rate']*100:.2f}%, {arm_summary[s['tag']]['pre_gate_audit']['raw_hallucinated_en_paras']}段)"
            for s in arm_specs
        ) + " |",
        "| **门禁后最终输出定性扫描（新增幻觉英文段 / 标点多余空格段）** | " + " | ".join(
            f"{arm_summary[s['tag']]['qualitative_audit']['hallucinated_en_paras']} / {arm_summary[s['tag']]['qualitative_audit']['spurious_cjk_space_paras']}"
            for s in arm_specs
        ) + " |",
        "| 代理风险均值（原文 → 改写后） | " + " | ".join(
            f"{arm_summary[s['tag']]['proxy_orig_mean']:.4f} → {arm_summary[s['tag']]['proxy_final_mean']:.4f}" for s in arm_specs
        ) + " |",
        "| 单篇平均耗时（同代码/同机器） | " + " | ".join(f"{arm_summary[s['tag']]['elapsed_mean_sec']:.1f}s" for s in arm_specs) + " |",
        "| 输出与历史旧缓存逐段一致篇数 | " + " | ".join(
            f"{arm_summary[s['tag']]['same_as_legacy_count']} / 9" if s["legacy_dir"] else "—" for s in arm_specs
        ) + " |",
        "| 腾讯朱雀命中臂篇数 / 9（激活 token） | " + " | ".join(
            f"{arm_summary[s['tag']]['zhuque_scored_papers']} / 9 ({arm_summary[s['tag']]['zhuque_active_tokens']:,})" for s in arm_specs
        ) + " |",
        "| **腾讯朱雀均值 / 0% 篇数 / 软置信度** | " + " | ".join(
            f"{_fmt_pct(arm_summary[s['tag']]['zhuque_mean_pct'])} / {arm_summary[s['tag']]['zhuque_zero_pct_papers']}/9 / "
            + (f"{arm_summary[s['tag']]['zhuque_mean_conf']:.4f}" if arm_summary[s["tag"]]["zhuque_mean_conf"] is not None else "—")
            for s in arm_specs
        ) + " |",
    ]
    if fact_audit_data is not None:
        md_lines += [
            "| **DeepSeek LLM 事实 `factual_ok`** | " + " | ".join(
                (
                    f"{arm_summary[s['tag']]['fact_fidelity_audit']['factual_ok_count']}/{arm_summary[s['tag']]['fact_fidelity_audit']['rewritten_total']} "
                    f"({arm_summary[s['tag']]['fact_fidelity_audit']['factual_ok_rate']*100:.1f}%)"
                )
                if "fact_fidelity_audit" in arm_summary[s["tag"]]
                else "未审计"
                for s in arm_specs
            ) + " |",
            "| **DeepSeek LLM 全清洁 `fully_clean`（严重口语数）** | " + " | ".join(
                (
                    f"{arm_summary[s['tag']]['fact_fidelity_audit']['fully_clean_count']}/{arm_summary[s['tag']]['fact_fidelity_audit']['rewritten_total']} "
                    f"({arm_summary[s['tag']]['fact_fidelity_audit']['fully_clean_rate']*100:.1f}%, sev={arm_summary[s['tag']]['fact_fidelity_audit']['severe_colloquial_count']})"
                )
                if "fact_fidelity_audit" in arm_summary[s["tag"]]
                else "未审计"
                for s in arm_specs
            ) + " |",
        ]
    md_lines += [
        "",
        "## 二、逐篇明细（同管线 BGE / NLI / 朱雀%）",
        "",
        "| 槽位 | 学科 | AI 原稿朱雀% | " + " | ".join(f"{s['short']} (BGE / NLI / 朱雀%)" for s in arm_specs) + " |",
        "|---|---|---:| " + " | ".join("---:" for _ in arm_specs) + " |",
    ]
    for r in per_doc_rows:
        cells = []
        for s in arm_specs:
            stag = s["tag"]
            m = r[f"{stag}_metrics"]
            zq_val = r[f"zhuque_{stag}_pct"]
            cells.append(f"{m['bge_mean']:.3f} / {m['nli_contra_mean']:.4f} / {_fmt_pct(zq_val)}")
        md_lines.append(
            f"| {r['paper_slot']} | `{r['discipline']}` | {_fmt_pct(r['zhuque_ai_draft_pct'])} | " + " | ".join(cells) + " |"
        )

    # Section 3: Formal Gate 1–Gate 8 Promotion Matrix across ALL candidate arms
    cand_specs = [s for s in arm_specs if s["tag"] != "v5"]
    gate_rows_meta = [
        ("Gate 1（朱雀均值 < V5 且 < 4.33%）", "gate_1_zhuque_mean_lt_v5_and_lt_4_33"),
        ("Gate 2（朱雀 0.00% 篇数 ≥ 8/9）", "gate_2_zero_pct_papers_ge_8_of_9"),
        ("Gate 3（BGE 语义保真 ≥ 0.94）", "gate_3_bge_ge_094"),
        ("Gate 4（NLI 改写段篇均 ≤ 0.015）", "gate_4_nli_contra_le_0015"),
        ("Gate 4b（NLI 改写段篇均 ≤ 0.009 硬防崩溃）", "gate_4b_nli_contra_le_0009"),
        ("Gate 5（刚性锁 100% 且排版泄露 0）", "gate_5_rigid_100_and_zero_typo"),
        ("Gate 5b（终稿新增英文 0 且标点空格 0）", "gate_5b_zero_hallucinated_en_and_cjk_space"),
        ("Gate 6（零泄漏硬审计 overlaps = 0）", "gate_6_zero_leakage_overlaps_0"),
        ("Gate 7（Phase 4 全量单测+隐私+代码/QA哈希）", "gate_7_phase4_regression_privacy_verified"),
        (
            f"Gate 8（DeepSeek 事实率 ≥ {g8_min_f_ok*100:.0f}% 且全清洁 ≥ {g8_min_clean*100:.0f}% & ≥V5 [{gate8_policy}]）",
            "gate_8_fact_fidelity_verified",
        ),
        ("**All Gates Passed / 最终判定**", "verdict"),
    ]
    md_lines += [
        "",
        "## 三、统一公平晋级门禁矩阵（Gate 1–Gate 8，Fail-Closed）",
        "",
        f"- **主候选（`{primary_label}`）最终判定**：`{overall['verdict']}`"
        + (f"（未通过门禁：`{', '.join(primary_gates['failed_gates'])}`）" if primary_gates["failed_gates"] else "（全部 10 项门禁 100% 通过）"),
        f"- **当前可晋级候选臂**：`{', '.join(promote_eligible_arms) if promote_eligible_arms else '无（继续维持生产默认 V5）'}`",
        "",
        "| 门禁项（NLI 严格沿用改写段篇均口径） | " + " | ".join(s["short"] for s in cand_specs) + " |",
        "|---| " + " | ".join(":---:" for _ in cand_specs) + " |",
    ]
    for g_label, g_key in gate_rows_meta:
        vals = []
        for s in cand_specs:
            pg = per_arm_promotion_gates[s["tag"]]
            if g_key == "verdict":
                vals.append(f"**{'PASS' if pg['all_passed'] else 'HOLD'}** (`{pg['verdict']}`)")
            else:
                vals.append("PASS" if pg.get(g_key) is True else "**FAIL**")
        md_lines.append(f"| {g_label} | " + " | ".join(vals) + " |")
    if g7_ok is not None:
        md_lines += [
            "",
            f"- **Gate 7（`{primary_label}`）明细**：`{g7_ok}`"
            + (f"（失败原因：`{', '.join(g7_reasons)}`）" if g7_reasons else "（pytest + 隐私门禁 + 全代码/测试哈希 + 管线哈希 + QA 哈希全部匹配）"),
        ]
    md_lines.append("")
    (rep_dir / f"{report_prefix}_unified_fair_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n=== UNIFIED FAIR BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(overall, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Sealed 9-Paper Cross-Discipline Blind A/B Benchmark (V5 vs V6)")
    parser.add_argument("--engine", choices=["local", "cascade"], default="local")
    parser.add_argument("--mode", choices=["balanced", "deep"], default="deep")
    parser.add_argument("--with-fact-check", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Only synthesize & cache the 9 blind AI input drafts (0 GPU, 0 Zhuque)")
    parser.add_argument("--zhuque-budget", type=int, default=185_000)
    parser.add_argument("--zhuque-cache-only", action="store_true", help="Read official Zhuque cache only; make 0 paid API calls")
    parser.add_argument("--unified-fair", action="store_true", help="Run V5/V6/V6.2/V6.3 under the exact same current pipeline snapshot")
    parser.add_argument("--include-v5-v6proxy", action="store_true", help="With --unified-fair, also add V5 Q8_0 + V6 Proxy ablation arm")
    parser.add_argument("--include-v61", action="store_true", help="Run V6.1 three-arm benchmark (V5 vs V6 vs V6.1) with separate V6.1 reports")
    parser.add_argument("--include-v62", action="store_true", help="Run V6.2 three-arm benchmark (V5 vs V6 vs V6.2) with separate V6.2 reports")
    parser.add_argument("--include-v63", action="store_true", help="Run V6.3 three-arm benchmark (V5 vs V6 vs V6.3) with separate V6.3 reports")
    parser.add_argument("--include-v64", action="store_true", help="Include V6.4 arm (in --unified-fair or 3-arm mode) with separate V6.4 reports")
    parser.add_argument("--include-v64-ckpt50", action="store_true", help="With --unified-fair, include V6.4 checkpoint-50 zero-retrain arm")
    parser.add_argument("--include-v65", action="store_true", help="With --unified-fair, include V6.5 clean-data retrain arm")
    parser.add_argument("--include-v66", action="store_true", help="With --unified-fair, include V6.6 expanded 61-doc & online-DPO arm")
    parser.add_argument("--include-v7", action="store_true", help="With --unified-fair, include V7 spotless 61-doc & sweet-spot DPO arm")
    parser.add_argument("--arms", type=str, default="", help="Optional comma/space-separated subset of arms in --unified-fair (e.g. v5,v5_v6p,v6,v62,v64_ckpt50)")
    parser.add_argument("--primary-candidate", type=str, default="", help="Optional primary candidate arm tag in --unified-fair (e.g. v62, v64, v64_ckpt50)")
    parser.add_argument("--out-rep-dir", type=str, default="", help="Optional output report directory override in --unified-fair (e.g. reports/v641)")
    parser.add_argument("--report-prefix", type=str, default="", help="Optional output report filename prefix in --unified-fair (default: primary candidate tag)")
    parser.add_argument("--phase4-json", type=str, default="", help="Optional Phase 4 regression/privacy JSON to merge natively into reports")
    parser.add_argument("--fact-audit-json", type=str, default="", help="Optional versioned Gate 8 DeepSeek fact fidelity JSON (from scripts/33_audit_fact_fidelity.py)")
    parser.add_argument(
        "--gate8-policy",
        choices=["online_strict", "local_relative"],
        default="online_strict",
        help="Pre-registered Gate 8 policy: online_strict (>=97%% fact & >=95%% clean) | local_relative (>=95%% fact & >=92%% clean & >=V5)",
    )
    parser.add_argument("--v5-gguf", type=str, default="checkpoints/gguf_v5_clean/sinphony_qwen3_4b_v5_clean_Q8_0.gguf")
    parser.add_argument("--v5-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v5_clean/best")
    parser.add_argument("--v5-lora", type=str, default="checkpoints/dpo_qwen3_4b_v5_clean/final_lora")
    parser.add_argument("--v6-gguf", type=str, default="checkpoints/gguf_v6/sinphony_qwen3_4b_v6_Q8_0.gguf")
    parser.add_argument("--v6-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v6-lora", type=str, default="checkpoints/dpo_qwen3_4b_v6/final_lora")
    parser.add_argument("--v61-gguf", type=str, default="checkpoints/gguf_v61/sinphony_qwen3_4b_v61_Q8_0.gguf")
    parser.add_argument("--v61-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v61-lora", type=str, default="checkpoints/dpo_qwen3_4b_v61/final_lora")
    parser.add_argument("--v61-data-dir", type=str, default="data/v61")
    parser.add_argument("--v61-rep-dir", type=str, default="reports/v61")
    parser.add_argument("--v62-gguf", type=str, default="checkpoints/gguf_v62/sinphony_qwen3_4b_v62_Q8_0.gguf")
    parser.add_argument("--v62-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v62-lora", type=str, default="checkpoints/dpo_qwen3_4b_v62/final_lora")
    parser.add_argument("--v62-data-dir", type=str, default="data/v62")
    parser.add_argument("--v62-rep-dir", type=str, default="reports/v62")
    parser.add_argument("--v63-gguf", type=str, default="checkpoints/gguf_v63/sinphony_qwen3_4b_v63_Q8_0.gguf")
    parser.add_argument("--v63-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v63-lora", type=str, default="checkpoints/dpo_qwen3_4b_v63/final_lora")
    parser.add_argument("--v63-data-dir", type=str, default="data/v63")
    parser.add_argument("--v63-rep-dir", type=str, default="reports/v63")
    parser.add_argument("--v64-gguf", type=str, default="checkpoints/gguf_v64/sinphony_qwen3_4b_v64_Q8_0.gguf")
    parser.add_argument("--v64-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v64-lora", type=str, default="checkpoints/dpo_qwen3_4b_v64/final_lora")
    parser.add_argument("--v64-data-dir", type=str, default="data/v64")
    parser.add_argument("--v64-rep-dir", type=str, default="reports/v64")
    parser.add_argument("--v64-ckpt50-gguf", type=str, default="checkpoints/gguf_v64_ckpt50/sinphony_qwen3_4b_v64_ckpt50_Q8_0.gguf")
    parser.add_argument("--v65-gguf", type=str, default="checkpoints/gguf_v65/sinphony_qwen3_4b_v65_Q8_0.gguf")
    parser.add_argument("--v65-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v65-lora", type=str, default="checkpoints/dpo_qwen3_4b_v65/final_lora")
    parser.add_argument("--v65-data-dir", type=str, default="data/v65")
    parser.add_argument("--v65-rep-dir", type=str, default="reports/v65")
    parser.add_argument("--v66-gguf", type=str, default="checkpoints/gguf_v66/sinphony_qwen3_4b_v66_Q8_0.gguf")
    parser.add_argument("--v66-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v66-lora", type=str, default="checkpoints/dpo_qwen3_4b_v66/final_lora")
    parser.add_argument("--v66-data-dir", type=str, default="data/v66")
    parser.add_argument("--v66-rep-dir", type=str, default="reports/v66")
    parser.add_argument("--v7-gguf", type=str, default="checkpoints/gguf_v7/sinphony_qwen3_4b_v7_Q8_0.gguf")
    parser.add_argument("--v7-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v7-lora", type=str, default="checkpoints/dpo_qwen3_4b_v7/final_lora")
    parser.add_argument("--v7-data-dir", type=str, default="data/v66")
    parser.add_argument("--v7-rep-dir", type=str, default="reports/v7")
    parser.add_argument("--v64-ckpt50-proxy", type=str, default="checkpoints/vip_proxy_qwen05b_v6/best")
    parser.add_argument("--v64-ckpt50-lora", type=str, default="checkpoints/dpo_qwen3_4b_v64/checkpoint-50")
    args = parser.parse_args()

    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    v6_dir = PROJECT_ROOT / "data" / "v6"
    rep_dir = PROJECT_ROOT / "reports" / "v6"
    bench_dir = PROJECT_ROOT / "docs" / "benchmarks"
    rep_dir.mkdir(parents=True, exist_ok=True)
    bench_dir.mkdir(parents=True, exist_ok=True)

    blind_docs = [
        json.loads(l)
        for l in (v6_dir / "v6_blind_test_docs.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    leak_audit = verify_zero_blind_leakage(v6_dir, blind_docs)
    print(f"[Stage 5] Zero-leakage audit PASSED: {json.dumps(leak_audit)}", flush=True)

    # 1. Prepare realistic 3-style high-AI blind input drafts (cached)
    entries = prepare_blind_ai_drafts(
        blind_docs=blind_docs,
        cache_path=v6_dir / "v6_blind_ai_inputs.jsonl",
        docx_dir=v6_dir / "blind_docx",
        terms=terms,
    )
    if args.prepare_only:
        print(f"[Stage 5] Prepared & cached {len(entries)} sealed blind AI input drafts (total chars={sum(e['total_chars'] for e in entries):,}).", flush=True)
        return

    if args.unified_fair:
        run_unified_fair_benchmark(args, entries, leak_audit)
        return
    if args.include_v61:
        run_v61_three_arm_benchmark(args, entries, leak_audit)
        return
    if args.include_v62:
        run_candidate_three_arm_benchmark(
            args,
            entries,
            leak_audit,
            cand_tag="v62",
            cand_label="V6.2",
            cand_gguf=args.v62_gguf,
            cand_proxy=args.v62_proxy,
            cand_lora=args.v62_lora,
            cand_data_dir=PROJECT_ROOT / args.v62_data_dir,
            cand_rep_dir=PROJECT_ROOT / args.v62_rep_dir,
        )
        return
    if args.include_v63:
        run_candidate_three_arm_benchmark(
            args,
            entries,
            leak_audit,
            cand_tag="v63",
            cand_label="V6.3",
            cand_gguf=args.v63_gguf,
            cand_proxy=args.v63_proxy,
            cand_lora=args.v63_lora,
            cand_data_dir=PROJECT_ROOT / args.v63_data_dir,
            cand_rep_dir=PROJECT_ROOT / args.v63_rep_dir,
        )
        return
    if args.include_v64:
        run_candidate_three_arm_benchmark(
            args,
            entries,
            leak_audit,
            cand_tag="v64",
            cand_label="V6.4",
            cand_gguf=args.v64_gguf,
            cand_proxy=args.v64_proxy,
            cand_lora=args.v64_lora,
            cand_data_dir=PROJECT_ROOT / args.v64_data_dir,
            cand_rep_dir=PROJECT_ROOT / args.v64_rep_dir,
        )
        return

    # 2. Run Arm V5 & Arm V6 identically across all 9 sealed blind papers
    arm_out_root = rep_dir / f"blind_ab_{args.engine}_{args.mode}"
    v5_runs: list[dict[str, Any]] = []
    v6_runs: list[dict[str, Any]] = []

    print(f"[Stage 5] Running Arm V5 ({args.engine}/{args.mode}) across {len(entries)} blind papers...", flush=True)
    for idx, entry in enumerate(entries, start=1):
        print(f"  -> [Arm V5] {idx}/{len(entries)} {entry['doc_id']} ({entry['discipline']}, {entry['style']})", flush=True)
        v5_runs.append(
            run_arm_on_doc(
                arm_name="v5",
                entry=entry,
                out_dir=arm_out_root / "arm_v5",
                gguf_path=args.v5_gguf,
                proxy_dir=args.v5_proxy,
                local_lora=args.v5_lora,
                engine=args.engine,
                mode=args.mode,
                use_fact_check=args.with_fact_check,
            )
        )

    print(f"[Stage 5] Running Arm V6 ({args.engine}/{args.mode}) across {len(entries)} blind papers...", flush=True)
    for idx, entry in enumerate(entries, start=1):
        print(f"  -> [Arm V6] {idx}/{len(entries)} {entry['doc_id']} ({entry['discipline']}, {entry['style']})", flush=True)
        v6_runs.append(
            run_arm_on_doc(
                arm_name="v6",
                entry=entry,
                out_dir=arm_out_root / "arm_v6",
                gguf_path=args.v6_gguf,
                proxy_dir=args.v6_proxy,
                local_lora=args.v6_lora,
                engine=args.engine,
                mode=args.mode,
                use_fact_check=args.with_fact_check,
            )
        )

    # 3. Real External Official Tencent Zhuque Whole-Doc Evaluation (is_merge=True, <=185k cap)
    zq = ZhuqueClient(max_tokens_budget=int(args.zhuque_budget), min_interval_sec=0.25)
    per_doc_rows: list[dict[str, Any]] = []

    print(f"[Stage 5] Evaluating AI Draft vs Arm V5 vs Arm V6 on OFFICIAL Tencent Zhuque (cap={args.zhuque_budget:,})...", flush=True)
    for idx, (entry, r5, r6) in enumerate(zip(entries, v5_runs, v6_runs), start=1):
        sc_ai = score_whole_doc_with_zhuque(entry["ai_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
        sc_v5 = score_whole_doc_with_zhuque(r5["out_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))
        sc_v6 = score_whole_doc_with_zhuque(r6["out_paras"], zq_client=zq, max_tokens_budget=int(args.zhuque_budget))

        ai_pct = float(sc_ai["metrics"]["ai_pct"]) if sc_ai.get("ok") else None
        v5_pct = float(sc_v5["metrics"]["ai_pct"]) if sc_v5.get("ok") else None
        v6_pct = float(sc_v6["metrics"]["ai_pct"]) if sc_v6.get("ok") else None
        ai_conf = float(sc_ai["metrics"]["confidence"]) if sc_ai.get("ok") else None
        v5_conf = float(sc_v5["metrics"]["confidence"]) if sc_v5.get("ok") else None
        v6_conf = float(sc_v6["metrics"]["confidence"]) if sc_v6.get("ok") else None

        row = {
            "paper_slot": f"blind_{idx:02d}",
            "doc_id": entry["doc_id"],
            "discipline": entry["discipline"],
            "ai_style": entry["style"],
            "n_paras": entry["n_paras"],
            "chars": entry["total_chars"],
            "zhuque_ai_draft_pct": ai_pct,
            "zhuque_ai_draft_conf": ai_conf,
            "zhuque_v5_pct": v5_pct,
            "zhuque_v5_conf": v5_conf,
            "zhuque_v6_pct": v6_pct,
            "zhuque_v6_conf": v6_conf,
            "v5_drop_pp": round(ai_pct - v5_pct, 2) if (ai_pct is not None and v5_pct is not None) else None,
            "v6_drop_pp": round(ai_pct - v6_pct, 2) if (ai_pct is not None and v6_pct is not None) else None,
            "v6_vs_v5_delta_pp": round(v6_pct - v5_pct, 2) if (v6_pct is not None and v5_pct is not None) else None,
            "v5_metrics": {k: v for k, v in r5.items() if k not in ("out_paras", "out_docx")},
            "v6_metrics": {k: v for k, v in r6.items() if k not in ("out_paras", "out_docx")},
        }
        per_doc_rows.append(row)
        print(
            f"  [{idx}/9 {entry['discipline']:13s} | {entry['style']:15s}] "
            f"Zhuque AI={ai_pct}% -> V5={v5_pct}% (BGE={r5['bge_mean']:.3f}) | "
            f"V6={v6_pct}% (BGE={r6['bge_mean']:.3f})",
            flush=True,
        )

    zq_usage = zq.usage_summary()

    def _mean_nonnull(vals: list[float | None]) -> float:
        xs = [float(v) for v in vals if v is not None]
        return round(statistics.mean(xs), 4) if xs else 0.0

    # Aggregate overall & per-discipline
    by_disc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_doc_rows:
        by_disc[r["discipline"]].append(r)

    disc_summary = {}
    for disc, items in sorted(by_disc.items()):
        disc_summary[disc] = {
            "n_papers": len(items),
            "zhuque_ai_draft_mean_pct": _mean_nonnull([x["zhuque_ai_draft_pct"] for x in items]),
            "zhuque_v5_mean_pct": _mean_nonnull([x["zhuque_v5_pct"] for x in items]),
            "zhuque_v6_mean_pct": _mean_nonnull([x["zhuque_v6_pct"] for x in items]),
            "v5_bge_mean": _mean_nonnull([x["v5_metrics"]["bge_mean"] for x in items]),
            "v6_bge_mean": _mean_nonnull([x["v6_metrics"]["bge_mean"] for x in items]),
        }

    overall = {
        "engine": args.engine,
        "mode": args.mode,
        "with_fact_check": bool(args.with_fact_check),
        "n_blind_papers": len(per_doc_rows),
        "zero_leakage_audit": leak_audit,
        "zhuque_usage": zq_usage,
        "zhuque_ai_draft_mean_pct": _mean_nonnull([x["zhuque_ai_draft_pct"] for x in per_doc_rows]),
        "zhuque_v5_mean_pct": _mean_nonnull([x["zhuque_v5_pct"] for x in per_doc_rows]),
        "zhuque_v6_mean_pct": _mean_nonnull([x["zhuque_v6_pct"] for x in per_doc_rows]),
        "zhuque_ai_draft_mean_conf": _mean_nonnull([x["zhuque_ai_draft_conf"] for x in per_doc_rows]),
        "zhuque_v5_mean_conf": _mean_nonnull([x["zhuque_v5_conf"] for x in per_doc_rows]),
        "zhuque_v6_mean_conf": _mean_nonnull([x["zhuque_v6_conf"] for x in per_doc_rows]),
        "v5_mean_drop_pp": _mean_nonnull([x["v5_drop_pp"] for x in per_doc_rows]),
        "v6_mean_drop_pp": _mean_nonnull([x["v6_drop_pp"] for x in per_doc_rows]),
        "v5_bge_mean": _mean_nonnull([x["v5_metrics"]["bge_mean"] for x in per_doc_rows]),
        "v6_bge_mean": _mean_nonnull([x["v6_metrics"]["bge_mean"] for x in per_doc_rows]),
        "v5_nli_contra_mean": _mean_nonnull([x["v5_metrics"]["nli_contra_mean"] for x in per_doc_rows]),
        "v6_nli_contra_mean": _mean_nonnull([x["v6_metrics"]["nli_contra_mean"] for x in per_doc_rows]),
        "v5_rigid_pass_rate": _mean_nonnull([x["v5_metrics"]["rigid_pass_rate"] for x in per_doc_rows]),
        "v6_rigid_pass_rate": _mean_nonnull([x["v6_metrics"]["rigid_pass_rate"] for x in per_doc_rows]),
        "v5_typo_leaks_total": sum(x["v5_metrics"]["typo_leaks"] for x in per_doc_rows),
        "v6_typo_leaks_total": sum(x["v6_metrics"]["typo_leaks"] for x in per_doc_rows),
        "v5_elapsed_mean_sec": _mean_nonnull([x["v5_metrics"]["elapsed_sec"] for x in per_doc_rows]),
        "v6_elapsed_mean_sec": _mean_nonnull([x["v6_metrics"]["elapsed_sec"] for x in per_doc_rows]),
        "v6_wins_zhuque_count": sum(
            1
            for x in per_doc_rows
            if x["zhuque_v6_pct"] is not None
            and x["zhuque_v5_pct"] is not None
            and (x["zhuque_v6_pct"] < x["zhuque_v5_pct"] or (x["zhuque_v6_pct"] == x["zhuque_v5_pct"] and _safe_conf(x["zhuque_v6_conf"]) < _safe_conf(x["zhuque_v5_conf"])))
        ),
        "discipline_summary": disc_summary,
    }

    # Promotion gates from docs/V6_TRAINING_PLAN_C.md
    gates = {
        "gate_1_zhuque_le_v5": overall["zhuque_v6_mean_pct"] <= overall["zhuque_v5_mean_pct"] + 0.5,
        "gate_2_zero_typo_and_rigid_parity": (
            overall["v6_typo_leaks_total"] == 0
            and overall["v6_rigid_pass_rate"] >= overall["v5_rigid_pass_rate"] - 1e-6
        ),
        "gate_3_bge_ge_090_and_nli_le_002": (
            overall["v6_bge_mean"] >= 0.90 and overall["v6_nli_contra_mean"] <= 0.02
        ),
    }
    gates["all_passed"] = all(gates.values())
    overall["promotion_gates"] = gates

    full_payload = {"overall": overall, "per_paper": per_doc_rows}
    (rep_dir / "v6_blind_ab_full.json").write_text(json.dumps(full_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sanitized public benchmark artifact (zero absolute paths or filenames)
    sanitized = {
        "benchmark_id": "v6_blind_9paper_cross_discipline_ab",
        "overall": overall,
        "per_paper": [
            {
                "paper_slot": r["paper_slot"],
                "discipline": r["discipline"],
                "ai_style": r["ai_style"],
                "n_paras": r["n_paras"],
                "chars": r["chars"],
                "zhuque_ai_draft_pct": r["zhuque_ai_draft_pct"],
                "zhuque_v5_pct": r["zhuque_v5_pct"],
                "zhuque_v6_pct": r["zhuque_v6_pct"],
                "v5_bge_mean": r["v5_metrics"]["bge_mean"],
                "v6_bge_mean": r["v6_metrics"]["bge_mean"],
                "v5_nli_contra_mean": r["v5_metrics"]["nli_contra_mean"],
                "v6_nli_contra_mean": r["v6_metrics"]["nli_contra_mean"],
                "v5_typo_leaks": r["v5_metrics"]["typo_leaks"],
                "v6_typo_leaks": r["v6_metrics"]["typo_leaks"],
            }
            for r in per_doc_rows
        ],
    }
    (bench_dir / "v6_blind_9paper_ab_summary.json").write_text(
        json.dumps(sanitized, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Emit readable Markdown summary report
    md_lines = [
        "# Sinphony Paper V6 vs V5 封印 9 篇跨学科盲测 A/B 报告",
        "",
        f"- 评测模式：`--engine {args.engine} --mode {args.mode} --local-backend llama_cpp`（双臂参数、门禁、数据锁完全一致）",
        f"- 零泄漏硬审计：已核验 9 篇封印盲测文档全部段落指纹在 V6 SFT / DPO / Proxy 数据中重叠数为 **0**",
        f"- 官方腾讯朱雀实测消耗：`{zq_usage.get('session_billed_tokens', 0):,}` tokens（API calls={zq_usage.get('session_api_calls', 0)}, cache hits={zq_usage.get('session_cache_hits', 0)}）",
        "",
        "## 一、总体对比（9 篇封印跨学科盲测均值）",
        "",
        "| 指标 | AI 原稿 | Arm V5（Q8_0 + V5 Proxy） | Arm V6（Q8_0 + V6 Proxy） |",
        "|---|---:|---:|---:|",
        f"| **腾讯朱雀整篇 AIGC 率均值** | {overall['zhuque_ai_draft_mean_pct']:.2f}% | {overall['zhuque_v5_mean_pct']:.2f}% | **{overall['zhuque_v6_mean_pct']:.2f}%** |",
        f"| 腾讯朱雀平均降幅（pp） | — | -{overall['v5_mean_drop_pp']:.2f} pp | **-{overall['v6_mean_drop_pp']:.2f} pp** |",
        f"| 腾讯朱雀 Softmax 置信度均值 | {overall['zhuque_ai_draft_mean_conf']:.4f} | {overall['zhuque_v5_mean_conf']:.4f} | **{overall['zhuque_v6_mean_conf']:.4f}** |",
        f"| BGE 语义保真度均值 | 1.0000 | {overall['v5_bge_mean']:.4f} | **{overall['v6_bge_mean']:.4f}** |",
        f"| NLI 双向矛盾度均值 | 0.0000 | {overall['v5_nli_contra_mean']:.4f} | **{overall['v6_nli_contra_mean']:.4f}** |",
        f"| 刚性数据锁通过率 | — | {overall['v5_rigid_pass_rate']*100:.2f}% | **{overall['v6_rigid_pass_rate']*100:.2f}%** |",
        f"| 排版/半角标点泄露总数 | — | {overall['v5_typo_leaks_total']} | **{overall['v6_typo_leaks_total']}** |",
        f"| 单篇平均耗时（秒） | — | {overall['v5_elapsed_mean_sec']:.1f}s | {overall['v6_elapsed_mean_sec']:.1f}s |",
        "",
        "## 二、分学科对比",
        "",
        "| 学科桶 | 篇数 | AI 原稿朱雀% | V5 朱雀% | V6 朱雀% | V5 BGE | V6 BGE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for disc, d in disc_summary.items():
        md_lines.append(
            f"| `{disc}` | {d['n_papers']} | {d['zhuque_ai_draft_mean_pct']:.2f}% | "
            f"{d['zhuque_v5_mean_pct']:.2f}% | **{d['zhuque_v6_mean_pct']:.2f}%** | "
            f"{d['v5_bge_mean']:.4f} | {d['v6_bge_mean']:.4f} |"
        )

    md_lines += [
        "",
        "## 三、逐篇明细（脱敏编号）",
        "",
        "| 盲测槽位 | 学科 | AI 源风格 | 字数 | AI 原稿朱雀% | V5 朱雀% | V6 朱雀% | V5 BGE | V6 BGE |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in per_doc_rows:
        md_lines.append(
            f"| {r['paper_slot']} | `{r['discipline']}` | `{r['ai_style']}` | {r['chars']} | "
            f"{r['zhuque_ai_draft_pct']:.2f}% | {r['zhuque_v5_pct']:.2f}% | **{r['zhuque_v6_pct']:.2f}%** | "
            f"{r['v5_metrics']['bge_mean']:.4f} | {r['v6_metrics']['bge_mean']:.4f} |"
        )

    md_lines += [
        "",
        "## 四、V6 晋级门禁判定",
        "",
        f"- Gate 1（外部朱雀均值优于或持平 V5）：`{gates['gate_1_zhuque_le_v5']}`",
        f"- Gate 2（零排版泄露且刚性数据锁不低于 V5）：`{gates['gate_2_zero_typo_and_rigid_parity']}`",
        f"- Gate 3（BGE ≥ 0.90 且 NLI 矛盾度 ≤ 0.02）：`{gates['gate_3_bge_ge_090_and_nli_le_002']}`",
        f"- **最终判定**：`{'PROMOTE_V6' if gates['all_passed'] else 'KEEP_V5_DEFAULT_REVIEW_V6'}`",
        "",
    ]
    (rep_dir / "v6_blind_ab_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    print("\n=== STAGE 5 BLIND A/B SUMMARY ===")
    print(json.dumps(overall, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
