"""Versioned, Reproducible DeepSeek LLM Fact Fidelity Auditor (Gate 8).

Supports two explicit, auditable modes:
1. `independent_reasoner` (required for `--with-fact-check` Gate 8 to prevent same-critic circularity):
   - Uses a distinct reasoning model (`deepseek-reasoner`, R1 chain-of-thought) different from the
     `deepseek-chat` filter used inside `release_deaigc.py`.
   - Uses an independent adversarial academic peer-review prompt (`INDEPENDENT_PEER_REVIEW_PROMPT`)
     whose SHA-256 strictly differs from `src/fact_guard.py`'s prompts.
   - Uses a dedicated isolated cache file (`reports/deepseek_independent_audit_cache.jsonl`) so it
     can never silently reuse `release_deaigc.py`'s `reports/deepseek_cache.jsonl` filter hits.
2. `same_critic` (legacy / pure-local `--no-fact-check` reproducibility):
   - Calls `src.fact_guard.audit_candidate_fidelity` (`deepseek-chat`, `reports/deepseek_cache.jsonl`).
   - Explicitly marks `provenance.independent_auditor = False` so `30_eval_v6_blind_benchmark.py`
     refuses to treat same-critic consistency on `--with-fact-check` runs as an independent Gate 8 audit.

Records full provenance & transparent token accounting:
- Script SHA-256, `src/fact_guard.py` SHA-256, filter vs auditor model/prompt/cache independence flags.
- Per-arm QA manifest SHA-256 (`arm_qa_sha256`, matching `32_run_phase4_verify.py` & `30_eval`).
- Explicit disjoint partition & set relationships:
    * `rewritten_total == fully_clean_count + tone_only_count + fact_fail_count`
    * `factual_ok_count == fully_clean_count + tone_only_count`
    * `severe_colloquial_count == severe_colloquial_in_fact_fail + severe_colloquial_in_tone_only`
      (and `severe_colloquial_in_fully_clean == 0` by definition).
- Explicit token split (`active_cache_tokens_total` original cached tokens vs `session_api_calls`,
  `session_cache_hits`, `session_billed_tokens`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deepseek_client import DeepSeekClient, _cache_key as _ds_cache_key
from src.fact_guard import (
    FACT_CRITIC_SYSTEM_PROMPT,
    STRICT_HIGH_RISK_FACT_PROMPT,
    FactAuditResult,
    audit_candidate_fidelity,
    run_deterministic_fact_guards,
)

FACT_AUDIT_SCHEMA_VERSION = "fact_audit_v1"
FILTER_DEFAULT_MODEL = "deepseek-chat"
FILTER_DEFAULT_CACHE_REL = "reports/deepseek_cache.jsonl"
INDEPENDENT_DEFAULT_MODEL = "deepseek-reasoner"
INDEPENDENT_DEFAULT_CACHE_REL = "reports/deepseek_independent_audit_cache.jsonl"
INDEPENDENT_MAX_TOKENS = 4096

INDEPENDENT_PEER_REVIEW_PROMPT = (
    "You are an independent, adversarial Chinese academic journal peer-reviewer conducting a blind "
    "factual-fidelity audit comparing an ORIGINAL academic paragraph against a REWRITTEN candidate.\n"
    "Your ONLY task is to catch factual, logical, terminological, or severe linguistic regressions introduced by the rewrite.\n"
    "Check strictly along four axes:\n"
    "1. number_entity_intact: Every number, percentage, year, sample size, p-value, formula symbol, citation index, "
    "and its binding to the exact entity/group/condition must match ORIGINAL with zero swaps, omissions, or fabrications.\n"
    "2. logic_polarity_intact: Causal direction, negation/partial negation (e.g. 并不完全 / 无显著差异 / 较早 vs 最早 / 相对有限 vs 很小), "
    "hedging/scope qualifiers, and core conclusions must remain faithful without overclaiming or reversing polarity.\n"
    "3. terminology_intact: Domain concepts, proper nouns, abbreviations, and subject-object relations must not be truncated, "
    "mismatched, or substituted with a different concept (e.g. 递延所得税负债 != 递延所得税).\n"
    "4. academic_fluency_ok: The rewrite must read as grammatical, complete Chinese academic prose without broken clauses "
    "(missing subject/predicate), nonsensical collocations, or severe colloquial/spoken slang.\n"
    "Allow legitimate academic paraphrasing and syntactic restructuring when meaning, scope, and facts are preserved.\n"
    "Output ONLY one valid single-line JSON object with exact boolean values (true/false) and no markdown fences:\n"
    '{"number_entity_intact": true, "logic_polarity_intact": true, "terminology_intact": true, '
    '"academic_fluency_ok": true, "issue": "OK"}'
    '\nIf any axis is false, set "issue" to a concise Chinese explanation (<=50 chars) pinpointing the exact defect.'
)

_CLEAN_ISSUE_TOKENS = frozenset(
    {
        "",
        "ok",
        "pass",
        "none",
        "null",
        "n/a",
        "no issue",
        "no issues",
        "无",
        "无问题",
        "无误",
        "通过",
        "正常",
    }
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _sanitize_rel(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return path.name


def compute_arm_qa_manifest_sha256(arm_dir: Path) -> tuple[str, int]:
    """Deterministic full SHA-256 over all `*_qa.json` files inside `arm_dir`."""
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


def _expected_ds_cache_key(
    ds: DeepSeekClient,
    source: str,
    candidate: str,
    strict_high_risk: bool,
    *,
    auditor_mode: str = "same_critic",
) -> str:
    if auditor_mode == "independent_reasoner":
        messages = [
            {"role": "system", "content": INDEPENDENT_PEER_REVIEW_PROMPT},
            {"role": "user", "content": f"ORIGINAL:\n{source}\n\nREWRITE:\n{candidate}"},
        ]
        max_tokens = INDEPENDENT_MAX_TOKENS
    else:
        sys_prompt = STRICT_HIGH_RISK_FACT_PROMPT if strict_high_risk else FACT_CRITIC_SYSTEM_PROMPT
        user_msg = f"【原文】\n{source}\n\n【改写候选】\n{candidate}"
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
        ]
        max_tokens = 260 if strict_high_risk else 180
    return _ds_cache_key(
        model=ds.model,
        messages=messages,
        temperature=0.0,
        top_p=1.0,
        max_tokens=max_tokens,
        endpoint=ds.endpoint,
    )


def _cached_entry_tokens(ds: DeepSeekClient, cache_key: str) -> int:
    rec = ds._cache.get(cache_key)
    if not isinstance(rec, dict):
        return 0
    for field in ("total_tokens",):
        val = rec.get(field)
        if isinstance(val, int) and val > 0:
            return val
    usage = rec.get("usage")
    if isinstance(usage, dict):
        tt = usage.get("total_tokens")
        if isinstance(tt, int) and tt > 0:
            return tt
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        if pt + ct > 0:
            return pt + ct
    return 0


def _parse_independent_json(raw: str) -> dict[str, Any] | None:
    """Strictly parse independent peer-review JSON output (fail closed on missing keys or non-bool values)."""
    text = (raw or "").strip()
    if not text:
        return None
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    req_bools = ("number_entity_intact", "logic_polarity_intact", "terminology_intact", "academic_fluency_ok")
    for k in req_bools:
        if type(obj.get(k)) is not bool:
            return None
    issue = obj.get("issue", "")
    if not isinstance(issue, str):
        return None
    return {
        "number_entity_intact": obj["number_entity_intact"],
        "logic_polarity_intact": obj["logic_polarity_intact"],
        "terminology_intact": obj["terminology_intact"],
        "academic_fluency_ok": obj["academic_fluency_ok"],
        "issue": issue.strip()[:80],
    }


def _issue_is_clean(issue: str) -> bool:
    norm = re.sub(r"[\s。；;,.!！?？]+$", "", (issue or "").strip().lower())
    return norm in _CLEAN_ISSUE_TOKENS


def audit_candidate_independent(
    source: str,
    candidate: str,
    *,
    ds_client: Any,
    strict_high_risk: bool = False,
) -> FactAuditResult:
    """Run heterogeneous independent peer-review fact audit (fail closed on parse/API errors)."""
    src = (source or "").strip()
    cand = (candidate or "").strip()
    if not src or src == cand:
        return FactAuditResult(audited=True, unchanged=True, strict_mode=strict_high_risk, issue="OK")

    det_ok, det_reasons, _, _ = run_deterministic_fact_guards(src, cand)
    if not det_ok:
        return FactAuditResult(
            number_binding_ok=False,
            polarity_logic_ok=False,
            term_accuracy_ok=False,
            distortion_detected=True,
            audited=True,
            strict_mode=strict_high_risk,
            issue="det_guard:" + ",".join(det_reasons[:3]),
            det_reasons=list(det_reasons),
        )

    messages = [
        {"role": "system", "content": INDEPENDENT_PEER_REVIEW_PROMPT},
        {"role": "user", "content": f"ORIGINAL:\n{src}\n\nREWRITE:\n{cand}"},
    ]
    try:
        raw = ds_client.chat(
            messages=messages,
            temperature=0.0,
            top_p=1.0,
            max_tokens=INDEPENDENT_MAX_TOKENS,
        )
        parsed = _parse_independent_json(raw)
        if not parsed:
            raw_retry = ds_client.chat(
                messages=[
                    {"role": "system", "content": INDEPENDENT_PEER_REVIEW_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"ORIGINAL:\n{src}\n\nREWRITE:\n{cand}\n\n"
                            "Return ONLY a single-line valid JSON object with strict true/false booleans."
                        ),
                    },
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=INDEPENDENT_MAX_TOKENS,
            )
            parsed = _parse_independent_json(raw_retry)
        if not parsed:
            return FactAuditResult(
                audited=False,
                strict_mode=strict_high_risk,
                distortion_detected=True,
                issue="independent_auditor_parse_failed",
                det_reasons=[],
            )
        issue_str = parsed["issue"] or "OK"
        facts_intact = bool(
            parsed["number_entity_intact"]
            and parsed["logic_polarity_intact"]
            and parsed["terminology_intact"]
        )
        fluency_ok = bool(parsed["academic_fluency_ok"])
        # Fail-closed contradiction check: if all 4 booleans are true yet issue describes a defect, reject!
        contradiction = facts_intact and fluency_ok and (not _issue_is_clean(issue_str))
        return FactAuditResult(
            number_binding_ok=parsed["number_entity_intact"],
            polarity_logic_ok=parsed["logic_polarity_intact"],
            term_accuracy_ok=parsed["terminology_intact"],
            severe_colloquial_or_broken=(not fluency_ok),
            distortion_detected=bool((not facts_intact) or contradiction),
            issue=issue_str,
            audited=True,
            strict_mode=strict_high_risk,
            det_reasons=[],
        )
    except Exception as exc:  # noqa: BLE001
        return FactAuditResult(
            audited=False,
            strict_mode=strict_high_risk,
            distortion_detected=True,
            issue=f"independent_auditor_error:{type(exc).__name__}",
            det_reasons=[],
        )


def _build_cache_only_client(base_ds: DeepSeekClient) -> Any:
    """Wrap DeepSeekClient so uncached calls fail closed without network I/O."""

    class _CacheOnlyProxy:
        model = base_ds.model
        endpoint = base_ds.endpoint
        _cache = base_ds._cache

        def chat(
            self,
            messages: list[dict[str, str]],
            temperature: float = 0.0,
            top_p: float = 1.0,
            max_tokens: int = 180,
            **_: Any,
        ) -> str:
            key = _ds_cache_key(
                model=base_ds.model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                max_tokens=max_tokens,
                endpoint=base_ds.endpoint,
            )
            rec = base_ds._cache.get(key)
            if isinstance(rec, dict) and isinstance(rec.get("content"), str):
                with base_ds._lock:
                    base_ds.session_cache_hits += 1
                return rec["content"]
            raise RuntimeError("cache_only_miss")

    return _CacheOnlyProxy()


def audit_arms(
    arm_dirs: dict[str, Path],
    *,
    max_tokens_budget: int = 600_000,
    workers: int = 8,
    cache_only: bool = False,
    model: str = "",
    auditor_mode: str = "same_critic",
    cache_path: Path | None = None,
) -> dict[str, Any]:
    """Audit all rewritten paragraphs across `arm_dirs` and return full reproducible payload."""
    mode = (auditor_mode or "same_critic").strip().lower()
    if mode not in ("same_critic", "independent_reasoner"):
        raise ValueError(f"Unsupported auditor_mode: {auditor_mode!r}")

    eff_model = (model or "").strip() or (
        INDEPENDENT_DEFAULT_MODEL if mode == "independent_reasoner" else FILTER_DEFAULT_MODEL
    )
    eff_cache_path = cache_path or (
        PROJECT_ROOT / (INDEPENDENT_DEFAULT_CACHE_REL if mode == "independent_reasoner" else FILTER_DEFAULT_CACHE_REL)
    )
    ds = DeepSeekClient(model=eff_model, max_tokens_budget=int(max_tokens_budget), cache_path=eff_cache_path)
    active_client: Any = _build_cache_only_client(ds) if cache_only else ds

    filter_std_sha = _sha256_text(FACT_CRITIC_SYSTEM_PROMPT)
    filter_strict_sha = _sha256_text(STRICT_HIGH_RISK_FACT_PROMPT)
    auditor_prompt_sha = (
        _sha256_text(INDEPENDENT_PEER_REVIEW_PROMPT) if mode == "independent_reasoner" else filter_std_sha
    )
    model_differs = eff_model.lower() != FILTER_DEFAULT_MODEL.lower()
    prompt_differs = auditor_prompt_sha not in (filter_std_sha, filter_strict_sha)
    cache_isolated = _sanitize_rel(eff_cache_path).lower() != FILTER_DEFAULT_CACHE_REL.lower()
    is_independent = bool(mode == "independent_reasoner" and model_differs and prompt_differs and cache_isolated)

    tasks: list[dict[str, Any]] = []
    arm_manifests: dict[str, dict[str, Any]] = {}
    for arm, arm_dir in arm_dirs.items():
        qa_sha, qa_cnt = compute_arm_qa_manifest_sha256(arm_dir)
        fc_enabled_docs = 0
        for qa_fp in sorted(arm_dir.glob("*_qa.json")):
            d = json.loads(qa_fp.read_text(encoding="utf-8"))
            if bool((d.get("summary") or {}).get("fact_check_enabled", False)):
                fc_enabled_docs += 1
            doc = qa_fp.stem
            suffix = f"_{arm}_qa"
            if doc.endswith(suffix):
                doc = doc[: -len(suffix)]
            elif doc.endswith("_qa"):
                doc = doc[:-3]
            for p in d.get("paragraphs") or []:
                src = (p.get("source") or "").strip()
                out = (p.get("output") or "").strip()
                if not src or src == out:
                    continue
                tasks.append(
                    {
                        "arm": arm,
                        "doc": doc,
                        "body_idx": int(p.get("body_idx", 0)),
                        "high_risk": bool(p.get("high_risk_para", False)),
                        "nli_contra": round(float(p.get("nli_contra", 0.0) or 0.0), 4),
                        "bge_sim": round(float(p.get("bge_sim", 0.0) or 0.0), 4),
                        "src": src,
                        "out": out,
                    }
                )
        arm_manifests[arm] = {
            "arm_dir": _sanitize_rel(arm_dir),
            "arm_qa_count": qa_cnt,
            "arm_qa_sha256": qa_sha,
            "arm_fact_check_enabled_docs": fc_enabled_docs,
        }

    t0 = time.perf_counter()

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        ck = _expected_ds_cache_key(ds, item["src"], item["out"], item["high_risk"], auditor_mode=mode)
        was_cached_before = ck in ds._cache
        det_ok, _, _, _ = run_deterministic_fact_guards(item["src"], item["out"])
        if mode == "independent_reasoner":
            res = audit_candidate_independent(
                item["src"],
                item["out"],
                ds_client=active_client,
                strict_high_risk=item["high_risk"],
            )
        else:
            res = audit_candidate_fidelity(
                item["src"],
                item["out"],
                ds_client=active_client,
                strict_high_risk=item["high_risk"],
            )
        verdict = "fully_clean" if res.fully_clean else ("tone_only" if res.factual_ok else "fact_fail")
        tok = _cached_entry_tokens(ds, ck) if det_ok else 0
        return {
            "arm": item["arm"],
            "doc": item["doc"],
            "body_idx": item["body_idx"],
            "high_risk": item["high_risk"],
            "nli_contra": item["nli_contra"],
            "bge_sim": item["bge_sim"],
            "det_guard_ok": bool(det_ok),
            "audited": bool(res.audited),
            "factual_ok": bool(res.factual_ok),
            "fully_clean": bool(res.fully_clean),
            "verdict": verdict,
            "number_binding_ok": bool(res.number_binding_ok),
            "polarity_logic_ok": bool(res.polarity_logic_ok),
            "term_accuracy_ok": bool(res.term_accuracy_ok),
            "severe_colloquial_or_broken": bool(res.severe_colloquial_or_broken),
            "distortion_detected": bool(res.distortion_detected),
            "det_reasons": list(res.det_reasons),
            "issue": str(res.issue),
            "cache_key": ck if det_ok else "",
            "cached_tokens": tok,
            "session_cache_hit": bool(det_ok and was_cached_before),
        }

    results: list[dict[str, Any]] = []
    if tasks:
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as ex:
            futs = [ex.submit(_run_one, it) for it in tasks]
            for fut in as_completed(futs):
                results.append(fut.result())

    elapsed = round(time.perf_counter() - t0, 2)
    arms_out: dict[str, Any] = {}
    total_active_tokens = 0
    for arm in arm_dirs.keys():
        rows = sorted(
            [r for r in results if r["arm"] == arm],
            key=lambda x: (x["doc"], x["body_idx"]),
        )
        n = len(rows)
        audited = sum(1 for r in rows if r["audited"])
        f_ok = sum(1 for r in rows if r["factual_ok"])
        clean = sum(1 for r in rows if r["fully_clean"])
        fact_fail = [r for r in rows if not r["factual_ok"]]
        tone_only = [r for r in rows if r["factual_ok"] and not r["fully_clean"]]
        severe_all = [r for r in rows if r["severe_colloquial_or_broken"]]
        severe_in_fact = [r for r in fact_fail if r["severe_colloquial_or_broken"]]
        severe_in_tone = [r for r in tone_only if r["severe_colloquial_or_broken"]]
        severe_in_clean = [r for r in rows if r["fully_clean"] and r["severe_colloquial_or_broken"]]
        assert clean + len(tone_only) + len(fact_fail) == n, "Disjoint partition invariant failed"
        assert len(severe_in_clean) == 0, "fully_clean must never contain severe_colloquial_or_broken"
        arm_tokens = sum(int(r["cached_tokens"]) for r in rows)
        arm_cache_hits = sum(1 for r in rows if r["session_cache_hit"])
        arm_new_calls = sum(1 for r in rows if r["det_guard_ok"] and not r["session_cache_hit"] and r["audited"])
        arm_new_tokens = sum(int(r["cached_tokens"]) for r in rows if not r["session_cache_hit"])
        total_active_tokens += arm_tokens
        arms_out[arm] = {
            **arm_manifests[arm],
            "rewritten_total": n,
            "audited": audited,
            "unaudited_count": n - audited,
            "factual_ok_count": f_ok,
            "factual_ok_rate": round(f_ok / max(1, n), 4),
            "fully_clean_count": clean,
            "fully_clean_rate": round(clean / max(1, n), 4),
            "fact_fail_count": len(fact_fail),
            "tone_only_count": len(tone_only),
            "severe_colloquial_count": len(severe_all),
            "severe_colloquial_in_fact_fail": len(severe_in_fact),
            "severe_colloquial_in_tone_only": len(severe_in_tone),
            "severe_colloquial_in_fully_clean": len(severe_in_clean),
            "active_cache_tokens": arm_tokens,
            "session_new_api_calls": arm_new_calls,
            "session_cache_hits": arm_cache_hits,
            "session_new_billed_tokens": arm_new_tokens,
            "fact_fail_items": [
                {k: r[k] for k in ("doc", "body_idx", "high_risk", "nli_contra", "severe_colloquial_or_broken", "issue")}
                for r in fact_fail
            ],
            "tone_only_items": [
                {k: r[k] for k in ("doc", "body_idx", "high_risk", "nli_contra", "severe_colloquial_or_broken", "issue")}
                for r in tone_only
            ],
            "severe_colloquial_items": [
                {k: r[k] for k in ("doc", "body_idx", "high_risk", "verdict", "issue")}
                for r in severe_all
            ],
            "paragraphs": [
                {k: r[k] for k in r if k != "arm"}
                for r in rows
            ],
        }

    ds_usage = ds.usage_summary()
    return {
        "schema_version": FACT_AUDIT_SCHEMA_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join(sys.argv),
        "cache_only": bool(cache_only),
        "elapsed_sec": elapsed,
        "provenance": {
            "script": "scripts/33_audit_fact_fidelity.py",
            "script_sha256": _sha256_file(Path(__file__)),
            "fact_guard_sha256": _sha256_file(PROJECT_ROOT / "src" / "fact_guard.py"),
            "auditor_mode": mode,
            "independent_auditor": is_independent,
            "independence_checks": {
                "model_differs_from_filter": model_differs,
                "prompt_differs_from_filter": prompt_differs,
                "cache_isolated_from_filter": cache_isolated,
            },
            "filter_model": FILTER_DEFAULT_MODEL,
            "filter_standard_prompt_sha256": filter_std_sha,
            "filter_strict_prompt_sha256": filter_strict_sha,
            "model": ds.model,
            "endpoint": ds.endpoint,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens_standard": INDEPENDENT_MAX_TOKENS if mode == "independent_reasoner" else 180,
            "max_tokens_strict_high_risk": INDEPENDENT_MAX_TOKENS if mode == "independent_reasoner" else 260,
            "auditor_prompt_sha256": auditor_prompt_sha,
            "standard_prompt_sha256": filter_std_sha,
            "strict_high_risk_prompt_sha256": filter_strict_sha,
            "cache_path": _sanitize_rel(ds.cache_path),
        },
        "set_definitions": {
            "disjoint_partition": "rewritten_total == fully_clean_count + tone_only_count + fact_fail_count",
            "factual_ok_relation": "factual_ok_count == fully_clean_count + tone_only_count",
            "severe_colloquial_relation": (
                "severe_colloquial_count == severe_colloquial_in_fact_fail + severe_colloquial_in_tone_only "
                "(severe_colloquial_or_broken can overlap with fact_fail or tone_only, and is strictly 0 inside fully_clean)"
            ),
        },
        "active_cache_tokens_total": total_active_tokens,
        "token_accounting": {
            "active_cache_tokens_total": total_active_tokens,
            "session_api_calls": int(ds_usage.get("session_api_calls", 0) or 0),
            "session_cache_hits": int(ds_usage.get("session_cache_hits", 0) or 0),
            "session_billed_tokens": int(ds_usage.get("session_total_tokens", 0) or 0),
            "cached_original_tokens": max(0, total_active_tokens - int(ds_usage.get("session_total_tokens", 0) or 0)),
        },
        "session_deepseek_usage": ds_usage,
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Versioned DeepSeek LLM Fact Fidelity Auditor (Gate 8)")
    parser.add_argument("--root-dir", type=str, required=True, help="Root benchmark directory containing arm_<tag>/ subdirs")
    parser.add_argument("--arms", nargs="+", required=True, help="Arm tags to audit (e.g. v5 v64_ckpt50)")
    parser.add_argument("--out", type=str, required=True, help="Output JSON report path")
    parser.add_argument("--max-tokens-budget", type=int, default=600_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-only", action="store_true", help="Use cached DeepSeek results only; fail closed on cache miss (0 API cost)")
    parser.add_argument(
        "--auditor-mode",
        choices=["independent_reasoner", "same_critic"],
        default="independent_reasoner",
        help="Auditor mode: independent_reasoner (heterogeneous deepseek-reasoner + independent prompt/cache, required for --with-fact-check Gate 8) | same_critic (legacy deepseek-chat fact_guard reproducibility)",
    )
    parser.add_argument("--model", type=str, default="", help="Optional model override (default: deepseek-reasoner for independent_reasoner, deepseek-chat for same_critic)")
    parser.add_argument("--cache-path", type=str, default="", help="Optional cache JSONL override")
    args = parser.parse_args()

    root = Path(args.root_dir)
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    arm_dirs: dict[str, Path] = {}
    for tag in args.arms:
        ad = root / f"arm_{tag}"
        if not ad.is_dir():
            raise FileNotFoundError(f"Missing arm directory: {ad}")
        arm_dirs[tag] = ad

    cp = Path(args.cache_path) if args.cache_path else None
    if cp is not None and not cp.is_absolute():
        cp = PROJECT_ROOT / cp

    payload = audit_arms(
        arm_dirs,
        max_tokens_budget=int(args.max_tokens_budget),
        workers=int(args.workers),
        cache_only=bool(args.cache_only),
        model=str(args.model),
        auditor_mode=str(args.auditor_mode),
        cache_path=cp,
    )

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    prov = payload["provenance"]
    ta = payload["token_accounting"]
    print(
        f"=== DeepSeek Fact Fidelity Audit ({payload['schema_version']}, mode={prov['auditor_mode']}, "
        f"independent={prov['independent_auditor']}, model={prov['model']}, cache_only={payload['cache_only']}) ===",
        flush=True,
    )
    print(
        f"Tokens: active_cache_total={ta['active_cache_tokens_total']:,} | "
        f"session_new={ta['session_billed_tokens']:,} ({ta['session_api_calls']} calls) + "
        f"cache_hits={ta['session_cache_hits']} (cached_orig={ta['cached_original_tokens']:,})",
        flush=True,
    )
    for tag, s in payload["arms"].items():
        print(
            f"  {tag:10s} | audited={s['audited']:2d}/{s['rewritten_total']:2d} "
            f"| factual_ok={s['factual_ok_count']:2d}/{s['rewritten_total']:2d} ({s['factual_ok_rate']*100:5.1f}%) "
            f"| fully_clean={s['fully_clean_count']:2d}/{s['rewritten_total']:2d} ({s['fully_clean_rate']*100:5.1f}%) "
            f"| fact_fail={s['fact_fail_count']} tone_only={s['tone_only_count']} "
            f"| severe={s['severe_colloquial_count']} (in_fact={s['severe_colloquial_in_fact_fail']}, in_tone={s['severe_colloquial_in_tone_only']}) "
            f"| active_tok={s['active_cache_tokens']:,} (new={s['session_new_billed_tokens']:,}, hits={s['session_cache_hits']})",
            flush=True,
        )


if __name__ == "__main__":
    main()
