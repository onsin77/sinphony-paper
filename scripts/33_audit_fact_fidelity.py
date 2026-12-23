"""Versioned, Reproducible DeepSeek LLM Fact Fidelity Auditor (Gate 8).

Audits every rewritten paragraph across one or more unified-fair benchmark arm directories
using `src.fact_guard.audit_candidate_fidelity` (read-only, temperature=0.0, disk-cached in
`reports/deepseek_cache.jsonl`).

Records full provenance for independent auditing:
- Script SHA-256, `src/fact_guard.py` SHA-256, exact system prompt SHA-256s, model/decoding params.
- Per-arm QA manifest SHA-256 (`arm_qa_sha256`, matching `32_run_phase4_verify.py` & `30_eval`).
- Explicit disjoint partition & set relationships:
    * `rewritten_total == fully_clean_count + tone_only_count + fact_fail_count`
    * `factual_ok_count == fully_clean_count + tone_only_count`
    * `severe_colloquial_count == severe_colloquial_in_fact_fail + severe_colloquial_in_tone_only`
      (and `severe_colloquial_in_fully_clean == 0` by definition).
- Complete per-paragraph verdict records (both PASS and FAIL) with exact DeepSeek cache key
  and token accounting (`active_cache_tokens` + `session_deepseek_usage`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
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


def _expected_ds_cache_key(ds: DeepSeekClient, source: str, candidate: str, strict_high_risk: bool) -> str:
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


def _build_cache_only_client(base_ds: DeepSeekClient) -> Any:
    """Wrap DeepSeekClient so uncached calls fail closed without network I/O."""

    class _CacheOnlyProxy:
        model = base_ds.model
        endpoint = base_ds.endpoint
        _cache = base_ds._cache

        def chat(self, messages: list[dict[str, str]], temperature: float = 0.0, top_p: float = 1.0, max_tokens: int = 180, **_: Any) -> str:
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
    model: str = "deepseek-chat",
) -> dict[str, Any]:
    """Audit all rewritten paragraphs across `arm_dirs` and return full reproducible payload."""
    ds = DeepSeekClient(model=model, max_tokens_budget=int(max_tokens_budget))
    active_client: Any = _build_cache_only_client(ds) if cache_only else ds

    tasks: list[dict[str, Any]] = []
    arm_manifests: dict[str, dict[str, Any]] = {}
    for arm, arm_dir in arm_dirs.items():
        qa_sha, qa_cnt = compute_arm_qa_manifest_sha256(arm_dir)
        arm_manifests[arm] = {
            "arm_dir": _sanitize_rel(arm_dir),
            "arm_qa_count": qa_cnt,
            "arm_qa_sha256": qa_sha,
        }
        for qa_fp in sorted(arm_dir.glob("*_qa.json")):
            d = json.loads(qa_fp.read_text(encoding="utf-8"))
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

    t0 = time.perf_counter()

    def _run_one(item: dict[str, Any]) -> dict[str, Any]:
        ck = _expected_ds_cache_key(ds, item["src"], item["out"], item["high_risk"])
        det_ok, _, _, _ = run_deterministic_fact_guards(item["src"], item["out"])
        res: FactAuditResult = audit_candidate_fidelity(
            item["src"],
            item["out"],
            ds_client=active_client,
            strict_high_risk=item["high_risk"],
        )
        verdict = "fully_clean" if res.fully_clean else ("tone_only" if res.factual_ok else "fact_fail")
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
            "cached_tokens": _cached_entry_tokens(ds, ck) if det_ok else 0,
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
            "model": ds.model,
            "endpoint": ds.endpoint,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens_standard": 180,
            "max_tokens_strict_high_risk": 260,
            "standard_prompt_sha256": _sha256_text(FACT_CRITIC_SYSTEM_PROMPT),
            "strict_high_risk_prompt_sha256": _sha256_text(STRICT_HIGH_RISK_FACT_PROMPT),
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
        "session_deepseek_usage": ds.usage_summary(),
        "arms": arms_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Versioned DeepSeek LLM Fact Fidelity Auditor (Gate 8)")
    parser.add_argument("--root-dir", type=str, required=True, help="Root benchmark directory containing arm_<tag>/ subdirs")
    parser.add_argument("--arms", nargs="+", required=True, help="Arm tags to audit (e.g. v5 v5_v6p v6 v62 v63 v64)")
    parser.add_argument("--out", type=str, required=True, help="Output JSON report path")
    parser.add_argument("--max-tokens-budget", type=int, default=600_000)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache-only", action="store_true", help="Use cached DeepSeek results only; fail closed on cache miss (0 API cost)")
    parser.add_argument("--model", type=str, default="deepseek-chat")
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

    payload = audit_arms(
        arm_dirs,
        max_tokens_budget=int(args.max_tokens_budget),
        workers=int(args.workers),
        cache_only=bool(args.cache_only),
        model=str(args.model),
    )

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== DeepSeek Fact Fidelity Audit ({payload['schema_version']}, cache_only={payload['cache_only']}) ===", flush=True)
    print(f"Active cached tokens: {payload['active_cache_tokens_total']:,} | Session usage: {payload['session_deepseek_usage']}", flush=True)
    for tag, s in payload["arms"].items():
        print(
            f"  {tag:10s} | audited={s['audited']:2d}/{s['rewritten_total']:2d} "
            f"| factual_ok={s['factual_ok_count']:2d}/{s['rewritten_total']:2d} ({s['factual_ok_rate']*100:5.1f}%) "
            f"| fully_clean={s['fully_clean_count']:2d}/{s['rewritten_total']:2d} ({s['fully_clean_rate']*100:5.1f}%) "
            f"| fact_fail={s['fact_fail_count']} tone_only={s['tone_only_count']} "
            f"| severe={s['severe_colloquial_count']} (in_fact={s['severe_colloquial_in_fact_fail']}, in_tone={s['severe_colloquial_in_tone_only']}) "
            f"| tokens={s['active_cache_tokens']:,}",
            flush=True,
        )


if __name__ == "__main__":
    main()
