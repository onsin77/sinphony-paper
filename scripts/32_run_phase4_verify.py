"""Reproducible Phase 4 Verification Script (Full Regression + Privacy Gate + Qualitative Audit).

Runs:
1. Full pytest suite (`pytest -q`) with exact passed/failed counts.
2. Source privacy & secret gate via `scripts/pack_github_release.py`.
3. Optional arm qualitative audit (`hallucinated_en_paras`, `spurious_cjk_space_paras`,
   NLI distribution) via `scripts/30_eval_v6_blind_benchmark.py`.

Writes a structured JSON artifact (e.g. `reports/v63/phase4_verification.json`) that can
be passed directly to `scripts/30_eval_v6_blind_benchmark.py --phase4-json ...` so that
Gate 7 and the final promotion verdict are computed automatically and reproducibly.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _load_module(name: str, rel_path: str) -> Any:
    p = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _get_git_provenance() -> dict[str, Any]:
    head_short = _get_git_head()
    head_full = "unknown"
    dirty = None
    dirty_count = None
    try:
        head_full = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        pass
    try:
        st = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(PROJECT_ROOT),
            text=True,
            stderr=subprocess.DEVNULL,
        )
        lines = [ln for ln in st.splitlines() if ln.strip()]
        dirty = len(lines) > 0
        dirty_count = len(lines)
    except Exception:
        pass
    return {
        "git_head": head_short,
        "git_head_full": head_full,
        "git_dirty": dirty,
        "git_dirty_files_count": dirty_count,
    }


_CORE_CODE_FILES = (
    "scripts/release_deaigc.py",
    "scripts/30_eval_v6_blind_benchmark.py",
    "scripts/32_run_phase4_verify.py",
    "scripts/33_audit_fact_fidelity.py",
    "src/auto_deaigc_engine.py",
    "src/placeholder_guard.py",
    "src/fact_guard.py",
    "src/local_llm_backend.py",
    "src/metrics.py",
    "src/zhuque_client.py",
    "tests/test_pipeline.py",
)


def compute_code_hashes() -> dict[str, Any]:
    files_sha: dict[str, str] = {}
    combined = hashlib.sha256()
    for rel in _CORE_CODE_FILES:
        fp = PROJECT_ROOT / rel
        if fp.is_file():
            digest = hashlib.sha256(fp.read_bytes()).hexdigest()
            files_sha[rel] = digest
            combined.update(f"{rel}:{digest}\n".encode("utf-8"))
    rel_mod = _load_module("release_deaigc_fp_mod", "scripts/release_deaigc.py")
    return {
        "code_sha256": combined.hexdigest(),
        "pipeline_code_sha256": rel_mod.compute_pipeline_code_sha256(),
        "pipeline_gate_version": getattr(rel_mod, "PIPELINE_GATE_VERSION", ""),
        "core_files_sha256": files_sha,
    }


def compute_arm_qa_manifest_sha256(arm_dir: Path) -> tuple[str, int, dict[str, str]]:
    """Deterministic full SHA-256 manifest over all `*_qa.json` files inside `arm_dir`."""
    if not arm_dir.is_dir():
        return "", 0, {}
    qa_files = sorted(arm_dir.glob("*_qa.json"))
    if not qa_files:
        return "", 0, {}
    per_file: dict[str, str] = {}
    combined = hashlib.sha256()
    for fp in qa_files:
        digest = hashlib.sha256(fp.read_bytes()).hexdigest()
        per_file[fp.name] = digest
        combined.update(f"{fp.name}:{digest}\n".encode("utf-8"))
    return combined.hexdigest(), len(qa_files), per_file


def _sanitize_rel(p: Path) -> str:
    try:
        return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except Exception:
        return p.name


def run_pytest_suite(test_target: str = "") -> dict[str, Any]:
    cmd = [sys.executable, "-m", "pytest", "-q"]
    if test_target:
        cmd.append(test_target)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    elapsed = round(time.perf_counter() - t0, 2)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    m_pass = re.search(r"(\d+)\s+passed", combined)
    m_fail = re.search(r"(\d+)\s+failed", combined)
    m_err = re.search(r"(\d+)\s+error", combined)
    passed_cnt = int(m_pass.group(1)) if m_pass else 0
    failed_cnt = (int(m_fail.group(1)) if m_fail else 0) + (int(m_err.group(1)) if m_err else 0)
    ok = (proc.returncode == 0) and (passed_cnt > 0) and (failed_cnt == 0)
    return {
        "full_pytest_passed": ok,
        "pytest_returncode": int(proc.returncode),
        "pytest_passed_count": passed_cnt,
        "pytest_failed_count": failed_cnt,
        "pytest_elapsed_sec": elapsed,
        "pytest_tail": combined.strip().splitlines()[-8:],
    }


def run_privacy_gate() -> dict[str, Any]:
    pkg = _load_module("pack_github_release_mod", "scripts/pack_github_release.py")
    files = pkg.collect_source_files(PROJECT_ROOT)
    violations = pkg.audit_source_files(files, PROJECT_ROOT)
    return {
        "privacy_gate_source_files_scanned": len(files),
        "privacy_gate_violations": len(violations),
        "privacy_gate_findings": violations[:20],
    }


def run_arm_qualitative_audit(arm_dir: Path, cand_tag: str) -> dict[str, Any]:
    eval30 = _load_module("eval30_qual_mod", "scripts/30_eval_v6_blind_benchmark.py")
    qual = eval30.audit_arm_qualitative(arm_dir)
    qa_sha, qa_cnt, qa_map = compute_arm_qa_manifest_sha256(arm_dir)
    spurious = int(qual.get("spurious_cjk_space_paras", 0))
    halluc_en = int(qual.get("hallucinated_en_paras", 0))
    qual_ok = (qa_cnt > 0) and (spurious == 0) and (halluc_en == 0)
    return {
        "arm_dir": _sanitize_rel(arm_dir),
        "arm_qa_count": qa_cnt,
        "arm_qa_sha256": qa_sha,
        "arm_qa_files_sha256": qa_map,
        "qualitative_audit_status": "passed" if qual_ok else ("no_qa_files" if qa_cnt == 0 else "failed"),
        "qualitative_audit_passed": qual_ok,
        f"{cand_tag}_qualitative_audit": qual,
        f"{cand_tag}_qualitative_spurious_cjk_spaces": spurious,
        f"{cand_tag}_qualitative_hallucinated_en_paras": halluc_en,
    }


def run_phase4_verify(
    *,
    cand_tag: str = "v63",
    arm_dir: str | Path = "",
    test_target: str = "",
    skip_pytest: bool = False,
    skip_arm_audit: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cand_tag": cand_tag,
        "command": " ".join(sys.argv),
    }
    result.update(_get_git_provenance())
    result.update(compute_code_hashes())
    if skip_pytest:
        result.update(
            {
                "full_pytest_passed": False,
                "pytest_returncode": -1,
                "pytest_passed_count": 0,
                "pytest_failed_count": 0,
                "pytest_elapsed_sec": 0.0,
                "pytest_tail": ["skipped_by_caller"],
            }
        )
    else:
        result.update(run_pytest_suite(test_target))
    result.update(run_privacy_gate())

    if skip_arm_audit:
        result.update(
            {
                "arm_dir": "",
                "arm_qa_count": 0,
                "arm_qa_sha256": "",
                "qualitative_audit_status": "skipped_by_flag",
                "qualitative_audit_passed": False,
                f"{cand_tag}_qualitative_spurious_cjk_spaces": None,
                f"{cand_tag}_qualitative_hallucinated_en_paras": None,
            }
        )
    else:
        arm_str = str(arm_dir or "").strip()
        if not arm_str:
            result.update(
                {
                    "arm_dir": "",
                    "arm_qa_count": 0,
                    "arm_qa_sha256": "",
                    "arm_dir_error": "Missing required --arm-dir (fail-closed)",
                    "qualitative_audit_status": "missing_arm_dir",
                    "qualitative_audit_passed": False,
                    f"{cand_tag}_qualitative_spurious_cjk_spaces": None,
                    f"{cand_tag}_qualitative_hallucinated_en_paras": None,
                }
            )
        else:
            arm_p = Path(arm_str)
            if not arm_p.is_absolute():
                arm_p = PROJECT_ROOT / arm_p
            if arm_p.is_dir():
                result.update(run_arm_qualitative_audit(arm_p, cand_tag))
            else:
                result.update(
                    {
                        "arm_dir": _sanitize_rel(arm_p),
                        "arm_qa_count": 0,
                        "arm_qa_sha256": "",
                        "arm_dir_error": f"Directory not found: {_sanitize_rel(arm_p)}",
                        "qualitative_audit_status": "arm_dir_not_found",
                        "qualitative_audit_passed": False,
                        f"{cand_tag}_qualitative_spurious_cjk_spaces": None,
                        f"{cand_tag}_qualitative_hallucinated_en_paras": None,
                    }
                )

    result["all_phase4_gates_passed"] = bool(
        result.get("full_pytest_passed") is True
        and int(result.get("privacy_gate_violations", 1)) == 0
        and result.get("qualitative_audit_passed") is True
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Phase 4 Verification (pytest + privacy + qualitative audit)")
    parser.add_argument("--out", type=str, required=True, help="Output JSON report path (e.g. reports/v63/phase4_verification.json)")
    parser.add_argument("--cand-tag", type=str, default="v63", help="Candidate tag prefix for qualitative keys")
    parser.add_argument("--arm-dir", type=str, default="", help="Arm QA directory to run qualitative audit on (required unless --skip-arm-audit; fail-closed if missing)")
    parser.add_argument("--test-target", type=str, default="", help="Optional pytest target (default: full suite)")
    parser.add_argument("--skip-arm-audit", action="store_true", help="Explicitly skip arm audit (sets all_phase4_gates_passed=False)")
    args = parser.parse_args()

    result = run_phase4_verify(
        cand_tag=args.cand_tag,
        arm_dir=args.arm_dir,
        test_target=args.test_target,
        skip_arm_audit=bool(args.skip_arm_audit),
    )

    out_p = Path(args.out)
    if not out_p.is_absolute():
        out_p = PROJECT_ROOT / out_p
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not result["all_phase4_gates_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
