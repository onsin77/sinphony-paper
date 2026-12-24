"""Sinphony Paper — GitHub Release Packager & Privacy/Secret Gate.

Builds clean, ready-to-publish GitHub Release artifacts in `dist/github_release/`:
1. `sinphony-paper-v1.6-source.zip`          — Clean repository source bundle (0 secrets, 0 personal paths, POSIX +x bits preserved)
2. `sinphony-paper-v1.6-lora-v64-ckpt50.zip` — Local Qwen3-4B V6.4-ckpt50 de-fingerprinting LoRA (~59 MB)
3. `sinphony-paper-v1.6-proxy-v6.zip`        — Local V6 cross-discipline Zhuque-distilled proxy detector (~930 MB)
4. `SHA256SUMS.txt`                          — SHA-256 checksums for every zip asset
5. `RELEASE_NOTES.md`                        — Ready-to-paste GitHub Release markdown notes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

VERSION_TAG = "v1.6.1"
FULL_VERSION = "v1.6.1"

SOURCE_ROOT_FILES = [
    ".env.example",
    ".gitignore",
    "COMPLIANCE.md",
    "LICENSE",
    "README.md",
    "README_RELEASE.md",
    "launch_sinphony.ps1",
    "launch_sinphony.sh",
    "pyproject.toml",
    "requirements-lock.txt",
    "run_deaigc.ps1",
]

SOURCE_DIRS = ["app", "configs", "docs", "scripts", "src", "tests"]

EXCLUDED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".git", ".venv", ".cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".pyd", ".tmp", ".log"}

TEXT_AUDIT_SUFFIXES = {".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".ps1", ".sh", ".html", ".css", ".js", ".json", ".example"}

FORBIDDEN_PATTERNS = [
    ("personal_windows_path", re.compile(r"C:\\+Users\\+20135|D:\\+fornow|D:/fornow", re.IGNORECASE)),
    ("wechat_path", re.compile(r"xwechat_files|wxid_[a-zA-Z0-9_]+", re.IGNORECASE)),
    ("student_pii", re.compile(r"沈毅辉|吴景睿")),
    ("live_api_key", re.compile(r"(?<![A-Za-z0-9_-])sk-[A-Za-z0-9]{20,}")),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_source_files(project_root: Path) -> list[Path]:
    files: list[Path] = []
    for name in SOURCE_ROOT_FILES:
        p = project_root / name
        if p.is_file():
            files.append(p)
    for dname in SOURCE_DIRS:
        d = project_root / dname
        if not d.is_dir():
            continue
        for fp in sorted(d.rglob("*")):
            if not fp.is_file():
                continue
            if any(part in EXCLUDED_DIR_NAMES for part in fp.parts):
                continue
            if fp.suffix.lower() in EXCLUDED_SUFFIXES:
                continue
            files.append(fp)
    return sorted(set(files))


def audit_source_files(files: list[Path], project_root: Path) -> list[str]:
    """Fail-closed audit verifying zero personal paths, PII, or live API keys leak into GitHub source."""
    findings: list[str] = []
    for fp in files:
        rel = fp.relative_to(project_root).as_posix()
        if fp.name == ".env":
            findings.append(f"FORBIDDEN FILE: {rel}")
            continue
        if fp.suffix.lower() not in TEXT_AUDIT_SUFFIXES and fp.name not in (".gitignore", "LICENSE"):
            continue
        if rel == "scripts/pack_github_release.py":
            # Contains regex literal definitions themselves
            continue
        text = fp.read_text(encoding="utf-8", errors="replace")
        for label, pat in FORBIDDEN_PATTERNS:
            m = pat.search(text)
            if m:
                findings.append(f"[{label}] {rel}: matched {m.group(0)!r}")
    return findings


def pack_source_zip(project_root: Path, out_zip: Path) -> tuple[int, list[str]]:
    files = collect_source_files(project_root)
    violations = audit_source_files(files, project_root)
    if violations:
        raise RuntimeError("Privacy/secret audit FAILED:\n  - " + "\n  - ".join(violations))

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fp in files:
            arcname = fp.relative_to(project_root).as_posix()
            # R-17: Preserve POSIX executable bits (+x) on shell scripts even when packed on Windows!
            zi = zipfile.ZipInfo.from_file(fp, arcname=arcname)
            zi.create_system = 3  # Unix
            mode = 0o100755 if fp.suffix.lower() == ".sh" else 0o100644
            zi.external_attr = (mode & 0xFFFF) << 16
            zi.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(zi, fp.read_bytes())
    return len(files), [fp.relative_to(project_root).as_posix() for fp in files]


def pack_checkpoint_dir(
    project_root: Path,
    rel_dir: str,
    out_zip: Path,
    compress_large_tensors: bool = False,
) -> int:
    target = project_root / rel_dir
    if not target.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {target}")
    files = sorted(fp for fp in target.rglob("*") if fp.is_file())
    if not files:
        raise RuntimeError(f"Checkpoint directory is empty: {target}")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w") as zf:
        for fp in files:
            arcname = fp.relative_to(project_root).as_posix()
            # Neural weights (.safetensors) are high-entropy; ZIP_STORED packs/unpacks 5-10x faster
            is_large_tensor = fp.suffix.lower() in (".safetensors", ".bin") and fp.stat().st_size > 80 * 1024 * 1024
            comp = zipfile.ZIP_DEFLATED if (compress_large_tensors or not is_large_tensor) else zipfile.ZIP_STORED
            zf.write(fp, arcname=arcname, compress_type=comp)
    return len(files)


def write_release_notes(out_dir: Path, checksums: list[tuple[str, str, float]]) -> Path:
    rows = "\n".join(
        f"| `{fname}` | {size_mb:.1f} MB | `{digest[:16]}...` |" for fname, digest, size_mb in checksums
    )
    notes = rf"""# 🌸 Sinphony Paper {FULL_VERSION} — V5 Clean Default + v6.4.3 Hardening & Fail-Closed Governance Release

**Sinphony Paper** 是一款面向中文学术论文的可追溯降 AIGC、事实核查与腾讯朱雀闭环审核工作台，内置**简洁粉色系本地 Web 可视化界面**，用户在本地填写自己的 **DeepSeek** 与 **腾讯朱雀** API Key 即可开箱使用。

## 本次发布亮点（v1.6.1，严格恪守 Fail-Closed 晋级治理）

- **默认生产权重严格维持 `V5 Clean`（`HOLD_DEFAULT_V5`）**：
  - 依据独立审计（`V6_4_2_AUDIT_REPORT.txt`），虽然实验候选 `V6.4-ckpt50 + V6 Proxy` 在 `v6.4.1` 纯本地 9 篇盲测拿下 9/9 篇官方腾讯朱雀 `0.00%`（对比 V5 `1.19%`），但在异构独立 `deepseek-reasoner` 事实审计及单一 Run Gate 1–8 全通标准下尚未出现 `verdict=PROMOTE_ELIGIBLE` 产物，因此 `v1.6.1` 将生产默认权重严格回退并锁定在 `V5 Clean`（取代此前提前切换默认权重的 `v1.6.0`），并给 `pack_github_release.py` 增加硬性 Fail-Closed 打包门禁。
  - 开发者/进阶用户仍可通过显式传入 `--gguf-path` / `--proxy-dir` / `--local-lora` 试用实验候选 `V6.4-ckpt50 + V6 Proxy`。
- **`v6.4.3` 真实质量与防错加固（对 V5 与实验候选全线生效）**：
  - **公式编号刚性保护（`EQ_REF`）**：修复 `PlaceholderGuard` 将 `公式(4)`、`式(1)和(2)` 等学术公式引用误当普通序号跳过的问题，杜绝改写丢失公式编号；
  - **审稿级事实守卫加固**：升级 `src/fact_guard.py` 明确拦截程度拔高（如“缓解→解决”“可能→必然”“较早→最早”）、概念偷换（如“归一化≠标准化”“递延所得税负债≠递延所得税”）及语法/错字缺陷，并新增 `--fact-critic-model deepseek-reasoner` 可选高精度推理审稿模式；
  - **风险分层 NLI 守卫（`v6.4.1`）+ 本地引擎只读事实核查修复（`v6.4.2`）**：低/中/高风险段分层限制 NLI 矛盾上限，`--engine local` 启用事实核查时保持 100% 本地生成 + 只读 DeepSeek 事实把关 + Phase 4b 低温度本地自修复（传 `--no-fact-check` 则保持 100% 离线零外发）。
- **异构独立 Gate 8 审计与透明计费**：`scripts/33_audit_fact_fidelity.py` 默认使用 `deepseek-reasoner` + 独立对抗式审稿提示词 + 独立缓存文件，杜绝同裁判循环自洽，并严格分列“激活缓存原计费 vs 本次新增 API 消耗”。

## 发布资产清单（请上传至 GitHub Release）

| 文件名 | 体积 | SHA-256（前 16 位） |
|---|---:|---|
{rows}

完整校验值见附件 `SHA256SUMS.txt`。

## 用户安装步骤

1. 克隆仓库并安装环境：
   ```powershell
   git clone https://github.com/Onsin77/sinphony-paper.git
   cd sinphony-paper
   .\scripts\setup_windows_uv.ps1
   ```
2. 一键在线下载并校验安装生产默认 V5 Clean 模型权重（兼容旧版 `v1.5` V5 权重）：
   ```powershell
   .\.venv\Scripts\python.exe scripts\install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.1
   ```
3. （可选，推荐 8GB 显卡提速）本地导出 `Q8_0` / `Q6_K` GGUF：
   ```powershell
   .\.venv\Scripts\python.exe scripts\export_v5_gguf.py --quants Q8_0 Q6_K
   ```
4. 启动可视化界面并在右上角填入您自己的 DeepSeek 与腾讯朱雀 API Key：
   ```powershell
   .\launch_sinphony.ps1
   ```"""
    notes_path = out_dir / "RELEASE_NOTES.md"
    notes_path.write_text(notes, encoding="utf-8")
    return notes_path


def verify_promotion_artifact(
    artifact_path: Path,
    *,
    expected_candidate: str = "v64_ckpt50",
    expected_pipeline_code_sha256: str = "",
) -> tuple[bool, list[str], dict[str, object]]:
    """Fail-closed verification that a single unified-fair artifact passed ALL Gate 1–8 (`PROMOTE_ELIGIBLE`)."""
    reasons: list[str] = []
    if not artifact_path or not artifact_path.is_file():
        return False, [f"promotion_artifact_missing:{artifact_path}"], {}
    try:
        data = json.loads(artifact_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return False, [f"promotion_artifact_unreadable:{type(exc).__name__}"], {}
    overall = data.get("overall") if isinstance(data, dict) and isinstance(data.get("overall"), dict) else data
    if not isinstance(overall, dict):
        return False, ["promotion_artifact_invalid_schema"], {}
    if str(overall.get("verdict") or "") != "PROMOTE_ELIGIBLE":
        reasons.append(f"verdict_not_promote_eligible:{overall.get('verdict')}")
    pg = overall.get("promotion_gates")
    if not isinstance(pg, dict) or pg.get("all_passed") is not True:
        failed = pg.get("failed_gates") if isinstance(pg, dict) else ["missing_promotion_gates"]
        reasons.append(f"gates_not_all_passed:{failed}")
    cand = str(overall.get("primary_candidate") or "")
    if expected_candidate and cand != expected_candidate:
        reasons.append(f"candidate_mismatch:{cand}!={expected_candidate}")
    if expected_pipeline_code_sha256:
        rec_sha = str(overall.get("pipeline_code_sha256") or "")
        if rec_sha != expected_pipeline_code_sha256:
            reasons.append("pipeline_code_sha256_mismatch")
    if bool(overall.get("with_fact_check", False)):
        arms = overall.get("arms") or {}
        cand_arm = arms.get(expected_candidate) if isinstance(arms, dict) else None
        fa = (cand_arm or {}).get("fact_fidelity_audit") if isinstance(cand_arm, dict) else None
        if not isinstance(fa, dict) or fa.get("independent_auditor") is not True:
            reasons.append("non_independent_fact_audit_under_fact_check")
    summary = {
        "artifact": str(artifact_path),
        "verdict": overall.get("verdict"),
        "primary_candidate": cand,
        "engine": overall.get("engine"),
        "mode": overall.get("mode"),
        "with_fact_check": bool(overall.get("with_fact_check", False)),
        "pipeline_code_sha256": overall.get("pipeline_code_sha256"),
    }
    return (len(reasons) == 0), reasons, summary


def build_release_bundle(
    project_root: Path = PROJECT_ROOT,
    out_dir: Path | None = None,
    include_weights: bool = True,
    promotion_artifact: Path | None = None,
    legacy_v5: bool = False,
) -> dict[str, object]:
    target_dir = out_dir or (project_root / "dist" / "github_release")
    target_dir.mkdir(parents=True, exist_ok=True)

    # Fail-closed release gate: packaging promoted non-V5 default weights REQUIRES a verified PROMOTE_ELIGIBLE artifact!
    promo_summary: dict[str, object] = {}
    if include_weights and not legacy_v5:
        if promotion_artifact is None:
            raise RuntimeError(
                "Fail-closed release gate: packaging promoted V6.4-ckpt50 weights requires "
                "--promotion-artifact pointing to a single-run verdict=PROMOTE_ELIGIBLE JSON "
                "(or pass --legacy-v5 to pack baseline V5 Clean weights / --source-only for source zip)."
            )
        from scripts.release_deaigc import compute_pipeline_code_sha256

        ok_promo, promo_reasons, promo_summary = verify_promotion_artifact(
            promotion_artifact,
            expected_candidate="v64_ckpt50",
            expected_pipeline_code_sha256=compute_pipeline_code_sha256(),
        )
        if not ok_promo:
            raise RuntimeError(
                "Fail-closed release gate REJECTED promotion artifact "
                f"{promotion_artifact}: {', '.join(promo_reasons)}"
            )

    assets: list[tuple[str, Path]] = []

    src_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-source.zip"
    n_src, _ = pack_source_zip(project_root, src_zip)
    print(f"[Pack] {src_zip.name}: {n_src} clean source files ({src_zip.stat().st_size / 1024:.1f} KB)", flush=True)
    assets.append((src_zip.name, src_zip))

    if include_weights:
        if legacy_v5:
            lora_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-lora-v5-clean.zip"
            n_lora = pack_checkpoint_dir(project_root, "checkpoints/dpo_qwen3_4b_v5_clean/final_lora", lora_zip)
            print(f"[Pack] {lora_zip.name}: {n_lora} files ({lora_zip.stat().st_size / (1024*1024):.1f} MB)", flush=True)
            assets.append((lora_zip.name, lora_zip))

            proxy_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-proxy-v5-clean.zip"
            n_proxy = pack_checkpoint_dir(project_root, "checkpoints/vip_proxy_qwen05b_v5_clean/best", proxy_zip)
            print(f"[Pack] {proxy_zip.name}: {n_proxy} files ({proxy_zip.stat().st_size / (1024*1024):.1f} MB)", flush=True)
            assets.append((proxy_zip.name, proxy_zip))
        else:
            lora_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-lora-v64-ckpt50.zip"
            n_lora = pack_checkpoint_dir(project_root, "checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora", lora_zip)
            print(f"[Pack] {lora_zip.name}: {n_lora} files ({lora_zip.stat().st_size / (1024*1024):.1f} MB)", flush=True)
            assets.append((lora_zip.name, lora_zip))

            proxy_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-proxy-v6.zip"
            n_proxy = pack_checkpoint_dir(project_root, "checkpoints/vip_proxy_qwen05b_v6/best", proxy_zip)
            print(f"[Pack] {proxy_zip.name}: {n_proxy} files ({proxy_zip.stat().st_size / (1024*1024):.1f} MB)", flush=True)
            assets.append((proxy_zip.name, proxy_zip))

    checksum_rows: list[tuple[str, str, float]] = []
    manifest_lines: list[str] = []
    for fname, fp in assets:
        digest = sha256_file(fp)
        size_mb = fp.stat().st_size / (1024 * 1024)
        checksum_rows.append((fname, digest, size_mb))
        manifest_lines.append(f"{digest}  {fname}")

    sha_path = target_dir / "SHA256SUMS.txt"
    sha_path.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    notes_path = write_release_notes(target_dir, checksum_rows)
    print(f"[Pack] Wrote {sha_path.name} and {notes_path.name}", flush=True)

    return {
        "out_dir": str(target_dir),
        "assets": [{"name": n, "sha256": d, "size_mb": round(s, 2)} for n, d, s in checksum_rows],
        "sha256_file": str(sha_path),
        "release_notes": str(notes_path),
        "promotion_verified": promo_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Sinphony Paper for GitHub Release")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory (default: dist/github_release)")
    parser.add_argument("--source-only", action="store_true", help="Only package source zip (skip model weights)")
    parser.add_argument(
        "--promotion-artifact",
        type=str,
        default="",
        help="Path to single-run unified-fair JSON with verdict=PROMOTE_ELIGIBLE (required for promoted non-V5 weight packaging)",
    )
    parser.add_argument(
        "--legacy-v5",
        action="store_true",
        help="Package baseline V5 Clean weights instead of promoted candidate",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    promo_p = Path(args.promotion_artifact) if args.promotion_artifact else None
    if promo_p is not None and not promo_p.is_absolute():
        promo_p = PROJECT_ROOT / promo_p
    build_release_bundle(
        PROJECT_ROOT,
        out_dir=out_dir,
        include_weights=not args.source_only,
        promotion_artifact=promo_p,
        legacy_v5=bool(args.legacy_v5),
    )


if __name__ == "__main__":
    main()
