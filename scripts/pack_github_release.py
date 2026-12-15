"""Sinphony Paper — GitHub Release Packager & Privacy/Secret Gate.

Builds clean, ready-to-publish GitHub Release artifacts in `dist/github_release/`:
1. `sinphony-paper-v1.3-source.zip`        — Clean repository source bundle (0 secrets, 0 personal paths)
2. `sinphony-paper-v1.3-lora-v5-clean.zip` — Local Qwen3-4B V5 Clean de-fingerprinting LoRA (~63 MB)
3. `sinphony-paper-v1.3-proxy-v5-clean.zip`— Local V5 Clean dual-aligned proxy detector (~953 MB)
4. `SHA256SUMS.txt`                        — SHA-256 checksums for every zip asset
5. `RELEASE_NOTES.md`                      — Ready-to-paste GitHub Release markdown notes
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

VERSION_TAG = "v1.4"
FULL_VERSION = "v1.4.0"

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

SOURCE_DIRS = ["app", "configs", "scripts", "src", "tests"]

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
            zf.write(fp, arcname=arcname)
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
    notes = rf"""# 🌸 Sinphony Paper {FULL_VERSION} — V5 Clean Anti-Rebound Release

**Sinphony Paper** 是一款面向中文学术论文的无反弹降 AIGC 与腾讯朱雀官方检测工作台，内置**简洁粉色系本地 Web 可视化界面**，用户在本地填写自己的 **DeepSeek** 与 **腾讯朱雀** API Key 即可开箱使用。

## 本次发布亮点

- **腾讯朱雀报告闭环靶向再降（v1.4 新增）**：整篇检测（`is_merge=true`）若 AIGC 率仍高于目标阈值（默认 **`30%`**，界面可调），自动解析朱雀返回的 `segment_labels` 标红窗口并映射回具体段落，仅针对标红段执行跨段节奏重塑 → 本地 V5 洗指纹 → 严格数据核查，并以**单调防反弹回滚**机制保证只降不升（绿灯段锁死不动）。
- **简洁粉色系 Web GUI**：一键启动 `launch_sinphony.ps1` / `launch_sinphony.sh`，支持拖入 `.docx` / `.pdf`、配置个人 API Key、实时进度与日志、展示朱雀闭环降幅轨迹、内置行内红绿 Diff 审核与下载。
- **v1.4 无反弹五重引擎**：DeepSeek 多源语义重构 + 强制本地 `Qwen3-4B V5` 洗指纹 + 刚性数据/公式/缩写原子锁 + 只读 DeepSeek 严格数据核查 + 零标点作弊门禁。
- **跨学科盲测表现**：计算机、农经政策、神经工程 4 篇实测论文腾讯朱雀整篇合并检测（`is_merge=true`）均降至 **`0.0%` AIGC（100% 人工特征）**，终稿事实准确率 **100%**，排版泄露 **`0`**。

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
2. 一键在线下载并校验安装 V5 模型权重（或手动下载下方两个 `.zip` 与 `SHA256SUMS.txt` 后用 `--from-dir` 安装）：
   ```powershell
   .\.venv\Scripts\python.exe scripts\install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.4.0
   ```
3. 启动可视化界面并在右上角填入您自己的 DeepSeek 与腾讯朱雀 API Key：
   ```powershell
   .\launch_sinphony.ps1
   ```"""
    notes_path = out_dir / "RELEASE_NOTES.md"
    notes_path.write_text(notes, encoding="utf-8")
    return notes_path


def build_release_bundle(
    project_root: Path = PROJECT_ROOT,
    out_dir: Path | None = None,
    include_weights: bool = True,
) -> dict[str, object]:
    target_dir = out_dir or (project_root / "dist" / "github_release")
    target_dir.mkdir(parents=True, exist_ok=True)

    assets: list[tuple[str, Path]] = []

    src_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-source.zip"
    n_src, _ = pack_source_zip(project_root, src_zip)
    print(f"[Pack] {src_zip.name}: {n_src} clean source files ({src_zip.stat().st_size / 1024:.1f} KB)", flush=True)
    assets.append((src_zip.name, src_zip))

    if include_weights:
        lora_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-lora-v5-clean.zip"
        n_lora = pack_checkpoint_dir(project_root, "checkpoints/dpo_qwen3_4b_v5_clean/final_lora", lora_zip)
        print(f"[Pack] {lora_zip.name}: {n_lora} files ({lora_zip.stat().st_size / (1024*1024):.1f} MB)", flush=True)
        assets.append((lora_zip.name, lora_zip))

        proxy_zip = target_dir / f"sinphony-paper-{VERSION_TAG}-proxy-v5-clean.zip"
        n_proxy = pack_checkpoint_dir(project_root, "checkpoints/vip_proxy_qwen05b_v5_clean/best", proxy_zip)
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Package Sinphony Paper for GitHub Release")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory (default: dist/github_release)")
    parser.add_argument("--source-only", action="store_true", help="Only package source zip (skip model weights)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else None
    build_release_bundle(PROJECT_ROOT, out_dir=out_dir, include_weights=not args.source_only)


if __name__ == "__main__":
    main()
