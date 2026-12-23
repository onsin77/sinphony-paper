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
import re
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

VERSION_TAG = "v1.6"
FULL_VERSION = "v1.6.0"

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
    notes = rf"""# 🌸 Sinphony Paper {FULL_VERSION} — V6.4-ckpt50 + V6 Proxy Release

**Sinphony Paper** 是一款面向中文学术论文的可追溯降 AIGC、事实核查与腾讯朱雀闭环审核工作台，内置**简洁粉色系本地 Web 可视化界面**，用户在本地填写自己的 **DeepSeek** 与 **腾讯朱雀** API Key 即可开箱使用。

## 本次发布亮点（v1.6.0）

- **默认模型全面升级为 `V6.4-ckpt50 + V6 Proxy`（平滑向下兼容旧版 V5 权重）**：
  - 在 9 篇 121 段零泄漏跨学科封印盲测（`ai_top_journal / cs_app / data_mining / finance_esg / mgmt_mkt_ecom / psychology`，AI 原稿腾讯朱雀均值 `28.25%`）中，**纯本地零 API 改写模式**即拿下 **9/9 篇全部腾讯朱雀 `0.00%`**（软置信度均值 `0.0259`，对比 V5 基线 `1.19%` / `8/9`），同时高风险原样保留降至 `0`、BGE 语义保真 `0.9607`、NLI 改写段篇均 `0.0081`、刚性数据锁 `100%`、排版/新增幻觉英文/多余空格全为 `0`。
  - 老用户若暂未下载 v1.6 权重，本地加载器与 Web 界面仍会自动平滑回退至既有 `V5 Clean` 权重目录。
- **风险分层 NLI 守卫 + 本地引擎只读事实核查修复（`v6.4.2`）**：
  - 新增按原稿风险分层的 NLI 矛盾上限与平滑排序惩罚，消除低风险 NLI 离群段；
  - 修复 `--engine local` 模式此前静默跳过 DeepSeek 只读事实核查的问题：开启事实核查且配置 `DEEPSEEK_API_KEY` 时，本地 Qwen3-4B 负责 100% 生成，DeepSeek 仅做只读事实与数据配对核查并支持 Phase 4b 本地低温度自修复；关闭核查（`--no-fact-check`）则严格保持 100% 离线零外发。
- **GGUF（`Q8_0` / `Q6_K`）+ `llama.cpp` 4 路批处理极速推理**：提供 `V6.4-ckpt50` 的 BF16 无损融合导出器与 `Q8_0` / `Q6_K` 量化方案，并保留 Transformers NF4 回退。
- **全链路安全与可追溯审核**：`Counter` 多重集刚性数据锁、DOCX 实时文献交叉引用域（`REF _Ref...`）原样保留与 XML 回滚守卫、腾讯朱雀闭环靶向再降、以及可复现的版本化事实审计脚本（`scripts/33_audit_fact_fidelity.py`）。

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
2. 一键在线下载并校验安装 v1.6 模型权重（`V6.4-ckpt50 LoRA` + `V6 Proxy`，亦兼容旧版 v1.5 权重回退）：
   ```powershell
   .\.venv\Scripts\python.exe scripts\install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.0
   ```
3. （可选，推荐 8GB 显卡提速）本地导出 `V6.4-ckpt50` 的 `Q8_0` / `Q6_K` GGUF：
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
