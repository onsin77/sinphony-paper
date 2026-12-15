"""Sinphony Paper — Official V5 Model Weight Installer & SHA-256 Verifier.

Supports:
1. Checking local model readiness (`--check`)
2. Installing from locally downloaded GitHub Release `.zip` assets (`--from-dir ./downloads`)
3. Downloading directly from a GitHub Release base URL (`--release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.4.0`)
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

MODEL_ASSETS = [
    {
        "name": "lora",
        "filename": "sinphony-paper-v1.4-lora-v5-clean.zip",
        "target_marker": Path("checkpoints/dpo_qwen3_4b_v5_clean/final_lora/adapter_model.safetensors"),
        "desc": "本地 Qwen3-4B V5 净版洗指纹 LoRA 权重（~51.5 MB 压缩包）",
    },
    {
        "name": "proxy",
        "filename": "sinphony-paper-v1.4-proxy-v5-clean.zip",
        "target_marker": Path("checkpoints/vip_proxy_qwen05b_v5_clean/best/model.safetensors"),
        "desc": "本地 V5 双对齐检测裁判模型权重（~944 MB 压缩包）",
    },
]


def compute_sha256(file_path: Path) -> str:
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sha256_manifest(manifest_path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not manifest_path.exists():
        return mapping
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 2:
            digest = parts[0].strip().lower()
            fname = parts[-1].lstrip("*").strip()
            mapping[fname] = digest
    return mapping


def safe_extract_zip(zip_path: Path, dest_root: Path) -> list[Path]:
    """Extract a release zip archive safely into `dest_root` while guarding against Zip Slip."""
    dest_resolved = dest_root.resolve()
    extracted: list[Path] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            member_path = (dest_resolved / info.filename).resolve()
            try:
                member_path.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"Unsafe path in archive {zip_path.name}: {info.filename}") from exc
            member_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, member_path.open("wb") as dst:
                while True:
                    buf = src.read(1024 * 1024)
                    if not buf:
                        break
                    dst.write(buf)
            extracted.append(member_path)
    return extracted


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "SinphonyPaper-Installer/1.3"})
    print(f"[Download] {url} -> {dest.name}", flush=True)
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        done = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 10 or pct == 100:
                    print(f"  {dest.name}: {pct}% ({done / (1024*1024):.1f}/{total / (1024*1024):.1f} MB)", flush=True)
                    last_pct = pct
    tmp.replace(dest)


def install_from_dir(
    source_dir: Path,
    dest_root: Path = PROJECT_ROOT,
    verify_sha256: bool = True,
) -> dict[str, str]:
    manifest = load_sha256_manifest(source_dir / "SHA256SUMS.txt") if verify_sha256 else {}
    installed: dict[str, str] = {}
    for asset in MODEL_ASSETS:
        zip_fp = source_dir / asset["filename"]
        if not zip_fp.exists():
            print(f"[Skip] 未在 {source_dir} 中找到 {asset['filename']}", flush=True)
            continue
        if verify_sha256 and asset["filename"] in manifest:
            actual = compute_sha256(zip_fp)
            expected = manifest[asset["filename"]]
            if actual.lower() != expected.lower():
                raise ValueError(
                    f"SHA-256 校验失败: {asset['filename']}\n  expected={expected}\n  actual  ={actual}"
                )
            print(f"[Verify] SHA-256 OK: {asset['filename']}", flush=True)
        files = safe_extract_zip(zip_fp, dest_root)
        installed[asset["name"]] = f"extracted {len(files)} files"
        print(f"[Install] {asset['name']} 已解压 {len(files)} 个文件 -> {dest_root}", flush=True)
    return installed


def check_models(dest_root: Path = PROJECT_ROOT) -> bool:
    all_ok = True
    print(f"Sinphony Paper 模型权重检查 ({dest_root}):")
    for asset in MODEL_ASSETS:
        marker = dest_root / asset["target_marker"]
        ok = marker.exists()
        all_ok = all_ok and ok
        state = "READY" if ok else "MISSING"
        print(f"  [{state:7s}] {asset['name']:6s} | {asset['target_marker']} ({asset['desc']})")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinphony Paper V5 Model Weight Installer")
    parser.add_argument("--check", action="store_true", help="Only check whether local V5 weights are installed")
    parser.add_argument("--from-dir", type=str, default="", help="Install from local directory containing release .zip files")
    parser.add_argument(
        "--release-base-url",
        type=str,
        default="",
        help="GitHub Release base URL, e.g. https://github.com/Onsin77/sinphony-paper/releases/download/v1.4.0",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 checksum verification")
    args = parser.parse_args()

    if args.check:
        ok = check_models(PROJECT_ROOT)
        sys.exit(0 if ok else 1)

    if args.release_base_url:
        base = args.release_base_url.rstrip("/")
        dl_dir = PROJECT_ROOT / ".cache" / "release_downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        if not args.no_verify:
            try:
                download_file(f"{base}/SHA256SUMS.txt", dl_dir / "SHA256SUMS.txt")
            except Exception as exc:
                print(f"[Warn] 未能下载 SHA256SUMS.txt（{exc}），将继续安装。", flush=True)
        for asset in MODEL_ASSETS:
            download_file(f"{base}/{asset['filename']}", dl_dir / asset["filename"])
        install_from_dir(dl_dir, PROJECT_ROOT, verify_sha256=not args.no_verify)
        check_models(PROJECT_ROOT)
        return

    if args.from_dir:
        src_dir = Path(args.from_dir)
        if not src_dir.exists():
            raise FileNotFoundError(f"目录不存在：{src_dir}")
        install_from_dir(src_dir, PROJECT_ROOT, verify_sha256=not args.no_verify)
        check_models(PROJECT_ROOT)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
