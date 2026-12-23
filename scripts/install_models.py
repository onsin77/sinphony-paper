"""Sinphony Paper — Official Model Weight Installer & Integrity Verifier (v1.6 · V6.4-ckpt50 + V6 Proxy).

Supports:
1. Checking local model integrity (`--check`: required files, JSON configs, safetensors binary header, & installed SHA-256 manifest)
2. Installing from locally downloaded GitHub Release `.zip` assets (`--from-dir ./downloads`)
3. Downloading directly from a GitHub Release base URL (`--release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.0`)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
import urllib.error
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
        "filename": "sinphony-paper-v1.6-lora-v64-ckpt50.zip",
        "legacy_filename": "sinphony-paper-v1.5-lora-v5-clean.zip",
        "target_dir": Path("checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora"),
        "target_marker": Path("checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora/adapter_model.safetensors"),
        "legacy_target_dir": Path("checkpoints/dpo_qwen3_4b_v5_clean/final_lora"),
        "legacy_target_marker": Path("checkpoints/dpo_qwen3_4b_v5_clean/final_lora/adapter_model.safetensors"),
        "required_files": ("adapter_model.safetensors", "adapter_config.json"),
        "desc": "本地 Qwen3-4B V6.4-ckpt50 洗指纹 LoRA 权重（~59 MB 压缩包）",
    },
    {
        "name": "proxy",
        "filename": "sinphony-paper-v1.6-proxy-v6.zip",
        "legacy_filename": "sinphony-paper-v1.5-proxy-v5-clean.zip",
        "target_dir": Path("checkpoints/vip_proxy_qwen05b_v6/best"),
        "target_marker": Path("checkpoints/vip_proxy_qwen05b_v6/best/model.safetensors"),
        "legacy_target_dir": Path("checkpoints/vip_proxy_qwen05b_v5_clean/best"),
        "legacy_target_marker": Path("checkpoints/vip_proxy_qwen05b_v5_clean/best/model.safetensors"),
        "required_files": ("model.safetensors", "config.json"),
        "desc": "本地 V6 跨学科朱雀蒸馏检测裁判权重（~930 MB 压缩包）",
    },
]
INSTALLED_MANIFEST_NAME = ".sinphony_integrity_sha256.json"


def validate_safetensors_file(path: Path) -> tuple[bool, str]:
    """Verify `.safetensors` binary header structure & tensor offset bounds (catches truncated/junk files, R-21)."""
    if not path.exists() or not path.is_file():
        return False, "missing"
    fsize = path.stat().st_size
    if fsize < 16:
        return False, f"file too small ({fsize} B)"
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len < 2 or header_len > min(100_000_000, fsize - 8):
                return False, f"invalid safetensors header length ({header_len})"
            header_bytes = f.read(header_len)
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            return False, "header is not a JSON object"
        data_len = fsize - 8 - header_len
        tensor_count = 0
        for k, v in header.items():
            if k == "__metadata__":
                continue
            if not isinstance(v, dict) or "data_offsets" not in v or "dtype" not in v or "shape" not in v:
                return False, f"malformed tensor entry {k!r}"
            offs = v["data_offsets"]
            if not isinstance(offs, list) or len(offs) != 2 or offs[0] < 0 or offs[1] < offs[0] or offs[1] > data_len:
                return False, f"tensor {k!r} data_offsets out of bounds"
            tensor_count += 1
        if tensor_count == 0:
            return False, "no tensors in safetensors header"
        return True, f"ok ({tensor_count} tensors)"
    except Exception as exc:
        return False, f"corrupt safetensors ({exc})"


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
    manifest_path = source_dir / "SHA256SUMS.txt"
    manifest = load_sha256_manifest(manifest_path) if verify_sha256 else {}
    if verify_sha256 and not manifest:
        raise ValueError(
            f"缺少有效的 SHA-256 校验清单（{manifest_path}）。"
            "请一并下载 SHA256SUMS.txt，或显式传入 --no-verify 跳过校验。"
        )
    installed: dict[str, str] = {}
    for asset in MODEL_ASSETS:
        fname = asset["filename"]
        used_legacy = False
        zip_fp = source_dir / fname
        if not zip_fp.exists() and asset.get("legacy_filename"):
            leg_fp = source_dir / asset["legacy_filename"]
            if leg_fp.exists():
                fname = asset["legacy_filename"]
                zip_fp = leg_fp
                used_legacy = True
        if not zip_fp.exists():
            print(f"[Skip] 未在 {source_dir} 中找到 {asset['filename']}", flush=True)
            continue
        if verify_sha256:
            if fname not in manifest:
                raise ValueError(
                    f"SHA256SUMS.txt 中缺少 {fname} 的哈希记录；拒绝静默跳过校验（如需跳过请显式传 --no-verify）。"
                )
            actual = compute_sha256(zip_fp)
            expected = manifest[fname]
            if actual.lower() != expected.lower():
                raise ValueError(
                    f"SHA-256 校验失败: {fname}\n  expected={expected}\n  actual  ={actual}"
                )
            print(f"[Verify] SHA-256 OK: {fname}", flush=True)
        files = safe_extract_zip(zip_fp, dest_root)
        # Record per-file SHA-256 integrity manifest ONLY when archive passed SHA256SUMS.txt verification (R-21)!
        target_rel = asset["legacy_target_dir"] if (used_legacy and asset.get("legacy_target_dir")) else asset["target_dir"]
        target_dir = dest_root / target_rel
        if verify_sha256 and target_dir.is_dir():
            file_hashes: dict[str, str] = {}
            for extracted_fp in files:
                if extracted_fp.is_file() and extracted_fp.resolve().is_relative_to(target_dir.resolve()):
                    rel_name = extracted_fp.resolve().relative_to(target_dir.resolve()).as_posix()
                    file_hashes[rel_name] = compute_sha256(extracted_fp)
            if file_hashes:
                (target_dir / INSTALLED_MANIFEST_NAME).write_text(
                    json.dumps({"asset": fname, "files": file_hashes}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        installed[asset["name"]] = f"extracted {len(files)} files"
        print(f"[Install] {asset['name']} 已解压 {len(files)} 个文件 -> {dest_root}", flush=True)
    return installed


def check_models(dest_root: Path = PROJECT_ROOT, *, require_manifest: bool = True) -> bool:
    """Verify model weight presence, required JSON configs, safetensors binary headers, & installed SHA-256 hashes (R-21).

    When `require_manifest=True` (default), checkpoints lacking `.sinphony_integrity_sha256.json` are reported as
    `UNVERIF` and fail the check instead of silently reporting `READY`. Pass `require_manifest=False`
    (`--allow-unverified`) to validate structure/headers only for locally trained developer checkpoints.
    """
    all_ok = True
    print(f"Sinphony Paper 模型权重完整性检查 ({dest_root}):")
    for asset in MODEL_ASSETS:
        target_dir = dest_root / asset["target_dir"]
        marker = dest_root / asset["target_marker"]
        shown_marker = asset["target_marker"]
        if (
            not marker.exists()
            and asset.get("legacy_target_marker")
            and (dest_root / asset["legacy_target_marker"]).exists()
        ):
            target_dir = dest_root / asset["legacy_target_dir"]
            marker = dest_root / asset["legacy_target_marker"]
            shown_marker = asset["legacy_target_marker"]
        errors: list[str] = []
        manifest_missing = False

        for req_name in asset.get("required_files", ()):
            req_fp = target_dir / req_name
            if not req_fp.exists() or not req_fp.is_file():
                errors.append(f"缺少 {req_name}")
            elif req_name.endswith(".safetensors"):
                ok_st, st_msg = validate_safetensors_file(req_fp)
                if not ok_st:
                    errors.append(f"{req_name} 损坏: {st_msg}")
            elif req_name.endswith(".json"):
                try:
                    parsed = json.loads(req_fp.read_text(encoding="utf-8"))
                    if not isinstance(parsed, dict):
                        errors.append(f"{req_name} 非合法 JSON 对象")
                except Exception as exc:
                    errors.append(f"{req_name} 解析失败: {exc}")

        # Verify recorded per-file SHA-256 manifest
        int_manifest_fp = target_dir / INSTALLED_MANIFEST_NAME
        if not errors:
            if int_manifest_fp.exists():
                try:
                    man = json.loads(int_manifest_fp.read_text(encoding="utf-8"))
                    man_files = man.get("files") if isinstance(man, dict) else None
                    if not isinstance(man_files, dict) or not man_files:
                        errors.append("完整性清单为空或格式非法")
                    else:
                        for req_name in asset.get("required_files", ()):
                            if req_name not in man_files:
                                errors.append(f"完整性清单未覆盖必需文件: {req_name}")
                                break
                        if not errors:
                            for rel_name, exp_sha in man_files.items():
                                fp = (target_dir / rel_name).resolve()
                                if not fp.is_relative_to(target_dir.resolve()) or not fp.is_file():
                                    errors.append(f"清单文件缺失: {rel_name}")
                                    break
                                if compute_sha256(fp).lower() != str(exp_sha).lower():
                                    errors.append(f"SHA-256 不匹配: {rel_name}")
                                    break
                except Exception as exc:
                    errors.append(f"完整性清单损坏: {exc}")
            else:
                manifest_missing = True
                if require_manifest:
                    errors.append(
                        f"缺少 SHA-256 完整性清单 {INSTALLED_MANIFEST_NAME}（未经哈希核验；若为本地自训权重请传 --allow-unverified）"
                    )

        ok = len(errors) == 0 and marker.exists() and marker.is_file()
        size_mb = (marker.stat().st_size / (1024 * 1024)) if marker.exists() and marker.is_file() else 0.0
        all_ok = all_ok and ok
        if ok and not manifest_missing:
            state = "READY"
            detail = f"{size_mb:.1f} MB | SHA-256 已核验 | {asset['desc']}"
        elif ok and manifest_missing:
            state = "UNVERIF"
            detail = f"{size_mb:.1f} MB | 结构完整但无 SHA-256 清单（--allow-unverified 放行）"
        elif manifest_missing and marker.exists():
            state = "UNVERIF"
            detail = "; ".join(errors)
        else:
            state = "CORRUPT" if marker.exists() else "MISSING"
            detail = "; ".join(errors)
        print(f"  [{state:7s}] {asset['name']:6s} | {shown_marker} ({detail})")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinphony Paper v1.6 Model Weight Installer (V6.4-ckpt50 + V6 Proxy)")
    parser.add_argument("--check", action="store_true", help="Verify local model weights integrity (headers, configs, hashes)")
    parser.add_argument(
        "--allow-unverified",
        action="store_true",
        help="Allow structure-valid local checkpoints without .sinphony_integrity_sha256.json (for developer checkpoints)",
    )
    parser.add_argument("--from-dir", type=str, default="", help="Install from local directory containing release .zip files")
    parser.add_argument(
        "--release-base-url",
        type=str,
        default="",
        help="GitHub Release base URL, e.g. https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.0",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 checksum verification")
    args = parser.parse_args()

    if args.check:
        ok = check_models(PROJECT_ROOT, require_manifest=not args.allow_unverified)
        sys.exit(0 if ok else 1)

    if args.release_base_url:
        base = args.release_base_url.rstrip("/")
        dl_dir = PROJECT_ROOT / ".cache" / "release_downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        if not args.no_verify:
            download_file(f"{base}/SHA256SUMS.txt", dl_dir / "SHA256SUMS.txt")
        for asset in MODEL_ASSETS:
            try:
                download_file(f"{base}/{asset['filename']}", dl_dir / asset["filename"])
            except urllib.error.HTTPError as exc:
                if exc.code == 404 and asset.get("legacy_filename"):
                    leg = asset["legacy_filename"]
                    print(f"[Fallback] {asset['filename']} returned 404; trying legacy {leg}...", flush=True)
                    download_file(f"{base}/{leg}", dl_dir / leg)
                else:
                    raise
        installed = install_from_dir(dl_dir, PROJECT_ROOT, verify_sha256=not args.no_verify)
        ok = bool(installed) and check_models(
            PROJECT_ROOT,
            require_manifest=not (args.no_verify or args.allow_unverified),
        )
        sys.exit(0 if ok else 1)

    if args.from_dir:
        src_dir = Path(args.from_dir)
        if not src_dir.exists():
            raise FileNotFoundError(f"目录不存在：{src_dir}")
        installed = install_from_dir(src_dir, PROJECT_ROOT, verify_sha256=not args.no_verify)
        ok = bool(installed) and check_models(
            PROJECT_ROOT,
            require_manifest=not (args.no_verify or args.allow_unverified),
        )
        sys.exit(0 if ok else 1)

    parser.print_help()


if __name__ == "__main__":
    main()
