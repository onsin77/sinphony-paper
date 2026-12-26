"""Export Sinphony Paper V5 Clean Qwen3-4B LoRA -> Merged BF16 -> Quantized GGUF (Q8_0 / Q6_K / Q4_K_M).

Merges the LoRA adapter into the exact full-precision BF16 base model (`Qwen/Qwen3-4B-Instruct-2507`)
on CPU/RAM (zero 4-bit dequantization loss!), copies the exact sanitized `chat_template.jinja` &
tokenizer from `checkpoints/dpo_qwen3_4b_v5_clean/final_lora`, converts to F16 GGUF via
`convert_hf_to_gguf.py`, and quantizes via `llama-quantize`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_export_fingerprint(base_model: str, lora_dir: Path) -> str:
    """Compute a deterministic fingerprint over base model id and LoRA weights/tokenizer files (R-24)."""
    h = hashlib.sha256()
    h.update(f"base={base_model}\n".encode("utf-8"))
    for fname in (
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "chat_template.jinja",
        "tokenizer_config.json",
    ):
        fp = lora_dir / fname
        if fp.exists() and fp.is_file():
            h.update(f"{fname}:{_sha256_file(fp)}\n".encode("utf-8"))
    return h.hexdigest()


def _manifest_matches(manifest_path: Path, expected_fp: str) -> bool:
    if not manifest_path.exists():
        return False
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        return isinstance(data, dict) and data.get("fingerprint") == expected_fp and bool(data.get("complete"))
    except Exception:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge Sinphony LoRA in BF16 and quantize to GGUF (production default: V5 Clean)")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--lora-dir", type=str, default="checkpoints/dpo_qwen3_4b_v5_clean/final_lora")
    parser.add_argument("--out-dir", type=str, default="checkpoints/gguf_v5_clean")
    parser.add_argument("--name-prefix", type=str, default="sinphony_qwen3_4b_v5_clean", help="Output GGUF filename prefix")
    parser.add_argument("--quants", nargs="+", default=["Q8_0", "Q6_K"], help="Quantization types (e.g. Q8_0 Q6_K Q4_K_M)")
    parser.add_argument("--llama-dir", type=str, default=".cache/llama_cpp")
    parser.add_argument("--f16-dir", type=str, default="", help="Optional directory for temporary F16 GGUF (defaults to .cache)")
    parser.add_argument("--keep-temp", action="store_true", help="Keep merged BF16 & F16 GGUF temp artifacts")
    args = parser.parse_args()

    t0 = time.perf_counter()
    lora_dir = PROJECT_ROOT / args.lora_dir
    out_dir = PROJECT_ROOT / args.out_dir
    llama_dir = PROJECT_ROOT / args.llama_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    conv_py = llama_dir / "convert_hf_to_gguf.py"
    quant_exe = llama_dir / ("llama-quantize.exe" if sys.platform.startswith("win") else "llama-quantize")
    if not conv_py.exists():
        raise FileNotFoundError(f"Missing convert_hf_to_gguf.py at {conv_py}")
    if not quant_exe.exists():
        raise FileNotFoundError(f"Missing llama-quantize at {quant_exe}")
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"Missing LoRA directory at {lora_dir}")

    export_fp = _compute_export_fingerprint(args.base_model, lora_dir)
    merged_dir = PROJECT_ROOT / ".cache" / f"merged_{args.name_prefix}_bf16"
    merged_manifest = merged_dir / ".sinphony_manifest.json"
    f16_parent = Path(args.f16_dir) if args.f16_dir else (PROJECT_ROOT / ".cache")
    if not f16_parent.is_absolute():
        f16_parent = PROJECT_ROOT / f16_parent
    f16_parent.mkdir(parents=True, exist_ok=True)
    f16_gguf = f16_parent / f"{args.name_prefix}_f16.gguf"
    f16_manifest = f16_gguf.with_suffix(".gguf.manifest.json")

    # Step 1: Merge LoRA into full BF16 base model atomically with fingerprint verification (R-24)
    if not ((merged_dir / "config.json").exists() and _manifest_matches(merged_manifest, export_fp)):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"[GGUF 1/3] Loading full BF16 base model `{args.base_model}` on CPU...", flush=True)
        base_model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        print(f"[GGUF 1/3] Merging V5 Clean LoRA `{lora_dir}` into BF16 weights...", flush=True)
        model = PeftModel.from_pretrained(base_model, str(lora_dir), device_map="cpu")
        merged = model.merge_and_unload(safe_merge=True)

        tmp_merged = merged_dir.with_name(merged_dir.name + ".tmp")
        if tmp_merged.exists():
            shutil.rmtree(tmp_merged)
        tmp_merged.mkdir(parents=True, exist_ok=True)
        merged.save_pretrained(str(tmp_merged), safe_serialization=True, max_shard_size="4GB")

        # Save exact tokenizer & sanitized chat_template.jinja from LoRA dir so GGUF metadata matches 100%
        tok = AutoTokenizer.from_pretrained(str(lora_dir))
        tok.save_pretrained(str(tmp_merged))
        ct_src = lora_dir / "chat_template.jinja"
        if ct_src.exists():
            shutil.copy2(ct_src, tmp_merged / "chat_template.jinja")
        # Copy auxiliary BPE tokenizer files from base model dir if present (without overwriting LoRA's tokenizer/template)
        base_path = Path(args.base_model)
        if base_path.is_dir():
            for aux in ("vocab.json", "merges.txt", "added_tokens.json", "special_tokens_map.json"):
                src_aux = base_path / aux
                dst_aux = tmp_merged / aux
                if src_aux.exists() and not dst_aux.exists():
                    shutil.copy2(src_aux, dst_aux)

        (tmp_merged / ".sinphony_manifest.json").write_text(
            json.dumps(
                {"fingerprint": export_fp, "base_model": args.base_model, "lora_dir": str(lora_dir), "complete": True},
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        tmp_merged.replace(merged_dir)

        del merged, model, base_model, tok
        gc.collect()
        print(f"[GGUF 1/3] Saved exact BF16 merged model -> {merged_dir} (fp={export_fp[:12]})", flush=True)
    else:
        print(f"[GGUF 1/3] Reusing verified BF16 merged model at {merged_dir} (fp={export_fp[:12]})", flush=True)

    # Step 2: Convert merged BF16 HF weights -> F16 GGUF atomically with fingerprint verification
    if not (f16_gguf.exists() and _manifest_matches(f16_manifest, export_fp)):
        tmp_f16 = f16_gguf.with_suffix(".gguf.tmp")
        if tmp_f16.exists():
            tmp_f16.unlink()
        print(f"[GGUF 2/3] Converting HF BF16 -> F16 GGUF ({f16_gguf.name})...", flush=True)
        subprocess.run(
            [sys.executable, str(conv_py), str(merged_dir), "--outfile", str(tmp_f16), "--outtype", "f16"],
            cwd=str(PROJECT_ROOT),
            check=True,
        )
        tmp_f16.replace(f16_gguf)
        f16_manifest.write_text(
            json.dumps({"fingerprint": export_fp, "complete": True}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[GGUF 2/3] F16 GGUF size: {f16_gguf.stat().st_size / (1024**3):.2f} GB", flush=True)
    else:
        print(f"[GGUF 2/3] Reusing verified F16 GGUF at {f16_gguf.name} (fp={export_fp[:12]})", flush=True)

    # Free merged BF16 intermediate before quantization to cut peak disk footprint by ~7.5 GB
    if not args.keep_temp and merged_dir.exists():
        shutil.rmtree(merged_dir)
        print("[GGUF] Freed temporary BF16 merged dir before quantization.", flush=True)

    # Step 3: Quantize F16 GGUF -> requested quants atomically (Q8_0, Q6_K, etc.)
    for q in args.quants:
        q_up = q.upper()
        dst = out_dir / f"{args.name_prefix}_{q_up}.gguf"
        tmp_dst = dst.with_suffix(".gguf.tmp")
        if tmp_dst.exists():
            tmp_dst.unlink()
        print(f"[GGUF 3/3] Quantizing {q_up} -> {dst.name}...", flush=True)
        subprocess.run([str(quant_exe), str(f16_gguf), str(tmp_dst), q_up], cwd=str(llama_dir), check=True)
        tmp_dst.replace(dst)
        print(f"  -> {dst.name}: {dst.stat().st_size / (1024**3):.2f} GB", flush=True)

    if not args.keep_temp:
        if f16_gguf.exists():
            f16_gguf.unlink()
        if f16_manifest.exists():
            f16_manifest.unlink()
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        print("[GGUF] Cleaned temporary BF16 & F16 intermediates cleanly.", flush=True)

    print(f"[GGUF DONE] Elapsed: {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
