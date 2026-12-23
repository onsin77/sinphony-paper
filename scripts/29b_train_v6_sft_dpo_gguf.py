"""Stage 4 of V6 Plan C: End-to-End Qwen3-4B V6 SFT -> DPO (8GB QLoRA) -> BF16 Merge & GGUF Export (Q8_0 / Q6_K).

Resumable orchestrator:
1. Runs `scripts/02_train_sft.py` on `data/v6/v6_sft_train.jsonl` -> `checkpoints/sft_qwen3_4b_v6/final_lora`
   (skipped if already exists unless `--force`).
2. Runs `scripts/06_train_dpo.py` anchored to V6 SFT LoRA on `data/v6/v6_dpo_train.jsonl`
   -> `checkpoints/dpo_qwen3_4b_v6/final_lora` (skipped if already exists unless `--force`).
3. Runs `scripts/export_v5_gguf.py` using local BF16 base `.cache/qwen3_4b_bf16_base` (if cached, else HF hub)
   -> `checkpoints/gguf_v6/sinphony_qwen3_4b_v6_Q8_0.gguf` and `sinphony_qwen3_4b_v6_Q6_K.gguf`.
4. Writes consolidated `reports/v6/stage4_train_export_summary.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _run(cmd: list[str], tag: str) -> float:
    t0 = time.perf_counter()
    print(f"\n[Stage 4 · {tag}] Launching: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)
    dt = round(time.perf_counter() - t0, 2)
    print(f"[Stage 4 · {tag}] Completed cleanly in {dt:.1f}s", flush=True)
    return dt


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: Train V6 SFT -> DPO -> Export Q8_0/Q6_K GGUF")
    parser.add_argument("--sft-epochs", type=float, default=1.5)
    parser.add_argument("--dpo-epochs", type=float, default=1.5)
    parser.add_argument("--quants", nargs="+", default=["Q8_0", "Q6_K"])
    parser.add_argument("--force", action="store_true", help="Re-run steps even if outputs already exist")
    args = parser.parse_args()

    t_all = time.perf_counter()
    rep_dir = PROJECT_ROOT / "reports" / "v6"
    rep_dir.mkdir(parents=True, exist_ok=True)

    sft_final = PROJECT_ROOT / "checkpoints" / "sft_qwen3_4b_v6" / "final_lora"
    dpo_final = PROJECT_ROOT / "checkpoints" / "dpo_qwen3_4b_v6" / "final_lora"
    gguf_dir = PROJECT_ROOT / "checkpoints" / "gguf_v6"
    local_bf16 = PROJECT_ROOT / ".cache" / "qwen3_4b_bf16_base"
    base_model_arg = str(local_bf16) if (local_bf16 / "config.json").exists() else "Qwen/Qwen3-4B-Instruct-2507"

    timings: dict[str, float] = {}

    # Step 4.1: SFT
    if args.force or not (sft_final / "adapter_model.safetensors").exists():
        timings["sft_sec"] = _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "02_train_sft.py"),
                "--data",
                "data/v6/v6_sft_train.jsonl",
                "--output-dir",
                "checkpoints/sft_qwen3_4b_v6",
                "--metrics-out",
                "reports/v6/sft_train_metrics.json",
                "--epochs",
                str(args.sft_epochs),
            ],
            "SFT",
        )
    else:
        print(f"[Stage 4 · SFT] Reusing existing {sft_final}", flush=True)
        timings["sft_sec"] = 0.0

    # Step 4.2: DPO (Dual-Adapter SFT Reference Anchoring)
    if args.force or not (dpo_final / "adapter_model.safetensors").exists():
        timings["dpo_sec"] = _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "06_train_dpo.py"),
                "--sft-lora",
                "checkpoints/sft_qwen3_4b_v6/final_lora",
                "--data",
                "data/v6/v6_dpo_train.jsonl",
                "--output-dir",
                "checkpoints/dpo_qwen3_4b_v6",
                "--metrics-out",
                "reports/v6/dpo_train_metrics.json",
                "--epochs",
                str(args.dpo_epochs),
            ],
            "DPO",
        )
    else:
        print(f"[Stage 4 · DPO] Reusing existing {dpo_final}", flush=True)
        timings["dpo_sec"] = 0.0

    # Step 4.3: Exact BF16 Merge + GGUF Q8_0 / Q6_K Export
    expected_q8 = gguf_dir / "sinphony_qwen3_4b_v6_Q8_0.gguf"
    if args.force or not (expected_q8.exists() and expected_q8.stat().st_size > 100 * 1024 * 1024):
        timings["gguf_export_sec"] = _run(
            [
                sys.executable,
                "-u",
                str(PROJECT_ROOT / "scripts" / "export_v5_gguf.py"),
                "--base-model",
                base_model_arg,
                "--lora-dir",
                "checkpoints/dpo_qwen3_4b_v6/final_lora",
                "--out-dir",
                "checkpoints/gguf_v6",
                "--name-prefix",
                "sinphony_qwen3_4b_v6",
                "--quants",
                *args.quants,
            ],
            "GGUF_EXPORT",
        )
    else:
        print(f"[Stage 4 · GGUF_EXPORT] Reusing existing {expected_q8}", flush=True)
        timings["gguf_export_sec"] = 0.0

    summary = {
        "timings_sec": timings,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "sft_metrics": json.loads((rep_dir / "sft_train_metrics.json").read_text(encoding="utf-8"))
        if (rep_dir / "sft_train_metrics.json").exists()
        else None,
        "dpo_metrics": json.loads((rep_dir / "dpo_train_metrics.json").read_text(encoding="utf-8"))
        if (rep_dir / "dpo_train_metrics.json").exists()
        else None,
        "gguf_artifacts": {
            fp.name: round(fp.stat().st_size / (1024**3), 3)
            for fp in sorted(gguf_dir.glob("*.gguf"))
        }
        if gguf_dir.exists()
        else {},
    }
    (rep_dir / "stage4_train_export_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n=== STAGE 4 COMPLETE ===", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
