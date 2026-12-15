"""Merge trained LoRA adapter into bf16 base weights on CPU RAM (32GB) & emit Ollama/GGUF artifacts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.prompts import PLACEHOLDER_SYSTEM_PROMPT, SYSTEM_PROMPT
from src.runtime import load_config, resolve_path, sanitize_qwen_instruct_tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter on CPU RAM and generate Ollama Modelfile")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--base-model", default=None, help="Full-precision HF base model (default: fallback_base_model)")
    parser.add_argument("--lora-dir", default="auto", help="LoRA adapter dir or 'auto' to pick best available V2/V1 adapter")
    parser.add_argument("--output-dir", default="exports/vip_deaigc_merged_bf16")
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = load_config(args.config)
    base_id = args.base_model or cfg["models"].get("fallback_base_model") or "Qwen/Qwen3-4B-Instruct-2507"
    if args.lora_dir == "auto":
        from scripts.infer_rewrite import resolve_best_adapter

        lora_dir = resolve_best_adapter(cfg, "auto")
        if lora_dir is None:
            raise FileNotFoundError("No trained LoRA adapter found under checkpoints/!")
    else:
        lora_dir = resolve_path(args.lora_dir, PROJECT_ROOT)
    out_dir = resolve_path(args.output_dir, PROJECT_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Export] Loading full-precision base model {base_id} on CPU (uses ~8 GB system RAM)...")
    tokenizer = sanitize_qwen_instruct_tokenizer(AutoTokenizer.from_pretrained(base_id), base_id)
    base_model = AutoModelForCausalLM.from_pretrained(
        base_id,
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )

    print(f"[Export] Merging LoRA adapter from {lora_dir}...")
    peft_model = PeftModel.from_pretrained(base_model, str(lora_dir), device_map="cpu")
    merged = peft_model.merge_and_unload()

    merged.save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))

    sys_prompt = PLACEHOLDER_SYSTEM_PROMPT if cfg.get("use_placeholder_training", False) else SYSTEM_PROMPT
    modelfile_path = out_dir / "Modelfile"
    modelfile_content = f"""FROM ./vip_deaigc_qwen3_4b_q4_k_m.gguf
PARAMETER temperature 0.65
PARAMETER top_p 0.9
PARAMETER repeat_penalty 1.08
SYSTEM \"\"\"{sys_prompt}\"\"\"
"""
    modelfile_path.write_text(modelfile_content, encoding="utf-8")

    print(f"[Export] Merged BF16 model saved to {out_dir}")
    print(f"[Export] Ollama Modelfile written to {modelfile_path}")
    print("[Export] Next step (with llama.cpp installed): convert_hf_to_gguf.py -> llama-quantize Q4_K_M -> ollama create vip-deaigc -f Modelfile")


if __name__ == "__main__":
    main()
