"""Runtime environment, config loading, VRAM management, and dual HF/Unsloth loaders."""

from __future__ import annotations

import gc
import os
import sys
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IS_WINDOWS = sys.platform.startswith("win")


def configure_environment(project_root: Path = PROJECT_ROOT, prefer_mirror: bool = False) -> None:
    """Keep all caches, HuggingFace weights, and temp files inside `<project_root>/.cache`."""
    cache_root = project_root / ".cache"
    hf_home = cache_root / "huggingface"
    tmp_dir = cache_root / "tmp"
    uv_dir = cache_root / "uv"
    for p in (hf_home, tmp_dir, uv_dir):
        p.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(hf_home))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub"))
    os.environ.setdefault("TORCH_HOME", str(cache_root / "torch"))
    os.environ.setdefault("UV_CACHE_DIR", str(uv_dir))
    os.environ.setdefault("TEMP", str(tmp_dir))
    os.environ.setdefault("TMP", str(tmp_dir))
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "max_split_size_mb:64")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    if IS_WINDOWS:
        for stream_name in ("stdout", "stderr"):
            stream = getattr(sys, stream_name, None)
            if stream is not None and hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass
    if prefer_mirror:
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load YAML configuration, resolve relative paths, and merge protected_terms_file."""
    cfg_file = Path(config_path) if config_path else (PROJECT_ROOT / "configs" / "default_config.yaml")
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    terms: list[str] = list(cfg.get("protected_terms") or [])
    terms_file = cfg.get("protected_terms_file")
    if terms_file:
        tf_path = resolve_path(terms_file, PROJECT_ROOT)
        if tf_path.exists():
            for raw_line in tf_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line and not line.startswith("#") and line not in terms:
                    terms.append(line)
    cfg["protected_terms"] = terms
    return cfg


def resolve_path(rel_or_abs: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path against PROJECT_ROOT if relative."""
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (root / p)


def default_num_workers() -> int:
    """Windows spawn multiprocessing duplicates CUDA contexts; keep 0 on Windows."""
    return 0 if IS_WINDOWS else 4


def default_num_proc() -> int:
    """Safe datasets.map worker count per OS."""
    return 1 if IS_WINDOWS else 8


def get_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def get_vram_stats() -> dict[str, float]:
    """Return current and peak GPU VRAM usage in GiB."""
    import torch

    if not torch.cuda.is_available():
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "max_allocated_gb": 0.0, "total_gb": 0.0}
    if not torch.cuda.is_initialized():
        torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    gib = 1024 ** 3
    return {
        "allocated_gb": round(torch.cuda.memory_allocated(0) / gib, 3),
        "reserved_gb": round(torch.cuda.memory_reserved(0) / gib, 3),
        "max_allocated_gb": round(torch.cuda.max_memory_allocated(0) / gib, 3),
        "total_gb": round(props.total_memory / gib, 3),
    }


def reset_peak_vram() -> None:
    import torch

    if torch.cuda.is_available():
        if not torch.cuda.is_initialized():
            torch.cuda.init()
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)


def free_gpu_memory() -> None:
    """Aggressively reclaim CPU & GPU memory between pipeline stages."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def unsloth_available() -> bool:
    try:
        import unsloth  # noqa: F401
        return True
    except Exception:
        return False


def is_hf_repo_cached(model_name: str, cache_dir: str | Path | None = None) -> bool:
    """Return True if `model_name` is an existing local path or has a populated HF Hub snapshot on disk."""
    name = (model_name or "").strip()
    if not name:
        return False
    p = Path(name)
    if p.exists():
        return True
    if "/" not in name:
        return False
    hub_dir = (
        Path(cache_dir)
        if cache_dir is not None
        else Path(
            os.environ.get("HUGGINGFACE_HUB_CACHE")
            or (Path(os.environ.get("HF_HOME", str(PROJECT_ROOT / ".cache" / "huggingface"))) / "hub")
        )
    )
    snaps = hub_dir / ("models--" + name.replace("/", "--")) / "snapshots"
    if not snaps.is_dir():
        return False
    try:
        return any(d.is_dir() and any(d.iterdir()) for d in snaps.iterdir())
    except OSError:
        return False


def load_hf_with_cache_first(
    loader_fn,
    model_name: str,
    fallback_model: str | None = None,
    **kwargs,
):
    """Load a HuggingFace/local artifact cache-first (`local_files_only=True`), avoiding network hangs on cached models.

    Order:
    1. If `model_name` (or `fallback_model`) already exists locally or in the local HF Hub cache, try
       `loader_fn(..., local_files_only=True)` first (0 HTTP requests, instant startup, identical weights).
    2. If missing/incomplete locally (and `HF_HUB_OFFLINE` is not set), try online download via current
       `HF_ENDPOINT`; on failure automatically switch to `https://hf-mirror.com` and retry, then optional
       `fallback_model`.
    """
    offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
    candidates = [model_name]
    if fallback_model and fallback_model != model_name:
        candidates.append(fallback_model)

    def _call_loader(name: str, local_only: bool):
        try:
            return loader_fn(name, local_files_only=local_only, **kwargs)
        except TypeError:
            # Backward compatibility for custom callables/loaders that do not accept `local_files_only`
            if local_only:
                raise
            return loader_fn(name, **kwargs)

    # Step 1: Zero-network local cache fast path (eliminates multi-minute HF Hub retry hangs when weights are cached)
    last_local_err: Exception | None = None
    for cand in candidates:
        if is_hf_repo_cached(cand):
            try:
                return _call_loader(cand, local_only=True), cand
            except Exception as exc:
                last_local_err = exc

    if offline:
        if last_local_err is not None:
            raise last_local_err
        return _call_loader(model_name, local_only=True), model_name

    # Step 2: Online download (respects existing HF_ENDPOINT; automatically fails over to hf-mirror.com)
    try:
        return _call_loader(model_name, local_only=False), model_name
    except Exception as first_err:
        if os.environ.get("HF_ENDPOINT") != "https://hf-mirror.com":
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            try:
                return _call_loader(model_name, local_only=False), model_name
            except Exception:
                pass
        if fallback_model and fallback_model != model_name:
            try:
                return _call_loader(fallback_model, local_only=False), fallback_model
            except Exception as fb_err:
                raise RuntimeError(f"Failed loading both {model_name} and {fallback_model}: {fb_err}") from first_err
        raise first_err


def _download_with_mirror_fallback(loader_fn, model_name: str, fallback_model: str | None = None, **kwargs):
    """Backward-compatible wrapper delegating to `load_hf_with_cache_first`."""
    return load_hf_with_cache_first(loader_fn, model_name, fallback_model=fallback_model, **kwargs)


CLEAN_QWEN_INSTRUCT_CHAT_TEMPLATE = (
    "{%- if tools %}\n"
    "    {{- '<|im_start|>system\\n' }}\n"
    "    {%- if messages[0].role == 'system' %}\n"
    "        {{- messages[0].content + '\\n\\n' }}\n"
    "    {%- endif %}\n"
    '    {{- "# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>" }}\n'
    "    {%- for tool in tools %}\n"
    '        {{- "\\n" }}\n'
    "        {{- tool | tojson }}\n"
    "    {%- endfor %}\n"
    '    {{- "\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\"name\\": <function-name>, \\"arguments\\": <args-json-object>}\\n</tool_call><|im_end|>\\n" }}\n'
    "{%- else %}\n"
    "    {%- if messages[0].role == 'system' %}\n"
    "        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n"
    "    {%- endif %}\n"
    "{%- endif %}\n"
    "{%- for message in messages %}\n"
    "    {%- if message.content is string %}\n"
    "        {%- set content = message.content %}\n"
    "    {%- else %}\n"
    "        {%- set content = '' %}\n"
    "    {%- endif %}\n"
    '    {%- if (message.role == "user") or (message.role == "system" and not loop.first) %}\n'
    "        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n"
    '    {%- elif message.role == "assistant" %}\n'
    "        {{- '<|im_start|>' + message.role + '\\n' + content }}\n"
    "        {%- if message.tool_calls %}\n"
    "            {%- for tool_call in message.tool_calls %}\n"
    "                {%- if (loop.first and content) or (not loop.first) %}\n"
    "                    {{- '\\n' }}\n"
    "                {%- endif %}\n"
    "                {%- if tool_call.function %}\n"
    "                    {%- set tool_call = tool_call.function %}\n"
    "                {%- endif %}\n"
    "                {{- '<tool_call>\\n{\"name\": \"' }}\n"
    "                {{- tool_call.name }}\n"
    "                {{- '\", \"arguments\": ' }}\n"
    "                {%- if tool_call.arguments is string %}\n"
    "                    {{- tool_call.arguments }}\n"
    "                {%- else %}\n"
    "                    {{- tool_call.arguments | tojson }}\n"
    "                {%- endif %}\n"
    "                {{- '}\\n</tool_call>' }}\n"
    "            {%- endfor %}\n"
    "        {%- endif %}\n"
    "        {{- '<|im_end|>\\n' }}\n"
    '    {%- elif message.role == "tool" %}\n'
    '        {%- if loop.first or (messages[loop.index0 - 1].role != "tool") %}\n'
    "            {{- '<|im_start|>user' }}\n"
    "        {%- endif %}\n"
    "        {{- '\\n<tool_response>\\n' }}\n"
    "        {{- content }}\n"
    "        {{- '\\n</tool_response>' }}\n"
    '        {%- if loop.last or (messages[loop.index0 + 1].role != "tool") %}\n'
    "            {{- '<|im_end|>\\n' }}\n"
    "        {%- endif %}\n"
    "    {%- endif %}\n"
    "{%- endfor %}\n"
    "{%- if add_generation_prompt %}\n"
    "    {{- '<|im_start|>assistant\\n' }}\n"
    "{%- endif %}"
)


def sanitize_qwen_instruct_tokenizer(tokenizer: Any, model_name: str = "") -> Any:
    """Fix Unsloth non-thinking Qwen3-Instruct tokenizers that inject `<think>\\n\\n</think>` in train mode."""
    tpl = getattr(tokenizer, "chat_template", None)
    if "thinking" not in (model_name or "").lower() and isinstance(tpl, str) and "<think>" in tpl:
        tokenizer.chat_template = CLEAN_QWEN_INSTRUCT_CHAT_TEMPLATE
    if getattr(tokenizer, "pad_token", None) in (None, "<|vision_pad|>"):
        vocab = tokenizer.get_vocab() if hasattr(tokenizer, "get_vocab") else {}
        if isinstance(vocab, dict) and "<|endoftext|>" in vocab:
            tokenizer.pad_token = "<|endoftext|>"
        elif getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_causal_lm_and_tokenizer(
    model_name: str,
    max_seq_length: int = 1280,
    load_in_4bit: bool = True,
    backend: str = "auto",
    for_training: bool = True,
    fallback_model: str | None = None,
) -> tuple[Any, Any, str, str]:
    """Load 4-bit CausalLM + Tokenizer with Unsloth (if installed) or native HF bitsandbytes+SDPA.

    Returns (model, tokenizer, resolved_backend, resolved_model_name).
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    use_unsloth = backend == "unsloth" or (backend == "auto" and unsloth_available())
    if use_unsloth:
        from unsloth import FastLanguageModel

        def _u_loader(name: str, local_files_only: bool = False):
            return FastLanguageModel.from_pretrained(
                model_name=name,
                max_seq_length=max_seq_length,
                dtype=None,
                load_in_4bit=load_in_4bit,
                local_files_only=local_files_only,
            )

        (model, tokenizer), resolved_name = load_hf_with_cache_first(_u_loader, model_name, fallback_model)
        tokenizer = sanitize_qwen_instruct_tokenizer(tokenizer, resolved_name)
        if not for_training:
            FastLanguageModel.for_inference(model)
        free_gpu_memory()
        return model, tokenizer, "unsloth", resolved_name

    # Native HF + bitsandbytes + PyTorch SDPA (Windows/Blackwell-safe)
    from transformers import AutoConfig

    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    bnb_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        if load_in_4bit
        else None
    )

    def _tok_loader(name: str, local_files_only: bool = False):
        tok = AutoTokenizer.from_pretrained(name, trust_remote_code=False, local_files_only=local_files_only)
        return sanitize_qwen_instruct_tokenizer(tok, name)

    tokenizer, resolved_name = load_hf_with_cache_first(_tok_loader, model_name, fallback_model)
    hf_cfg, _ = load_hf_with_cache_first(
        lambda name, local_files_only=False: AutoConfig.from_pretrained(
            name, trust_remote_code=False, local_files_only=local_files_only
        ),
        resolved_name,
    )
    has_prequant = hasattr(hf_cfg, "quantization_config") and hf_cfg.quantization_config is not None

    model_kwargs: dict[str, Any] = {
        "device_map": {"": 0} if torch.cuda.is_available() else "cpu",
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "use_kernels": False,  # Avoid downloading Triton-only liger-kernels on Windows
    }
    if bnb_config is not None and not has_prequant:
        model_kwargs["quantization_config"] = bnb_config
    elif not load_in_4bit:
        model_kwargs["dtype"] = compute_dtype

    model, _ = load_hf_with_cache_first(
        lambda name, local_files_only=False: AutoModelForCausalLM.from_pretrained(
            name, local_files_only=local_files_only, **model_kwargs
        ),
        resolved_name,
    )
    model.config.use_cache = not for_training
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.max_length = None
    free_gpu_memory()
    return model, tokenizer, "hf", resolved_name


def prepare_4bit_model_wddm_safe(model: Any) -> Any:
    """Prepare 4-bit model for QLoRA without PEFT's fp32 norm/lm_head upcasting bloat.

    On 8 GB Windows WDDM laptops where desktop apps hold ~5 GiB, upcasting Qwen2.5's
    151,936-vocab lm_head & embeddings to float32 adds ~1.5 GiB and triggers slow PCIe paging.
    Keeping non-quantized float layers in native bfloat16 fits cleanly in physical VRAM.
    """
    import torch

    compute_dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    for param in model.parameters():
        param.requires_grad_(False)
        if param.is_floating_point() and param.dtype == torch.float32:
            param.data = param.data.to(compute_dtype)

    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    free_gpu_memory()
    return model


class ResponseOnlyDataCollator:
    """Pad batch and mask all prompt tokens (up to assistant header) with -100.

    Guarantees SFT never computes loss on system instructions or AI-styled user inputs.
    """

    def __init__(self, tokenizer: Any, response_template: str = "<|im_start|>assistant\n", max_length: int = 1280):
        self.tokenizer = tokenizer
        self.response_template = response_template
        self.response_ids = tokenizer.encode(response_template, add_special_tokens=False)
        self.max_length = max_length
        self.pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    @staticmethod
    def _find_subsequence(seq: list[int], sub: list[int]) -> int:
        if not sub or len(sub) > len(seq):
            return -1
        # Search from end so multi-turn or template mentions match the final assistant turn start
        last_idx = -1
        n = len(sub)
        for i in range(len(seq) - n + 1):
            if seq[i : i + n] == sub:
                last_idx = i + n
        return last_idx

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        input_id_list: list[list[int]] = []
        attn_list: list[list[int]] = []
        label_list: list[list[int]] = []

        for feat in features:
            if "input_ids" in feat:
                ids = list(feat["input_ids"])[: self.max_length]
            elif "text" in feat:
                ids = self.tokenizer.encode(
                    feat["text"],
                    add_special_tokens=False,
                    truncation=True,
                    max_length=self.max_length,
                )
            else:
                raise ValueError("Feature must contain 'input_ids' or 'text'.")

            resp_start = self._find_subsequence(ids, self.response_ids)
            if resp_start == -1:
                # If prompt got truncated past assistant marker, mask entire sample to avoid corrupting model
                labels = [-100] * len(ids)
            else:
                labels = [-100] * resp_start + ids[resp_start:]

            input_id_list.append(ids)
            attn_list.append([1] * len(ids))
            label_list.append(labels)

        max_len = max(len(x) for x in input_id_list)
        padded_ids, padded_attn, padded_labels = [], [], []
        for ids, attn, labels in zip(input_id_list, attn_list, label_list):
            pad_n = max_len - len(ids)
            padded_ids.append(ids + [self.pad_token_id] * pad_n)
            padded_attn.append(attn + [0] * pad_n)
            padded_labels.append(labels + [-100] * pad_n)

        return {
            "input_ids": torch.tensor(padded_ids, dtype=torch.long),
            "attention_mask": torch.tensor(padded_attn, dtype=torch.long),
            "labels": torch.tensor(padded_labels, dtype=torch.long),
        }


def chunked_causal_lm_loss(
    outputs: Any,
    labels: Any,
    num_items_in_batch: Any = None,
    chunk_size: int = 128,
) -> Any:
    """Exact float32 CausalLM cross-entropy computed in checkpointed 128-token chunks (saves ~1 GiB VRAM on 152k vocab)."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    logits = outputs["logits"] if isinstance(outputs, dict) else outputs.logits
    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:].to(logits.device)
    seq_len = shift_labels.shape[-1]

    def _slice_ce(lg_bf16: torch.Tensor, lb: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            lg_bf16.reshape(-1, lg_bf16.shape[-1]).float(),
            lb.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )

    total_loss = logits[..., :1, :1].sum().float() * 0.0
    for st in range(0, seq_len, chunk_size):
        ed = min(st + chunk_size, seq_len)
        lb_c = shift_labels[..., st:ed]
        if (lb_c != -100).any():
            lg_c = shift_logits[..., st:ed, :]
            if lg_c.requires_grad:
                c_loss = checkpoint(_slice_ce, lg_c, lb_c, use_reentrant=False)
            else:
                c_loss = _slice_ce(lg_c, lb_c)
            total_loss = total_loss + c_loss

    denom = num_items_in_batch if num_items_in_batch is not None else (shift_labels != -100).sum().clamp(min=1)
    return total_loss / denom


def build_wddm_empty_cache_callback() -> Any:
    """Release unused cached CUDA blocks per microbatch & step to prevent Windows WDDM paging."""
    from transformers import TrainerCallback

    class _WddmCacheCallback(TrainerCallback):
        def _flush(self) -> None:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        def on_substep_end(self, args, state, control, **kwargs):
            self._flush()

        def on_step_end(self, args, state, control, **kwargs):
            self._flush()

    return _WddmCacheCallback()
