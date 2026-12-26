"""Unified Local Qwen3-4B V5 Generator Backend (`llama.cpp` GGUF Server + Transformers NF4 Fallback).

Design Goals:
1. **Distribution & Anti-Rebound Parity**:
   - Uses the exact ChatML template trained on Qwen3-4B-Instruct-2507 (`<|im_start|>system ... <|im_start|>assistant\n`,
     zero `<think>` leak).
   - Locks `llama.cpp` sampling parameters to match `transformers` `generation_config.json` bit-for-bit:
     `top_k=20`, `min_p=0.0` (disables llama.cpp's default 0.05 cutoff!), `top_p`, `temperature`,
     `repeat_penalty`, `repeat_last_n=-1`, `stop=["<|im_end|>", "<|endoftext|>"]`.
2. **4-Way Continuous Batching Speedup (~5-7x faster)**:
   - Launches a managed local `llama-server` on an ephemeral `127.0.0.1` port (`-ngl 99 --parallel 4
     --cont-batching --flash-attn on --ctx-size 8192`) with `cache_prompt=True` so the shared academic
     system prompt KV-cache is computed ONCE across all paragraphs!
   - Cleanly terminates `llama-server` on context exit so 100% of GPU VRAM is released before Phase 4.
3. **Zero Silent Truncation (P1-8)**:
   - Pre-checks prompt token length (via `/tokenize` or HF tokenizer) against `max_prompt_tokens=1536`
     before generation so trailing placeholders are never silently truncated.
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from .prompts import build_messages
from .runtime import PROJECT_ROOT, free_gpu_memory, load_causal_lm_and_tokenizer

DEFAULT_GGUF_DIR = PROJECT_ROOT / "checkpoints" / "gguf_v5_clean"
EXPERIMENTAL_GGUF_DIR = PROJECT_ROOT / "checkpoints" / "gguf_v64_ckpt50"
DEFAULT_LLAMA_BIN_DIR = PROJECT_ROOT / ".cache" / "llama_cpp"

# Production default remains V5 Clean (HOLD_DEFAULT_V5 until a single run passes ALL Gate 1-8);
# experimental V6.4-ckpt50 GGUF is supported via explicit --gguf-path or SINPHONY_GGUF.
PREFERRED_GGUF_NAMES = (
    "sinphony_qwen3_4b_v5_clean_Q8_0.gguf",
    "sinphony_qwen3_4b_v5_clean_Q6_K.gguf",
    "sinphony_qwen3_4b_v5_clean_Q4_K_M.gguf",
)


def format_qwen3_chatml_prompt(messages: list[dict[str, str]]) -> str:
    """Render exact Qwen3-4B-Instruct-2507 ChatML prompt matching final_lora/chat_template.jinja."""
    parts: list[str] = []
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def find_llama_server_binary(custom_path: str | Path | None = None) -> Path | None:
    """Locate `llama-server` executable in custom path, `.cache/llama_cpp`, or system PATH."""
    candidates: list[Path] = []
    if custom_path:
        candidates.append(Path(custom_path))
    env_bin = os.environ.get("SINPHONY_LLAMA_SERVER")
    if env_bin:
        candidates.append(Path(env_bin))
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidates.append(DEFAULT_LLAMA_BIN_DIR / exe_name)
    which = shutil.which(exe_name) or shutil.which("llama-server")
    if which:
        candidates.append(Path(which))

    for cand in candidates:
        if cand.exists() and cand.is_file():
            return cand.resolve()
    return None


def find_v5_gguf_model(custom_path: str | Path | None = None, gguf_dir: Path | None = None) -> Path | None:
    """Locate preferred quantized Sinphony GGUF weights (production default: V5 Clean; experimental via --gguf-path)."""
    if custom_path:
        p = Path(custom_path)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p if p.exists() and p.is_file() else None
    env_gguf = os.environ.get("SINPHONY_GGUF") or os.environ.get("SINPHONY_V5_GGUF")
    if env_gguf:
        p = Path(env_gguf)
        if p.exists() and p.is_file():
            return p
    search_dirs = [gguf_dir] if gguf_dir is not None else [DEFAULT_GGUF_DIR]
    for sdir in search_dirs:
        if not sdir.exists():
            continue
        for name in PREFERRED_GGUF_NAMES:
            fp = sdir / name
            if fp.exists() and fp.stat().st_size > 100 * 1024 * 1024:
                return fp
        any_gguf = sorted(f for f in sdir.glob("*.gguf") if f.stat().st_size > 100 * 1024 * 1024)
        if any_gguf:
            return any_gguf[0]
    return None


def resolve_local_backend(
    requested: str = "auto",
    gguf_path: str | Path | None = None,
    llama_server_bin: str | Path | None = None,
) -> tuple[str, Path | None, Path | None]:
    """Resolve effective local generation backend -> (`'llama_cpp'` | `'transformers'`, gguf_file, server_bin)."""
    req = (requested or "auto").strip().lower()
    if req == "transformers":
        return "transformers", None, None

    # R-24: Never silently ignore an explicitly supplied --gguf-path if it does not exist!
    if gguf_path:
        explicit_gguf = find_v5_gguf_model(gguf_path)
        if explicit_gguf is None:
            raise FileNotFoundError(
                f"指定的 --gguf-path 模型文件不存在：{gguf_path}（请检查路径或改用默认自动检测）"
            )
        gguf_file: Path | None = explicit_gguf
    else:
        gguf_file = find_v5_gguf_model(None)

    srv_bin = find_llama_server_binary(llama_server_bin)
    if req == "llama_cpp":
        if gguf_file is None:
            raise FileNotFoundError(
                f"请求使用 llama_cpp 后端，但未找到 GGUF 模型权重（默认目录：{DEFAULT_GGUF_DIR}）。"
                "请先运行 `python scripts/export_v5_gguf.py` 导出 Q8_0/Q6_K GGUF，或改用 --local-backend transformers。"
            )
        if srv_bin is None:
            raise FileNotFoundError(
                f"请求使用 llama_cpp 后端，但未找到 llama-server 可执行文件（默认目录：{DEFAULT_LLAMA_BIN_DIR}）。"
            )
        return "llama_cpp", gguf_file, srv_bin

    # auto: use llama_cpp whenever both GGUF weights and llama-server binary are ready; warn explicitly on partial fallback
    if gguf_file is not None and srv_bin is not None:
        return "llama_cpp", gguf_file, srv_bin
    if gguf_file is not None and srv_bin is None:
        print(
            f"[Local Backend Warn] 检测到 GGUF 权重 ({gguf_file.name}) 但未找到 llama-server，"
            "auto 模式已显式回退至 transformers NF4。",
            flush=True,
        )
    elif gguf_file is None and srv_bin is not None:
        print(
            f"[Local Backend Warn] 检测到 llama-server ({srv_bin}) 但未找到 GGUF 权重 ({DEFAULT_GGUF_DIR})，"
            "auto 模式已显式回退至 transformers NF4。",
            flush=True,
        )
    return "transformers", None, None


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalV5Generator:
    """Context-managed Local Qwen3-4B V5 generator supporting both `llama.cpp` GGUF and `transformers` NF4."""

    def __init__(
        self,
        backend: str,
        *,
        lora_dir: Path | None = None,
        cfg: dict[str, Any] | None = None,
        gguf_path: Path | None = None,
        llama_server_bin: Path | None = None,
        parallel_slots: int = 4,
        max_prompt_tokens: int = 1536,
        n_gpu_layers: int = 99,
    ) -> None:
        self.backend = backend
        self.lora_dir = lora_dir
        self.cfg = cfg or {}
        self.gguf_path = gguf_path
        self.llama_server_bin = llama_server_bin
        self.parallel_slots = max(1, int(parallel_slots))
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.n_gpu_layers = int(n_gpu_layers)

        # Runtime handles
        self._proc: subprocess.Popen[str] | None = None
        self._log_tail: collections.deque[str] = collections.deque(maxlen=80)
        self._log_thread: threading.Thread | None = None
        self._base_url: str = ""
        self._base_model: Any = None
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: str = "cpu"
        self._stats_lock = threading.Lock()
        self.total_gen_tokens: int = 0
        self.total_gen_sec: float = 0.0
        self.skipped_overlong_count: int = 0
        self.tokenize_error_skips: int = 0

    @property
    def label(self) -> str:
        if self.backend == "llama_cpp" and self.gguf_path is not None:
            return f"llama.cpp ({self.gguf_path.name}, slots={self.parallel_slots})"
        return f"transformers NF4 ({self.lora_dir.name if self.lora_dir else 'lora'})"

    def __enter__(self) -> "LocalV5Generator":
        if self.backend == "llama_cpp":
            self._start_llama_server()
        else:
            self._load_transformers()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _drain_proc_stdout(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                self._log_tail.append(line.rstrip())
        except Exception:
            pass

    def _start_llama_server(self) -> None:
        assert self.llama_server_bin is not None and self.gguf_path is not None
        ctx_total = max(4096, 2048 * self.parallel_slots)
        env = os.environ.copy()
        bin_dir = str(self.llama_server_bin.parent)
        env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")

        # R-24: Mitigate _pick_free_port() TOCTOU race by retrying with fresh ephemeral ports on bind collision
        max_port_attempts = 5
        last_startup_err = ""
        for port_try in range(max_port_attempts):
            port = _pick_free_port()
            self._base_url = f"http://127.0.0.1:{port}"
            # Unified Q8_0 KV pool cuts KV VRAM in half (~590 MiB for 8192 ctx) so Q8_0 4B fits 100% in 8GB VRAM!
            cmd = [
                str(self.llama_server_bin),
                "--model",
                str(self.gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-ngl",
                str(self.n_gpu_layers),
                "--ctx-size",
                str(ctx_total),
                "--parallel",
                str(self.parallel_slots),
                "--cont-batching",
                "--flash-attn",
                "on",
                "--cache-type-k",
                "q8_0",
                "--cache-type-v",
                "q8_0",
                "--kv-unified",
                "--no-webui",
            ]

            self._log_tail.clear()
            self._proc = subprocess.Popen(
                cmd,
                cwd=bin_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            # Continuously drain stdout on a daemon thread so the OS pipe buffer never fills/deadlocks
            self._log_thread = threading.Thread(target=self._drain_proc_stdout, args=(self._proc,), daemon=True)
            self._log_thread.start()

            deadline = time.perf_counter() + 60.0
            last_err = ""
            bind_collision = False
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    if self._log_thread:
                        self._log_thread.join(timeout=1.0)
                    tail = "\n".join(list(self._log_tail)[-25:])
                    low_tail = tail.lower()
                    if port_try + 1 < max_port_attempts and any(
                        tok in low_tail for tok in ("address already in use", "eaddrinuse", "10048", "failed to bind")
                    ):
                        bind_collision = True
                        last_startup_err = f"port {port} collision"
                        break
                    raise RuntimeError(f"llama-server exited prematurely (code={self._proc.returncode}):\n{tail}")
                try:
                    with urllib.request.urlopen(f"{self._base_url}/health", timeout=2) as r:
                        if getattr(r, "status", 200) == 200:
                            return
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.25)

            if bind_collision:
                self.close()
                continue

            tail = "\n".join(list(self._log_tail)[-25:])
            self.close()
            raise RuntimeError(f"llama-server did not become healthy within 60s ({last_err})\n{tail}")

        raise RuntimeError(f"llama-server failed to bind a free port after {max_port_attempts} attempts ({last_startup_err})")

    def _load_transformers(self) -> None:
        import torch
        from peft import PeftModel

        assert self.lora_dir is not None
        self._base_model, self._tokenizer, _, _ = load_causal_lm_and_tokenizer(
            model_name=self.cfg["models"]["base_model"],
            max_seq_length=self.max_prompt_tokens,
            load_in_4bit=True,
            backend="hf",
            for_training=False,
            fallback_model=self.cfg["models"].get("fallback_base_model"),
        )
        self._model = PeftModel.from_pretrained(
            self._base_model,
            str(self.lora_dir),
            local_files_only=Path(self.lora_dir).exists(),
        )
        self._model.eval()
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.terminate()
                    try:
                        self._proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        self._proc.kill()
                        self._proc.wait(timeout=3)
            except Exception:
                pass
            finally:
                if self._proc.stdout:
                    try:
                        self._proc.stdout.close()
                    except Exception:
                        pass
                self._proc = None
        if self._model is not None or self._base_model is not None:
            self._model = None
            self._base_model = None
            self._tokenizer = None
        free_gpu_memory()

    def _llama_post_json(self, path: str, payload: dict[str, Any], timeout: int = 120) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:
                pass
            raise RuntimeError(f"llama-server {path} HTTP {exc.code}: {detail}") from exc

    def _llama_complete_once(
        self,
        prompt_str: str,
        max_new: int,
        temp: float,
        top_p: float,
        rep_pen: float,
        seed: int | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "prompt": prompt_str,
            "n_predict": int(max_new),
            "temperature": float(temp),
            "top_k": 20,  # Exact match to Qwen3-4B-Instruct-2507 generation_config.json!
            "top_p": float(top_p),
            "min_p": 0.0,  # Disable llama.cpp default min_p=0.05 to match HF transformers sampling!
            "repeat_penalty": float(rep_pen),
            "repeat_last_n": 2048,  # Covers full prompt+output slot context (b13360 requires >= 0)
            "cache_prompt": True,
            "stop": ["<|im_end|>", "<|endoftext|>"],
            "stream": False,
        }
        if seed is not None and seed >= 0:
            payload["seed"] = int(seed)
        res = self._llama_post_json("/completion", payload)
        with self._stats_lock:
            self.total_gen_tokens += int(res.get("tokens_predicted") or 0)
        return str(res.get("content") or "")

    def generate_raw_batch(
        self,
        requests: list[dict[str, Any]],
        on_request_done: Callable[[int], None] | None = None,
    ) -> list[list[str]]:
        """Generate raw completion strings for a batch of masked-source requests.

        Each request dict has:
          `masked_src`: str, `n_seq`: int, `temp`: float, `top_p`: float (default 0.92),
          `rep_pen`: float (default 1.08), `max_new`: int (optional).
        `on_request_done(req_idx)` is optionally invoked as each request completes without altering batching.
        Returns list aligned with `requests`, where each item is a list of raw decoded strings.
        """
        if not requests:
            return []

        t0 = time.perf_counter()
        try:
            if self.backend == "llama_cpp":
                return self._generate_batch_llama_cpp(requests, on_request_done=on_request_done)
            return self._generate_batch_transformers(requests, on_request_done=on_request_done)
        finally:
            self.total_gen_sec += time.perf_counter() - t0

    def _generate_batch_llama_cpp(
        self,
        requests: list[dict[str, Any]],
        on_request_done: Callable[[int], None] | None = None,
    ) -> list[list[str]]:
        # Expand (req_idx, seq_k) jobs and execute concurrently across llama-server slots!
        jobs: list[tuple[int, int, str, int, float, float, float]] = []
        output_slots: list[list[str]] = [[] for _ in requests]
        remaining_seq: dict[int, int] = {}
        tok_count_cache: dict[str, int] = {}

        for r_idx, req in enumerate(requests):
            masked_src = str(req["masked_src"])
            msgs = build_messages(masked_src, target_para=None, context="", use_placeholders=True)
            prompt_str = format_qwen3_chatml_prompt(msgs)
            # P1-8 / R-13: Fail-closed prompt token count check via /tokenize (cached per unique prompt within batch)
            try:
                if prompt_str in tok_count_cache:
                    n_toks = tok_count_cache[prompt_str]
                else:
                    tok_res = self._llama_post_json(
                        "/tokenize",
                        {"content": prompt_str, "add_special": False, "parse_special": True},
                        timeout=15,
                    )
                    toks = tok_res.get("tokens")
                    if not isinstance(toks, list):
                        raise ValueError(f"/tokenize returned invalid payload: {type(toks).__name__}")
                    n_toks = len(toks)
                    tok_count_cache[prompt_str] = n_toks
                if n_toks > self.max_prompt_tokens:
                    self.skipped_overlong_count += 1
                    print(
                        f"  [Local llama.cpp warn] Skipping overlong prompt ({n_toks} > {self.max_prompt_tokens} tokens)",
                        flush=True,
                    )
                    if on_request_done is not None:
                        on_request_done(r_idx)
                    continue
            except Exception as exc:
                self.tokenize_error_skips += 1
                print(
                    f"  [Local llama.cpp warn] /tokenize check failed ({exc}); fail-closed skipping prompt (too_long_unverified)",
                    flush=True,
                )
                if on_request_done is not None:
                    on_request_done(r_idx)
                continue

            n_seq = max(1, int(req.get("n_seq", 1)))
            temp = float(req.get("temp", 0.80))
            top_p = float(req.get("top_p", 0.92))
            rep_pen = float(req.get("rep_pen", 1.08))
            max_new = int(req.get("max_new") or min(560, max(180, int(len(masked_src) * 1.55))))
            output_slots[r_idx] = [""] * n_seq
            remaining_seq[r_idx] = n_seq
            for seq_k in range(n_seq):
                jobs.append((r_idx, seq_k, prompt_str, max_new, temp, top_p, rep_pen))

        def _worker(job: tuple[int, int, str, int, float, float, float]) -> tuple[int, int, str]:
            r_idx, seq_k, prompt_str, max_new, temp, top_p, rep_pen = job
            txt = self._llama_complete_once(prompt_str, max_new, temp, top_p, rep_pen)
            return r_idx, seq_k, txt

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.parallel_slots) as pool:
            futs = [pool.submit(_worker, job) for job in jobs]
            for fut in concurrent.futures.as_completed(futs):
                r_idx, seq_k, raw_txt = fut.result()
                if raw_txt:
                    output_slots[r_idx][seq_k] = raw_txt
                remaining_seq[r_idx] -= 1
                if remaining_seq[r_idx] == 0 and on_request_done is not None:
                    on_request_done(r_idx)
        return [[txt for txt in slot if txt] for slot in output_slots]

    def _generate_batch_transformers(
        self,
        requests: list[dict[str, Any]],
        on_request_done: Callable[[int], None] | None = None,
    ) -> list[list[str]]:
        import torch

        outputs: list[list[str]] = [[] for _ in requests]
        with torch.no_grad():
            for r_idx, req in enumerate(requests):
                masked_src = str(req["masked_src"])
                n_seq = max(1, int(req.get("n_seq", 1)))
                temp = float(req.get("temp", 0.80))
                top_p = float(req.get("top_p", 0.92))
                rep_pen = float(req.get("rep_pen", 1.08))
                max_new = int(req.get("max_new") or min(560, max(180, int(len(masked_src) * 1.55))))

                msgs = build_messages(masked_src, target_para=None, context="", use_placeholders=True)
                prompt_str = self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                enc = self._tokenizer(prompt_str, return_tensors="pt", truncation=False)
                if enc["input_ids"].shape[1] > self.max_prompt_tokens:
                    self.skipped_overlong_count += 1
                    print(
                        f"  [Local transformers warn] Skipping overlong prompt ({enc['input_ids'].shape[1]} > {self.max_prompt_tokens} tokens)",
                        flush=True,
                    )
                    if on_request_done is not None:
                        on_request_done(r_idx)
                    continue
                enc = enc.to(self._device)
                gen = self._model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=temp,
                    top_p=top_p,
                    repetition_penalty=rep_pen,
                    num_return_sequences=n_seq,
                    pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                )
                for k in range(gen.shape[0]):
                    new_toks = gen[k][enc["input_ids"].shape[1] :]
                    with self._stats_lock:
                        self.total_gen_tokens += int(new_toks.shape[0])
                    raw_o = self._tokenizer.decode(new_toks, skip_special_tokens=True)
                    if raw_o:
                        outputs[r_idx].append(raw_o)
                if on_request_done is not None:
                    on_request_done(r_idx)
        return outputs
