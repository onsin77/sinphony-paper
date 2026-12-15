"""Thread-safe, disk-cached, budget-capped DeepSeek API client (OpenAI-compatible REST).

Features:
- Reads `DEEPSEEK_API_KEY` from environment or local gitignored `.env` (never prints or logs the key).
- SHA-1 disk cache (`reports/deepseek_cache.jsonl`) so identical requests cost 0 tokens.
- Hard total-token budget guard (`max_tokens_budget`) to prevent runaway spend.
- Exponential backoff retry on transient HTTP 429 / 5xx / timeout errors.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"


def _load_dotenv_key(env_path: Path = PROJECT_ROOT / ".env", key_name: str = "DEEPSEEK_API_KEY") -> str | None:
    val = os.environ.get(key_name)
    if val and val.strip():
        return val.strip()
    if env_path.exists():
        for raw in env_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == key_name:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


def _cache_key(model: str, messages: list[dict[str, str]], temperature: float, top_p: float, max_tokens: int) -> str:
    payload = json.dumps(
        {
            "m": model,
            "msgs": messages,
            "t": round(float(temperature), 3),
            "p": round(float(top_p), 3),
            "mt": int(max_tokens),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


class DeepSeekBudgetExceededError(RuntimeError):
    """Raised before sending a request when session total_tokens reaches max_tokens_budget."""


class _NonRetriableDeepSeekError(RuntimeError):
    """Raised on deterministic non-retriable HTTP 4xx errors (except 429)."""


class DeepSeekClient:
    """Budget-capped, disk-cached, thread-safe client for DeepSeek chat completions."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "deepseek-chat",
        endpoint: str = DEEPSEEK_ENDPOINT,
        cache_path: Path | str = PROJECT_ROOT / "reports" / "deepseek_cache.jsonl",
        max_tokens_budget: int = 10_000_000,
        timeout_sec: int = 90,
        min_interval_sec: float = 0.05,
    ) -> None:
        self._api_key = api_key or _load_dotenv_key()
        self.model = model
        self.endpoint = endpoint
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_tokens_budget = int(max_tokens_budget)
        self.timeout_sec = int(timeout_sec)
        self.min_interval_sec = float(min_interval_sec)

        self._lock = threading.Lock()
        self._cache: dict[str, dict[str, Any]] = {}
        self.session_prompt_tokens: int = 0
        self.session_completion_tokens: int = 0
        self.session_total_tokens: int = 0
        self.session_api_calls: int = 0
        self.session_cache_hits: int = 0
        self._last_call_ts: float = 0.0
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        with open(self.cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                    if "key" in rec and "content" in rec:
                        self._cache[rec["key"]] = rec
                except Exception:
                    continue

    def _save_cache_entry(self, key: str, content: str, usage: dict[str, Any], model: str) -> None:
        entry = {"key": key, "ts": round(time.time(), 2), "model": model, "content": content, "usage": usage}
        with self._lock:
            self._cache[key] = entry
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.7,
        top_p: float = 0.92,
        max_tokens: int = 1200,
        max_retries: int = 4,
    ) -> str:
        mdl = model or self.model
        key = _cache_key(mdl, messages, temperature, top_p, max_tokens)

        with self._lock:
            if key in self._cache:
                self.session_cache_hits += 1
                return str(self._cache[key]["content"])
            if not self._api_key:
                raise RuntimeError("Missing DEEPSEEK_API_KEY in environment or local .env")
            if self.session_total_tokens >= self.max_tokens_budget:
                raise DeepSeekBudgetExceededError(
                    f"DeepSeek token budget reached: {self.session_total_tokens} >= {self.max_tokens_budget}"
                )

        body = json.dumps(
            {
                "model": mdl,
                "messages": messages,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(max_tokens),
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "vip-deaigc-hybrid/3.5",
        }

        last_err: Exception | None = None
        for attempt in range(max_retries):
            with self._lock:
                if self.session_total_tokens >= self.max_tokens_budget:
                    raise DeepSeekBudgetExceededError(
                        f"DeepSeek token budget reached: {self.session_total_tokens} >= {self.max_tokens_budget}"
                    )
                elapsed = time.perf_counter() - self._last_call_ts
                wait_s = max(0.0, self.min_interval_sec - elapsed)
                self._last_call_ts = time.perf_counter() + wait_s
            if wait_s > 0:
                time.sleep(wait_s)

            req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                data = json.loads(raw)
                choices = data.get("choices") or []
                if not choices:
                    raise RuntimeError(f"DeepSeek empty choices: {raw[:200]}")
                content = (choices[0].get("message", {}).get("content") or "").strip()
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens", 0) or 0)
                ct = int(usage.get("completion_tokens", 0) or 0)
                tt = int(usage.get("total_tokens", pt + ct) or (pt + ct))
                with self._lock:
                    self.session_prompt_tokens += pt
                    self.session_completion_tokens += ct
                    self.session_total_tokens += tt
                    self.session_api_calls += 1
                self._save_cache_entry(key, content, usage, mdl)
                return content
            except urllib.error.HTTPError as e:
                last_err = e
                if (e.code == 429 or e.code >= 500) and attempt + 1 < max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                raise _NonRetriableDeepSeekError(f"DeepSeek HTTP {e.code}: {err_body}") from e
            except _NonRetriableDeepSeekError:
                raise
            except Exception as e:
                last_err = e
                if attempt + 1 < max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(f"DeepSeek request failed: {e}") from e

        raise RuntimeError(f"DeepSeek request failed after {max_retries} retries: {last_err}")

    def usage_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "model": self.model,
                "session_api_calls": self.session_api_calls,
                "session_cache_hits": self.session_cache_hits,
                "session_prompt_tokens": self.session_prompt_tokens,
                "session_completion_tokens": self.session_completion_tokens,
                "session_total_tokens": self.session_total_tokens,
                "max_tokens_budget": self.max_tokens_budget,
            }
