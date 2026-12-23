"""Thread-safe, disk-cached, budget-capped DeepSeek API client (OpenAI-compatible REST).

Features:
- Reads `DEEPSEEK_API_KEY` from environment or local gitignored `.env` (never prints or logs the key).
- SHA-1 disk cache (`reports/deepseek_cache.jsonl`) keyed by endpoint/model/schema-version/messages.
- Conservative pre-flight total-token budget guard (`max_tokens_budget`) with worst-case concurrent reservation.
- Exponential backoff retry on transient HTTP 429 / 5xx errors (no blind post-timeout duplicate-billing retries).
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import ssl
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def _build_ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    return ctx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEEPSEEK_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEEPSEEK_CACHE_SCHEMA_VERSION = "v2"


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


def _cache_key(
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    endpoint: str = DEEPSEEK_ENDPOINT,
) -> str:
    payload = json.dumps(
        {
            "v": DEEPSEEK_CACHE_SCHEMA_VERSION,
            "ep": endpoint,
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


def _estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """Conservative upper-bound token estimate for Chinese/English academic prompts."""
    chars = sum(len(str(m.get("content", ""))) + len(str(m.get("role", ""))) for m in messages)
    return max(1, int(chars * 1.25) + 16 * max(1, len(messages)))


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        iv = int(val)
        return iv if iv > 0 else 0
    except (TypeError, ValueError):
        return 0


def _extract_usage_tokens(data: Any, est_prompt: int, fallback_completion: int) -> tuple[int, int, int]:
    """Parse API usage safely with conservative fallback (never undercounts below pt+ct or 0)."""
    usage = data.get("usage") if isinstance(data, dict) and isinstance(data.get("usage"), dict) else {}
    pt = _safe_nonneg_int(usage.get("prompt_tokens"))
    ct = _safe_nonneg_int(usage.get("completion_tokens"))
    tt = max(_safe_nonneg_int(usage.get("total_tokens")), pt + ct)
    if tt <= 0:
        pt = pt or max(1, int(est_prompt))
        ct = ct or max(0, int(fallback_completion))
        tt = pt + ct
    return pt, ct, tt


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
        self._inflight_reserved_tokens: int = 0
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
                    if "key" in rec and isinstance(rec.get("content"), str) and rec["content"].strip():
                        self._cache[rec["key"]] = rec
                except Exception:
                    continue

    def _save_cache_entry(self, key: str, content: str, usage: dict[str, Any], model: str) -> None:
        if not content or not content.strip():
            return
        entry = {"key": key, "ts": round(time.time(), 2), "model": model, "content": content, "usage": usage}
        with self._lock:
            self._cache[key] = entry
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def clear_memory_cache(self) -> None:
        with self._lock:
            self._cache.clear()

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
        req_max_tokens = max(1, int(max_tokens))
        key = _cache_key(mdl, messages, temperature, top_p, req_max_tokens, endpoint=self.endpoint)
        # Backward-compatible lookup for legacy cache entries on the default production endpoint
        legacy_key_v1 = (
            hashlib.sha1(
                json.dumps(
                    {
                        "ep": self.endpoint,
                        "m": mdl,
                        "msgs": messages,
                        "t": round(float(temperature), 3),
                        "p": round(float(top_p), 3),
                        "mt": req_max_tokens,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ).encode("utf-8")
            ).hexdigest()
            if self.endpoint == DEEPSEEK_ENDPOINT
            else ""
        )

        est_prompt = _estimate_prompt_tokens(messages)

        with self._lock:
            if key in self._cache:
                self.session_cache_hits += 1
                return str(self._cache[key]["content"])
            if legacy_key_v1 and legacy_key_v1 in self._cache:
                self.session_cache_hits += 1
                return str(self._cache[legacy_key_v1]["content"])
            if not self._api_key:
                raise RuntimeError("Missing DEEPSEEK_API_KEY in environment or local .env")
            remaining = self.max_tokens_budget - (self.session_total_tokens + self._inflight_reserved_tokens)
            if remaining <= est_prompt:
                raise DeepSeekBudgetExceededError(
                    f"DeepSeek token budget insufficient for request: remaining={remaining}, "
                    f"est_prompt={est_prompt} (used={self.session_total_tokens}, "
                    f"inflight={self._inflight_reserved_tokens}, cap={self.max_tokens_budget})"
                )
            avail_completion = remaining - est_prompt
            eff_max_tokens = min(req_max_tokens, avail_completion)
            if eff_max_tokens <= 0:
                raise DeepSeekBudgetExceededError(
                    f"DeepSeek token budget reached: {self.session_total_tokens} "
                    f"(+{self._inflight_reserved_tokens} inflight) >= {self.max_tokens_budget}"
                )
            # Reserve full worst-case upper bound: prompt + clamped completion ceiling
            reserved = est_prompt + eff_max_tokens
            self._inflight_reserved_tokens += reserved

        body = json.dumps(
            {
                "model": mdl,
                "messages": messages,
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_tokens": int(eff_max_tokens),
                "stream": False,
            },
            ensure_ascii=False,
        ).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "sinphony-paper/1.5",
            "Connection": "close",
        }
        ssl_ctx = _build_ssl_context() if self.endpoint.lower().startswith("https://") else None

        last_err: Exception | None = None
        try:
            for attempt in range(max_retries):
                with self._lock:
                    other_reserved = max(0, self._inflight_reserved_tokens - reserved)
                    if self.session_total_tokens + other_reserved + reserved > self.max_tokens_budget:
                        raise DeepSeekBudgetExceededError(
                            f"DeepSeek token budget reached: {self.session_total_tokens} (+{other_reserved} inflight) >= {self.max_tokens_budget}"
                        )
                    elapsed = time.perf_counter() - self._last_call_ts
                    wait_s = max(0.0, self.min_interval_sec - elapsed)
                    self._last_call_ts = time.perf_counter() + wait_s
                if wait_s > 0:
                    time.sleep(wait_s)

                req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec, context=ssl_ctx) as resp:
                        raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError as je:
                        # Server already responded HTTP 200 (may have billed prompt + completion) -> account full reserved bound
                        with self._lock:
                            self.session_prompt_tokens += est_prompt
                            self.session_completion_tokens += eff_max_tokens
                            self.session_total_tokens += reserved
                            self.session_api_calls += 1
                        raise _NonRetriableDeepSeekError(f"DeepSeek returned malformed JSON: {raw[:200]}") from je

                    # Validate schema while guaranteeing HTTP 200 responses are ALWAYS accounted before raising!
                    schema_err: str | None = None
                    content = ""
                    if not isinstance(data, dict):
                        schema_err = f"DeepSeek response must be JSON object, got {type(data).__name__}"
                    else:
                        choices = data.get("choices")
                        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                            schema_err = f"DeepSeek empty/invalid choices: {raw[:200]}"
                        else:
                            msg_obj = choices[0].get("message")
                            if not isinstance(msg_obj, dict) or not isinstance(msg_obj.get("content"), str):
                                schema_err = f"DeepSeek missing string message.content: {raw[:200]}"
                            else:
                                content = msg_obj["content"].strip()
                                if not content:
                                    schema_err = "DeepSeek returned empty message content"

                    fallback_ct = eff_max_tokens if schema_err else max(1, int(len(content) * 1.25))
                    pt, ct, tt = _extract_usage_tokens(data, est_prompt, fallback_ct)
                    usage = data.get("usage") if isinstance(data, dict) and isinstance(data.get("usage"), dict) else {}
                    with self._lock:
                        self.session_prompt_tokens += pt
                        self.session_completion_tokens += ct
                        self.session_total_tokens += tt
                        self.session_api_calls += 1
                    if schema_err:
                        raise _NonRetriableDeepSeekError(schema_err)
                    self._save_cache_entry(key, content, usage, mdl)
                    return content
                except urllib.error.HTTPError as e:
                    last_err = e
                    if (e.code == 429 or e.code >= 500) and attempt + 1 < max_retries:
                        time.sleep(min(1.5 * (2**attempt), 8.0))
                        continue
                    err_body = ""
                    try:
                        err_body = e.read().decode("utf-8", errors="replace")[:300]
                    except Exception:
                        pass
                    raise _NonRetriableDeepSeekError(f"DeepSeek HTTP {e.code}: {err_body}") from e
                except _NonRetriableDeepSeekError:
                    raise
                except (TimeoutError, socket.timeout) as e:
                    # Post-send timeout may have been billed up to reserved bound -> account conservatively, no blind retry
                    with self._lock:
                        self.session_prompt_tokens += est_prompt
                        self.session_completion_tokens += eff_max_tokens
                        self.session_total_tokens += reserved
                        self.session_api_calls += 1
                    raise RuntimeError(f"DeepSeek request timed out (no duplicate retry): {e}") from e
                except urllib.error.URLError as e:
                    if isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout)):
                        with self._lock:
                            self.session_prompt_tokens += est_prompt
                            self.session_completion_tokens += eff_max_tokens
                            self.session_total_tokens += reserved
                            self.session_api_calls += 1
                        raise RuntimeError(f"DeepSeek request timed out (no duplicate retry): {e}") from e
                    last_err = e
                    if attempt + 1 < min(max_retries, 2):
                        time.sleep(1.0)
                        continue
                    raise RuntimeError(f"DeepSeek connection failed: {e}") from e
                except Exception as e:
                    raise RuntimeError(f"DeepSeek request failed: {e}") from e

            raise RuntimeError(f"DeepSeek request failed after {max_retries} retries: {last_err}")
        finally:
            with self._lock:
                self._inflight_reserved_tokens = max(0, self._inflight_reserved_tokens - reserved)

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
