"""Official Tencent Cloud EdgeOne Makers Zhuque (@makers/zhuque-text) API client.

Features:
- Loads `MAKERS_MODELS_KEY` from environment or local gitignored `.env` (never logs or echoes the key).
- Local SHA-1 disk cache (`reports/zhuque_cache.jsonl`) so identical texts are never billed twice.
- Strict hard token budget guard (`max_tokens_budget`) based on `makers_models_usage.total_tokens`.
- Automatic backoff retry on transient HTTP 429 / 5xx errors.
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
ZHUQUE_ENDPOINT = "https://ai-gateway.edgeone.link/v1/providers/zhuque-text/classify"


def _load_dotenv_key(env_path: Path = PROJECT_ROOT / ".env", key_name: str = "MAKERS_MODELS_KEY") -> str | None:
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


def _cache_key(text: str, is_merge: bool) -> str:
    h = hashlib.sha1(f"{int(is_merge)}||{text}".encode("utf-8")).hexdigest()
    return h


class ZhuqueBudgetExceededError(RuntimeError):
    """Raised before sending a request when cumulative billed tokens reach max_tokens_budget."""


class _NonRetriableZhuqueError(RuntimeError):
    """Raised on deterministic API/client errors that should fail fast without backoff retries."""


class ZhuqueClient:
    """Budget-capped, disk-cached client for Tencent Zhuque text detection API."""

    def __init__(
        self,
        api_key: str | None = None,
        cache_path: Path | str = PROJECT_ROOT / "reports" / "zhuque_cache.jsonl",
        max_tokens_budget: int = 45_000,
        timeout_sec: int = 45,
        min_interval_sec: float = 0.25,
    ) -> None:
        self._api_key = api_key or _load_dotenv_key()
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_tokens_budget = int(max_tokens_budget)
        self.timeout_sec = int(timeout_sec)
        self.min_interval_sec = float(min_interval_sec)

        self._cache: dict[str, dict[str, Any]] = {}
        self.session_billed_tokens: int = 0
        self._inflight_reserved_tokens: int = 0
        self.session_cache_hits: int = 0
        self.session_api_calls: int = 0
        self._last_call_ts: float = 0.0
        self._lock = threading.Lock()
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
                    if "key" in rec and "response" in rec:
                        self._cache[rec["key"]] = rec["response"]
                except Exception:
                    continue

    def _save_cache_entry(self, key: str, response: dict[str, Any]) -> None:
        with self._lock:
            self._cache[key] = response
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "ts": round(time.time(), 2), "response": response}, ensure_ascii=False) + "\n")

    def classify(self, text: str, is_merge: bool = False, max_retries: int = 4) -> dict[str, Any]:
        """Classify text via Zhuque API (thread-safe, cached locally, guarded by hard token budget)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return {
                "status": "success",
                "softmax_confidence": 0.0,
                "ratio_confidence": 0.0,
                "labels_ratio": {"0": 1.0, "1": 0.0, "2": 0.0},
                "segment_labels": [],
                "makers_models_usage": {"total_tokens": 0},
            }

        key = _cache_key(cleaned, is_merge)
        est_tokens = max(1, int(len(cleaned) * 1.15))
        with self._lock:
            if key in self._cache:
                self.session_cache_hits += 1
                return self._cache[key]

            if not self._api_key:
                raise RuntimeError("Missing MAKERS_MODELS_KEY in environment or local .env")

            if self.session_billed_tokens + self._inflight_reserved_tokens >= self.max_tokens_budget:
                raise ZhuqueBudgetExceededError(
                    f"Zhuque hard token budget reached: {self.session_billed_tokens} (+{self._inflight_reserved_tokens} inflight) >= {self.max_tokens_budget}"
                )
            self._inflight_reserved_tokens += est_tokens

        payload = json.dumps({"text": cleaned, "is_merge": bool(is_merge)}, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "User-Agent": "vip-deaigc-audit/3.0",
        }

        last_err: Exception | None = None
        try:
            for attempt in range(max_retries):
                with self._lock:
                    if self.session_billed_tokens >= self.max_tokens_budget:
                        raise ZhuqueBudgetExceededError(
                            f"Zhuque hard token budget reached: {self.session_billed_tokens} >= {self.max_tokens_budget}"
                        )
                    elapsed = time.perf_counter() - self._last_call_ts
                    wait_s = max(0.0, self.min_interval_sec - elapsed)
                    self._last_call_ts = time.perf_counter() + wait_s
                if wait_s > 0:
                    time.sleep(wait_s)

                req = urllib.request.Request(ZHUQUE_ENDPOINT, data=payload, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                        raw = resp.read().decode("utf-8", errors="replace")
                    data = json.loads(raw)
                    if data.get("status") != "success":
                        raise _NonRetriableZhuqueError(
                            f"Zhuque API returned non-success status: {data.get('status')} | {data.get('msg')}"
                        )
                    billed = int(data.get("makers_models_usage", {}).get("total_tokens", 0) or 0)
                    with self._lock:
                        self.session_billed_tokens += billed
                        self.session_api_calls += 1
                    self._save_cache_entry(key, data)
                    return data
                except _NonRetriableZhuqueError:
                    raise
                except urllib.error.HTTPError as e:
                    last_err = e
                    if (e.code == 429 or e.code >= 500) and attempt + 1 < max_retries:
                        time.sleep(1.5 * (2**attempt))
                        continue
                    body = ""
                    try:
                        body = e.read().decode("utf-8", errors="replace")[:300]
                    except Exception:
                        pass
                    raise _NonRetriableZhuqueError(f"Zhuque HTTP {e.code}: {body}") from e
                except Exception as e:
                    last_err = e
                    if attempt + 1 < max_retries:
                        time.sleep(1.5 * (2**attempt))
                        continue
                    raise RuntimeError(f"Zhuque request failed: {e}") from e

            raise RuntimeError(f"Zhuque request failed after {max_retries} retries: {last_err}")
        finally:
            with self._lock:
                self._inflight_reserved_tokens = max(0, self._inflight_reserved_tokens - est_tokens)

    def classify_paragraphs(self, paragraphs: list[str], is_merge: bool = False) -> list[dict[str, Any]]:
        """Score each paragraph independently and return normalized per-paragraph metrics."""
        results: list[dict[str, Any]] = []
        for idx, para in enumerate(paragraphs):
            resp = self.classify(para, is_merge=is_merge)
            segs = resp.get("segment_labels") or []
            labels_ratio = resp.get("labels_ratio") or {}
            if segs:
                top_seg = max(segs, key=lambda s: float(s.get("conf", 0.0)))
                seg_label = int(top_seg.get("label", 0))
                seg_conf = float(top_seg.get("conf", resp.get("softmax_confidence", 0.0)))
            else:
                seg_label = 0
                seg_conf = float(resp.get("softmax_confidence", 0.0))
            results.append(
                {
                    "idx": idx,
                    "label": seg_label,  # 0=Human, 1=AI, 2=Suspected AI
                    "softmax_confidence": round(float(resp.get("softmax_confidence", seg_conf)), 4),
                    "ratio_confidence": round(float(resp.get("ratio_confidence", 0.0)), 4),
                    "human_ratio": round(float(labels_ratio.get("0", 0.0)), 4),
                    "ai_ratio": round(float(labels_ratio.get("1", 0.0)), 4),
                    "suspected_ratio": round(float(labels_ratio.get("2", 0.0)), 4),
                    "billed_tokens": int(resp.get("makers_models_usage", {}).get("total_tokens", 0) or 0),
                }
            )
        return results

    def usage_summary(self) -> dict[str, int]:
        with self._lock:
            return {
                "session_api_calls": self.session_api_calls,
                "session_cache_hits": self.session_cache_hits,
                "session_billed_tokens": self.session_billed_tokens,
                "max_tokens_budget": self.max_tokens_budget,
            }
