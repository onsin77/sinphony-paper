"""Official Tencent Cloud EdgeOne Makers Zhuque (@makers/zhuque-text) API client.

Features:
- Loads `MAKERS_MODELS_KEY` from environment or local gitignored `.env` (never logs or echoes the key).
- Local SHA-1 disk cache (`reports/zhuque_cache.jsonl`) keyed by schema version + endpoint + merge flag + text.
- Conservative pre-flight token budget guard (`max_tokens_budget`) with strict concurrent reservation.
- Strict response schema validation (status, numeric ranges, segment_labels structure).
- Automatic backoff retry on transient HTTP 429 / 5xx errors (no blind post-timeout duplicate-billing retries).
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
    # OpenSSL 3.x raises UNEXPECTED_EOF_WHILE_READING when edge proxies close TLS without close_notify
    ctx.options |= getattr(ssl, "OP_IGNORE_UNEXPECTED_EOF", 0)
    return ctx


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZHUQUE_ENDPOINT = "https://ai-gateway.edgeone.link/v1/providers/zhuque-text/classify"
ZHUQUE_CACHE_SCHEMA_VERSION = "v2"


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


def _cache_key(text: str, is_merge: bool, endpoint: str = ZHUQUE_ENDPOINT) -> str:
    return hashlib.sha1(f"{ZHUQUE_CACHE_SCHEMA_VERSION}||{endpoint}||{int(is_merge)}||{text}".encode("utf-8")).hexdigest()


def _legacy_cache_key(text: str, is_merge: bool) -> str:
    return hashlib.sha1(f"{int(is_merge)}||{text}".encode("utf-8")).hexdigest()


def _safe_nonneg_int(val: Any) -> int:
    if isinstance(val, bool) or val is None:
        return 0
    try:
        iv = int(val)
        return iv if iv > 0 else 0
    except (TypeError, ValueError):
        return 0


def _is_prob_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and (-1e-6 <= float(val) <= 1.0 + 1e-6)


def _validate_zhuque_response(data: Any) -> None:
    """Strictly validate Zhuque API payload structure, types, and value ranges (R-08)."""
    if not isinstance(data, dict) or data.get("status") != "success":
        st = data.get("status") if isinstance(data, dict) else type(data).__name__
        msg = data.get("msg", "") if isinstance(data, dict) else ""
        raise _NonRetriableZhuqueError(f"Zhuque API returned non-success status: {st} | {msg}")

    has_conf = False
    if "softmax_confidence" in data and data["softmax_confidence"] is not None:
        if not _is_prob_number(data["softmax_confidence"]):
            raise _NonRetriableZhuqueError(f"Zhuque response invalid softmax_confidence: {data['softmax_confidence']!r}")
        has_conf = True

    has_ratios = False
    if "labels_ratio" in data and data["labels_ratio"] is not None:
        lr = data["labels_ratio"]
        if not isinstance(lr, dict):
            raise _NonRetriableZhuqueError("Zhuque response labels_ratio must be a dict")
        if lr:
            for k, v in lr.items():
                if not _is_prob_number(v):
                    raise _NonRetriableZhuqueError(f"Zhuque response invalid labels_ratio[{k!r}]: {v!r}")
            if any(k in lr for k in ("0", "1", "2")):
                has_ratios = True

    if not has_conf and not has_ratios:
        raise _NonRetriableZhuqueError("Zhuque response missing valid softmax_confidence and labels_ratio")

    if "segment_labels" in data and data["segment_labels"] is not None:
        segs = data["segment_labels"]
        if not isinstance(segs, list):
            raise _NonRetriableZhuqueError("Zhuque response segment_labels must be a list")
        for idx, seg in enumerate(segs):
            if not isinstance(seg, dict):
                raise _NonRetriableZhuqueError(f"Zhuque response segment_labels[{idx}] must be a dict")
            if "label" in seg and seg["label"] is not None:
                lbl = seg["label"]
                if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl not in (0, 1, 2):
                    raise _NonRetriableZhuqueError(f"Zhuque response segment_labels[{idx}].label invalid: {lbl!r}")
            if "conf" in seg and seg["conf"] is not None:
                if not _is_prob_number(seg["conf"]):
                    raise _NonRetriableZhuqueError(f"Zhuque response segment_labels[{idx}].conf invalid: {seg['conf']!r}")
            if "position" in seg and seg["position"] is not None:
                pos = seg["position"]
                if (
                    not isinstance(pos, (list, tuple))
                    or len(pos) != 2
                    or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in pos)
                ):
                    raise _NonRetriableZhuqueError(f"Zhuque response segment_labels[{idx}].position invalid: {pos!r}")


class ZhuqueBudgetExceededError(RuntimeError):
    """Raised before sending a request when cumulative billed + reserved tokens exceed max_tokens_budget."""


class _NonRetriableZhuqueError(RuntimeError):
    """Raised on deterministic API/client/schema errors that should fail fast without backoff retries."""


class ZhuqueClient:
    """Budget-capped, disk-cached client for Tencent Zhuque text detection API."""

    def __init__(
        self,
        api_key: str | None = None,
        endpoint: str = ZHUQUE_ENDPOINT,
        cache_path: Path | str = PROJECT_ROOT / "reports" / "zhuque_cache.jsonl",
        max_tokens_budget: int = 45_000,
        timeout_sec: int = 45,
        min_interval_sec: float = 0.25,
        cache_only: bool = False,
    ) -> None:
        self.cache_only = bool(cache_only)
        self._api_key = "" if self.cache_only else (api_key or _load_dotenv_key())
        self.endpoint = endpoint
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_tokens_budget = int(max_tokens_budget)
        self.timeout_sec = int(timeout_sec)
        self.min_interval_sec = float(min_interval_sec)

        self._cache: dict[str, dict[str, Any]] = {}
        self.session_billed_tokens: int = 0
        self.session_cached_original_tokens: int = 0
        self._inflight_reserved_tokens: int = 0
        self.session_cache_hits: int = 0
        self.session_api_calls: int = 0
        self._last_call_ts: float = 0.0
        self._lock = threading.Lock()
        self._load_cache()

    def clear_memory_cache(self) -> None:
        with self._lock:
            self._cache.clear()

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
        """Classify non-empty text via Zhuque API (thread-safe, cached locally, conservative token budget)."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Zhuque classify requires non-empty text")

        key = _cache_key(cleaned, is_merge, endpoint=self.endpoint)
        legacy_key = _legacy_cache_key(cleaned, is_merge) if self.endpoint == ZHUQUE_ENDPOINT else ""
        # Conservative safety margin (1.35x chars + 16 framing tokens) prevents real billing from overshooting budget
        est_tokens = max(1, int(len(cleaned) * 1.35) + 16)
        with self._lock:
            if key in self._cache:
                self.session_cache_hits += 1
                cached_resp = self._cache[key]
                self.session_cached_original_tokens += _safe_nonneg_int(
                    (cached_resp.get("makers_models_usage") or {}).get("total_tokens")
                )
                return cached_resp
            if legacy_key and legacy_key in self._cache:
                self.session_cache_hits += 1
                cached_resp = self._cache[legacy_key]
                self.session_cached_original_tokens += _safe_nonneg_int(
                    (cached_resp.get("makers_models_usage") or {}).get("total_tokens")
                )
                return cached_resp

            if self.cache_only:
                raise ZhuqueBudgetExceededError(
                    f"Zhuque cache_only mode: cache miss (est_tokens={est_tokens}, 0 API calls allowed)"
                )

            if not self._api_key:
                raise RuntimeError("Missing MAKERS_MODELS_KEY in environment or local .env")

            remaining = self.max_tokens_budget - (self.session_billed_tokens + self._inflight_reserved_tokens)
            if remaining < est_tokens:
                raise ZhuqueBudgetExceededError(
                    f"Zhuque token budget insufficient: remaining={remaining}, est_tokens={est_tokens} "
                    f"(billed={self.session_billed_tokens}, inflight={self._inflight_reserved_tokens}, cap={self.max_tokens_budget})"
                )
            self._inflight_reserved_tokens += est_tokens

        payload = json.dumps({"text": cleaned, "is_merge": bool(is_merge)}, ensure_ascii=False).encode("utf-8")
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
                    other_reserved = max(0, self._inflight_reserved_tokens - est_tokens)
                    if self.session_billed_tokens + other_reserved + est_tokens > self.max_tokens_budget:
                        raise ZhuqueBudgetExceededError(
                            f"Zhuque token budget reached: {self.session_billed_tokens} (+{other_reserved} inflight) >= {self.max_tokens_budget}"
                        )
                    elapsed = time.perf_counter() - self._last_call_ts
                    wait_s = max(0.0, self.min_interval_sec - elapsed)
                    self._last_call_ts = time.perf_counter() + wait_s
                if wait_s > 0:
                    time.sleep(wait_s)

                req = urllib.request.Request(self.endpoint, data=payload, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=self.timeout_sec, context=ssl_ctx) as resp:
                        raw = resp.read().decode("utf-8", errors="replace")
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError as je:
                        with self._lock:
                            self.session_billed_tokens += est_tokens
                            self.session_api_calls += 1
                        raise _NonRetriableZhuqueError(f"Zhuque returned malformed JSON: {raw[:200]}") from je

                    # Account HTTP 200 responses conservatively BEFORE schema validation so broken 200 payloads never bill 0!
                    usage_obj = (
                        data.get("makers_models_usage")
                        if isinstance(data, dict) and isinstance(data.get("makers_models_usage"), dict)
                        else {}
                    )
                    billed = _safe_nonneg_int(usage_obj.get("total_tokens"))
                    if billed <= 0:
                        billed = est_tokens
                    with self._lock:
                        self.session_billed_tokens += billed
                        self.session_api_calls += 1

                    _validate_zhuque_response(data)
                    self._save_cache_entry(key, data)
                    return data
                except _NonRetriableZhuqueError:
                    raise
                except urllib.error.HTTPError as e:
                    last_err = e
                    if (e.code == 429 or e.code >= 500) and attempt + 1 < max_retries:
                        time.sleep(min(1.5 * (2**attempt), 8.0))
                        continue
                    body = ""
                    try:
                        body = e.read().decode("utf-8", errors="replace")[:300]
                    except Exception:
                        pass
                    raise _NonRetriableZhuqueError(f"Zhuque HTTP {e.code}: {body}") from e
                except (TimeoutError, socket.timeout) as e:
                    with self._lock:
                        self.session_billed_tokens += est_tokens
                        self.session_api_calls += 1
                    raise RuntimeError(f"Zhuque request timed out (no duplicate retry): {e}") from e
                except urllib.error.URLError as e:
                    if isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout)):
                        with self._lock:
                            self.session_billed_tokens += est_tokens
                            self.session_api_calls += 1
                        raise RuntimeError(f"Zhuque request timed out (no duplicate retry): {e}") from e
                    last_err = e
                    if attempt + 1 < min(max_retries, 2):
                        time.sleep(1.0)
                        continue
                    raise RuntimeError(f"Zhuque connection failed: {e}") from e
                except Exception as e:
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
            h_r = float(labels_ratio.get("0", 0.0) or 0.0)
            a_r = float(labels_ratio.get("1", 0.0) or 0.0)
            s_r = float(labels_ratio.get("2", 0.0) or 0.0)
            ratios_missing = (h_r + a_r + s_r) == 0.0
            base_conf = float(resp.get("softmax_confidence", 0.0) or 0.0)

            if segs:
                top_seg = max(segs, key=lambda s: float(s.get("conf", 0.0) or 0.0))
                seg_conf = float(top_seg.get("conf", base_conf) if top_seg.get("conf") is not None else base_conf)
                raw_lbl = top_seg.get("label")
                seg_label = int(raw_lbl) if raw_lbl is not None else (1 if seg_conf >= 0.5 else 0)
            else:
                seg_conf = base_conf
                if a_r > 0.0 and a_r >= max(h_r, s_r):
                    seg_label = 1
                elif s_r > 0.0 and s_r >= h_r:
                    seg_label = 2
                elif h_r > 0.0:
                    seg_label = 0
                else:
                    seg_label = 1 if seg_conf >= 0.5 else 0

            ai_pct = round((a_r + s_r) * 100.0, 2) if not ratios_missing else round(max(0.0, min(1.0, seg_conf)) * 100.0, 2)
            results.append(
                {
                    "idx": idx,
                    "label": seg_label,  # 0=Human, 1=AI, 2=Suspected AI
                    "ai_pct": ai_pct,
                    "labels_ratio_missing": ratios_missing,
                    "softmax_confidence": round(float(resp.get("softmax_confidence", seg_conf)), 4),
                    "ratio_confidence": round(float(resp.get("ratio_confidence", 0.0) or 0.0), 4),
                    "human_ratio": round(h_r, 4),
                    "ai_ratio": round(a_r, 4),
                    "suspected_ratio": round(s_r, 4),
                    "billed_tokens": int((resp.get("makers_models_usage") or {}).get("total_tokens", 0) or 0),
                }
            )
        return results

    def usage_summary(self) -> dict[str, int]:
        with self._lock:
            return {
                "session_api_calls": self.session_api_calls,
                "session_cache_hits": self.session_cache_hits,
                "session_billed_tokens": self.session_billed_tokens,
                "session_cached_original_tokens": self.session_cached_original_tokens,
                "session_total_evaluated_tokens": self.session_billed_tokens + self.session_cached_original_tokens,
                "max_tokens_budget": self.max_tokens_budget,
            }
