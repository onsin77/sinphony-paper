"""Sinphony Paper — Official Tencent Zhuque Before/After Evaluation & Local `.env` Key Manager.

Supports:
- Whole-document merged evaluation (`mode="merge"`, `is_merge=True`, 2 API calls per paper — fast & low-cost).
- Full whole-document + per-paragraph evaluation (`mode="full"`, adds `is_merge=False` per paragraph).
- Graceful degradation on missing API key, quota exhaustion (HTTP 402), or transient network failure so
  the rewritten `.docx` deliverable is NEVER lost.
- Secure `.env` API-key management (stores DeepSeek & Zhuque keys locally in gitignored `.env`, never
  returns plaintext secrets to the Web UI).
"""

from __future__ import annotations

import os
import statistics
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

from .deepseek_client import _load_dotenv_key as _load_ds_key
from .zhuque_client import (
    PROJECT_ROOT,
    ZhuqueBudgetExceededError,
    ZhuqueClient,
    _load_dotenv_key as _load_zq_key,
)

_ENV_WRITE_LOCK = threading.Lock()


def _mask_key(raw: str | None) -> str:
    if not raw or not raw.strip():
        return ""
    s = raw.strip()
    if len(s) <= 8:
        return "•" * len(s)
    return f"{s[:4]}••••••{s[-4:]}"


def get_api_key_status(env_path: Path = PROJECT_ROOT / ".env") -> dict[str, Any]:
    """Return masked configuration status for DeepSeek and Tencent Zhuque API keys."""
    ds_key = _load_ds_key(env_path=env_path, key_name="DEEPSEEK_API_KEY")
    zq_key = _load_zq_key(env_path=env_path, key_name="MAKERS_MODELS_KEY")
    return {
        "deepseek_configured": bool(ds_key),
        "deepseek_masked": _mask_key(ds_key),
        "zhuque_configured": bool(zq_key),
        "zhuque_masked": _mask_key(zq_key),
        "env_exists": env_path.exists(),
    }


def save_api_keys_to_env(
    deepseek_key: str | None = None,
    zhuque_key: str | None = None,
    env_path: Path = PROJECT_ROOT / ".env",
) -> dict[str, Any]:
    """Safely update DEEPSEEK_API_KEY and/or MAKERS_MODELS_KEY in local gitignored `.env` + current process env.

    Passing `None` leaves a key untouched; passing `""` (empty string) clears that key.
    """
    updates: dict[str, str | None] = {}
    if deepseek_key is not None:
        updates["DEEPSEEK_API_KEY"] = deepseek_key.strip()
    if zhuque_key is not None:
        updates["MAKERS_MODELS_KEY"] = zhuque_key.strip()

    with _ENV_WRITE_LOCK:
        existing_lines: list[str] = []
        if env_path.exists():
            existing_lines = env_path.read_text(encoding="utf-8").splitlines()

        seen: set[str] = set()
        new_lines: list[str] = []
        for raw_line in existing_lines:
            stripped = raw_line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                new_lines.append(raw_line)
                continue
            k, _ = stripped.split("=", 1)
            k_clean = k.strip()
            if k_clean in updates:
                seen.add(k_clean)
                val = updates[k_clean]
                if val:
                    new_lines.append(f"{k_clean}={val}")
                # If empty string -> omit line (clears key)
            else:
                new_lines.append(raw_line)

        for k_clean, val in updates.items():
            if k_clean not in seen and val:
                new_lines.append(f"{k_clean}={val}")

        env_path.parent.mkdir(parents=True, exist_ok=True)
        content = "\n".join(new_lines).rstrip() + ("\n" if new_lines else "")
        tmp_path = env_path.with_name(f"{env_path.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp_path.write_text(content, encoding="utf-8")
        try:
            if os.name != "nt":
                os.chmod(tmp_path, 0o600)
        except OSError:
            pass
        tmp_path.replace(env_path)
        try:
            if os.name != "nt":
                os.chmod(env_path, 0o600)
            else:
                # Best-effort Windows ACL tightening: restrict .env to current user only
                user = (os.environ.get("USERNAME") or "").strip()
                domain = (os.environ.get("USERDOMAIN") or "").strip()
                principal = f"{domain}\\{user}" if (domain and user) else user
                if principal:
                    subprocess.run(
                        ["icacls", str(env_path), "/inheritance:r", "/grant:r", f"{principal}:F"],
                        capture_output=True,
                        timeout=5,
                        check=False,
                    )
        except Exception:
            pass

        # Sync current process environment so child subprocesses & in-process checks see the latest keys immediately
        for k_clean, val in updates.items():
            if val:
                os.environ[k_clean] = val
            elif k_clean in os.environ:
                del os.environ[k_clean]

    return get_api_key_status(env_path=env_path)


def _extract_whole_metrics(resp: dict[str, Any]) -> dict[str, Any]:
    ratios = resp.get("labels_ratio") or {}
    human_r = float(ratios.get("0", 0.0) or 0.0)
    def_ai_r = float(ratios.get("1", 0.0) or 0.0)
    sus_ai_r = float(ratios.get("2", 0.0) or 0.0)
    ai_total_r = def_ai_r + sus_ai_r
    if ai_total_r == 0.0 and human_r == 0.0:
        # Fallback if gateway omitted labels_ratio: never fabricate definite_ai_pct from softmax_confidence
        conf = max(0.0, min(1.0, float(resp.get("softmax_confidence", 0.0) or 0.0)))
        return {
            "ai_pct": round(conf * 100.0, 2),
            "definite_ai_pct": 0.0,
            "suspected_ai_pct": round(conf * 100.0, 2),
            "human_pct": round((1.0 - conf) * 100.0, 2),
            "confidence": round(conf, 4),
            "labels_ratio_missing": True,
        }
    return {
        "ai_pct": round(ai_total_r * 100.0, 2),
        "definite_ai_pct": round(def_ai_r * 100.0, 2),
        "suspected_ai_pct": round(sus_ai_r * 100.0, 2),
        "human_pct": round(human_r * 100.0, 2),
        "confidence": round(float(resp.get("softmax_confidence", 0.0) or 0.0), 4),
    }


def is_zhuque_monotone_improvement(prev_metrics: dict[str, float], new_metrics: dict[str, float]) -> bool:
    """Return True strictly when whole-doc Zhuque AI% drops (or ties AI% while confidence drops)."""
    prev_ai = float(prev_metrics.get("ai_pct", 100.0))
    new_ai = float(new_metrics.get("ai_pct", 100.0))
    prev_conf = float(prev_metrics.get("confidence", 1.0))
    new_conf = float(new_metrics.get("confidence", 1.0))
    if new_ai < prev_ai - 0.05:
        return True
    if abs(new_ai - prev_ai) <= 0.05 and new_conf < prev_conf - 0.01:
        return True
    return False


def extract_flagged_windows_and_paragraphs(
    paragraphs: list[str],
    whole_resp: dict[str, Any],
    conf_threshold: float = 0.50,
) -> dict[str, Any]:
    """Map Tencent Zhuque `is_merge=True` `segment_labels` windows back to exact body paragraph indices.

    Zhuque returns `segment_labels` entries shaped as:
      `{"text": "...", "label": 0|1|2, "conf": 0.88, "order": 1, "position": [start_char, length]}`
    where `position` is `[start_offset, char_length]` inside `"\\n".join(non_empty_paras)`.
    """
    spans: list[tuple[int, int, int, str]] = []  # (body_idx, start, end, cleaned_text)
    cursor = 0
    for idx, raw in enumerate(paragraphs):
        cleaned = (raw or "").strip()
        if not cleaned:
            continue
        if spans:
            cursor += 1  # account for "\n" separator
        start = cursor
        end = start + len(cleaned)
        spans.append((idx, start, end, cleaned))
        cursor = end

    segs = whole_resp.get("segment_labels") or []
    flagged_windows: list[dict[str, Any]] = []
    para_window_conf: dict[int, float] = {}

    for seg_i, seg in enumerate(segs):
        raw_label = seg.get("label")
        label = int(raw_label) if raw_label is not None else -1
        conf = round(float(seg.get("conf", 0.0) or 0.0), 4)
        # Explicit label=0 is Human; NEVER flag high-confidence human windows!
        if label == 0:
            continue
        if label not in (1, 2) and conf < conf_threshold:
            continue

        matched_paras: list[int] = []
        pos = seg.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) == 2:
            try:
                seg_start = int(pos[0])
                seg_len = int(pos[1])
                seg_end = seg_start + max(seg_len, 0)
                if seg_end > seg_start:
                    for body_idx, p_start, p_end, p_txt in spans:
                        overlap = min(seg_end, p_end) - max(seg_start, p_start)
                        min_req = min(15, max(1, len(p_txt) // 3))
                        if overlap >= min_req:
                            matched_paras.append(body_idx)
            except (TypeError, ValueError):
                matched_paras = []

        # Fallback: text overlap if gateway omitted/altered `position`
        # Require full short para OR two distinct anchors (prefix + middle/tail) to prevent boilerplate prefix collisions (R-20)
        if not matched_paras:
            seg_txt = (seg.get("text") or "").strip()
            if seg_txt:
                for body_idx, _, _, p_txt in spans:
                    if len(p_txt) <= 48:
                        if len(p_txt) >= 12 and p_txt in seg_txt:
                            matched_paras.append(body_idx)
                    else:
                        head = p_txt[:32]
                        mid_i = len(p_txt) // 2
                        mid = p_txt[mid_i : mid_i + 24]
                        tail = p_txt[-32:]
                        if head in seg_txt and ((len(mid) >= 16 and mid in seg_txt) or tail in seg_txt):
                            matched_paras.append(body_idx)
                        elif len(seg_txt) >= 32 and seg_txt in p_txt:
                            matched_paras.append(body_idx)

        matched_paras = sorted(set(matched_paras))
        for b_idx in matched_paras:
            para_window_conf[b_idx] = max(para_window_conf.get(b_idx, 0.0), conf)

        flagged_windows.append(
            {
                "order": int(seg.get("order", seg_i + 1) or (seg_i + 1)),
                "label": label,
                "conf": conf,
                "para_indices": matched_paras,
                "char_len": len((seg.get("text") or "").strip()),
            }
        )

    flagged_para_indices = sorted(para_window_conf.keys())
    return {
        "flagged_windows": flagged_windows,
        "flagged_para_indices": flagged_para_indices,
        "para_window_conf": para_window_conf,
        "total_windows": len(segs),
    }


def _classify_zhuque_error(exc: Exception) -> tuple[str, str]:
    err_msg = str(exc)
    if "402" in err_msg or "insufficient_remaining_quota" in err_msg:
        return "quota_exceeded", "腾讯朱雀 API 额度已耗尽（HTTP 402），请更换或充值 MAKERS_MODELS_KEY。"
    if "401" in err_msg or "403" in err_msg:
        return "invalid_key", "腾讯朱雀 API Key 无效或无权限（HTTP 401/403），请检查 MAKERS_MODELS_KEY。"
    return "api_error", err_msg[:260]


def score_whole_doc_with_zhuque(
    paragraphs: list[str],
    zq_client: ZhuqueClient | None = None,
    api_key: str | None = None,
    max_tokens_budget: int = 60_000,
    env_path: Path = PROJECT_ROOT / ".env",
    conf_threshold: float = 0.50,
) -> dict[str, Any]:
    """Run a single `is_merge=True` Zhuque whole-doc check and map flagged windows to body paragraphs."""
    clean = [p.strip() for p in paragraphs if p and p.strip()]
    if not clean:
        return {"ok": False, "status": "empty_text", "error": "正文为空，未执行朱雀检测。"}

    zq = zq_client
    if zq is None:
        resolved_key = _load_zq_key(env_path=env_path) if api_key is None else api_key.strip()
        if not resolved_key:
            return {"ok": False, "status": "missing_key", "error": "未配置腾讯朱雀 API Key（MAKERS_MODELS_KEY）。"}
        zq = ZhuqueClient(api_key=resolved_key, max_tokens_budget=max_tokens_budget, min_interval_sec=0.1)

    try:
        resp = zq.classify("\n".join(clean), is_merge=True)
        metrics = _extract_whole_metrics(resp)
        flagged = extract_flagged_windows_and_paragraphs(paragraphs, resp, conf_threshold=conf_threshold)
        return {
            "ok": True,
            "status": "ok",
            "metrics": metrics,
            "flagged": flagged,
            "raw_resp": resp,
            "error": "",
            "usage": zq.usage_summary(),
        }
    except ZhuqueBudgetExceededError as exc:
        return {"ok": False, "status": "local_budget_exceeded", "error": str(exc), "usage": zq.usage_summary()}
    except Exception as exc:
        st, msg = _classify_zhuque_error(exc)
        return {"ok": False, "status": st, "error": msg, "usage": zq.usage_summary()}


def evaluate_paper_with_zhuque(
    source_paras: list[str],
    rewritten_paras: list[str],
    api_key: str | None = None,
    mode: str = "merge",
    max_tokens_budget: int = 60_000,
    env_path: Path = PROJECT_ROOT / ".env",
    zq_client: ZhuqueClient | None = None,
) -> dict[str, Any]:
    """Run official Tencent Zhuque before/after detection on paper body paragraphs.

    Args:
        source_paras: Original body paragraphs.
        rewritten_paras: Rewritten body paragraphs (same length as `source_paras`).
        api_key: Optional explicit `MAKERS_MODELS_KEY`. Pass `None` to fall back to env / `env_path`;
            pass `""` to treat the key as explicitly missing.
        mode: `"merge"` (whole-doc before/after only, 2 calls) or `"full"` (whole-doc + per-paragraph).
        max_tokens_budget: Hard token cap for this evaluation run.
        env_path: `.env` file path used when `api_key is None`.
        zq_client: Optional shared `ZhuqueClient` instance (for multi-round budget tracking).
    """
    if mode not in ("merge", "full"):
        return {"enabled": False, "status": "disabled", "mode": mode}

    # R-20: Validate full-mode length alignment BEFORE any paid API call!
    if mode == "full" and len(source_paras) != len(rewritten_paras):
        return {
            "enabled": False,
            "status": "invalid_input",
            "mode": mode,
            "whole_doc": None,
            "per_paragraph": [],
            "per_paragraph_summary": None,
            "error": (
                f"full 模式要求原稿与改写段数一致（{len(source_paras)} vs {len(rewritten_paras)}），已前置拦截（0 Token 消耗）。"
            ),
        }

    zq = zq_client
    if zq is None:
        if api_key is None:
            resolved_key = _load_zq_key(env_path=env_path)
        else:
            resolved_key = api_key.strip()
        if not resolved_key:
            return {
                "enabled": False,
                "status": "missing_key",
                "mode": mode,
                "message": "未配置腾讯朱雀 API Key（MAKERS_MODELS_KEY），已跳过朱雀检测；配置后可自动返回官方 AIGC 率对比。",
            }
        zq = ZhuqueClient(api_key=resolved_key, max_tokens_budget=max_tokens_budget, min_interval_sec=0.1)

    src_clean = [p.strip() for p in source_paras if p and p.strip()]
    rew_clean = [p.strip() for p in rewritten_paras if p and p.strip()]
    if not src_clean or not rew_clean:
        return {"enabled": False, "status": "empty_text", "mode": mode, "message": "正文为空，未执行朱雀检测。"}

    result: dict[str, Any] = {
        "enabled": True,
        "status": "ok",
        "mode": mode,
        "whole_doc": None,
        "per_paragraph": [],
        "per_paragraph_summary": None,
        "error": "",
    }

    try:
        orig_whole_resp = zq.classify("\n".join(src_clean), is_merge=True)
        orig_m = _extract_whole_metrics(orig_whole_resp)
        result["partial_orig_whole"] = orig_m
        final_whole_resp = zq.classify("\n".join(rew_clean), is_merge=True)
        final_m = _extract_whole_metrics(final_whole_resp)
        final_flagged = extract_flagged_windows_and_paragraphs(rewritten_paras, final_whole_resp)
        result["whole_doc"] = {
            "orig": orig_m,
            "final": final_m,
            "delta_ai_pct": round(final_m["ai_pct"] - orig_m["ai_pct"], 2),
            "delta_confidence": round(final_m["confidence"] - orig_m["confidence"], 4),
            "flagged_windows": final_flagged["flagged_windows"],
            "flagged_para_indices": final_flagged["flagged_para_indices"],
            "total_windows": final_flagged["total_windows"],
        }
        result.pop("partial_orig_whole", None)

        if mode == "full":
            if len(source_paras) != len(rewritten_paras):
                raise ValueError(
                    f"source_paras ({len(source_paras)}) and rewritten_paras ({len(rewritten_paras)}) length mismatch in full mode"
                )
            per_rows: list[dict[str, Any]] = []
            for idx, (sp, rp) in enumerate(zip(source_paras, rewritten_paras)):
                if not sp.strip() or not rp.strip():
                    continue
                r_o = zq.classify(sp, is_merge=False)
                r_f = zq.classify(rp, is_merge=False)
                c_o = round(float(r_o.get("softmax_confidence", 0.0) or 0.0), 4)
                c_f = round(float(r_f.get("softmax_confidence", 0.0) or 0.0), 4)
                per_rows.append(
                    {
                        "body_idx": idx,
                        "orig_conf": c_o,
                        "final_conf": c_f,
                        "delta": round(c_f - c_o, 4),
                    }
                )
            result["per_paragraph"] = per_rows
            if per_rows:
                n = len(per_rows)
                result["per_paragraph_summary"] = {
                    "evaluated_paras": n,
                    "orig_mean_conf": round(statistics.mean(r["orig_conf"] for r in per_rows), 4),
                    "final_mean_conf": round(statistics.mean(r["final_conf"] for r in per_rows), 4),
                    "orig_pass_rate": round(sum(r["orig_conf"] < 0.5 for r in per_rows) / n, 4),
                    "final_pass_rate": round(sum(r["final_conf"] < 0.5 for r in per_rows) / n, 4),
                }
    except ZhuqueBudgetExceededError as exc:
        result["status"] = "budget_capped" if result["whole_doc"] is not None else "local_budget_exceeded"
        result["error"] = str(exc)
    except Exception as exc:
        st, msg = _classify_zhuque_error(exc)
        result["status"] = st
        result["error"] = msg

    result["usage"] = zq.usage_summary()
    return result
