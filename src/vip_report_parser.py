"""VIP (维普) detection report parser, severity soft-labeling, and sliding-window chunking.

Addresses review issue 1.4:
- Parses VIP plain-text / copied PDF-extracted / HTML-extracted annotations with severity levels
  (重度/高疑似, 中度, 轻度, 人工/未标红) into soft labels and sample weights.
- Aligns annotated segments back to candidate paragraphs by character containment / longest overlap.
- Splits >512-token paragraphs into overlapping sliding-window chunks so tails are never truncated away.
"""

from __future__ import annotations

import html as _html
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SEVERITY_TO_LABEL_WEIGHT: dict[str, tuple[float, float]] = {
    # severity_key: (soft_target, sample_weight)
    "high": (1.0, 1.0),
    "heavy": (1.0, 1.0),
    "重度": (1.0, 1.0),
    "高疑似": (1.0, 1.0),
    "medium": (0.75, 0.75),
    "中度": (0.75, 0.75),
    "light": (0.55, 0.50),
    "low": (0.55, 0.50),
    "轻度": (0.55, 0.50),
    "human": (0.0, 1.0),
    "normal": (0.0, 1.0),
    "未标红": (0.0, 1.0),
    "人工": (0.0, 1.0),
}

_TAG_LINE_RE = re.compile(
    r"^\s*[\[【(（]?(重度|高疑似|中度|轻度|疑似AI|未标红|人工)[\]】)）]?\s*[:：]?\s*(.+)$"
)


@dataclass
class VipSegmentAnnotation:
    text: str
    severity: str
    soft_label: float
    hard_label: int
    weight: float


def parse_vip_annotations(raw_report_text: str) -> list[VipSegmentAnnotation]:
    """Parse line/block VIP report annotations with optional severity tags."""
    annotations: list[VipSegmentAnnotation] = []
    for raw_line in raw_report_text.splitlines():
        line = raw_line.strip()
        if not line or len(line) < 15:
            continue
        m = _TAG_LINE_RE.match(line)
        if m:
            sev_raw, body = m.group(1), m.group(2).strip()
            sev = "重度" if sev_raw == "疑似AI" else sev_raw
        else:
            sev = "未标红"
            body = line
        soft, weight = SEVERITY_TO_LABEL_WEIGHT.get(sev, (0.0, 1.0))
        annotations.append(
            VipSegmentAnnotation(
                text=body,
                severity=sev,
                soft_label=soft,
                hard_label=1 if soft >= 0.5 else 0,
                weight=weight,
            )
        )
    return annotations


def _char_ngrams(text: str, n: int = 8) -> set[str]:
    clean = re.sub(r"\s+", "", text)
    if len(clean) < n:
        return {clean} if clean else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def align_paragraphs_with_vip_annotations(
    paragraphs: list[str],
    annotations: list[VipSegmentAnnotation],
    min_overlap_ratio: float = 0.25,
) -> list[dict[str, Any]]:
    """Map span-level VIP annotations back onto source paragraphs with soft labels & weights."""
    ann_grams = [(ann, _char_ngrams(ann.text, n=8)) for ann in annotations]
    aligned: list[dict[str, Any]] = []

    for idx, para in enumerate(paragraphs):
        p_clean = re.sub(r"\s+", "", para)
        p_grams = _char_ngrams(p_clean, n=8)
        best_ann: VipSegmentAnnotation | None = None
        best_ratio = 0.0

        for ann, a_grams in ann_grams:
            a_clean = re.sub(r"\s+", "", ann.text)
            if a_clean and a_clean in p_clean:
                ratio = len(a_clean) / max(len(p_clean), 1)
                ratio = max(ratio, 0.8)
            elif p_clean and p_clean in a_clean:
                ratio = 1.0
            elif p_grams and a_grams:
                inter = len(p_grams & a_grams)
                ratio = inter / max(min(len(p_grams), len(a_grams)), 1)
            else:
                ratio = 0.0

            if ratio > best_ratio:
                best_ratio = ratio
                best_ann = ann

        if best_ann is not None and best_ratio >= min_overlap_ratio:
            aligned.append(
                {
                    "para_id": idx,
                    "text": para,
                    "label": best_ann.hard_label,
                    "soft_label": best_ann.soft_label,
                    "weight": best_ann.weight,
                    "severity": best_ann.severity,
                    "match_ratio": round(best_ratio, 3),
                }
            )
        else:
            aligned.append(
                {
                    "para_id": idx,
                    "text": para,
                    "label": 0,
                    "soft_label": 0.0,
                    "weight": 1.0,
                    "severity": "未标红",
                    "match_ratio": 0.0,
                }
            )
    return aligned


def sliding_window_chunks(
    text: str,
    tokenizer: Any,
    max_length: int = 512,
    stride: int = 256,
) -> list[dict[str, Any]]:
    """Split long paragraphs into overlapping token windows (max_length <= 512 for RoBERTa)."""
    content_limit = max_length - 2  # reserve [CLS] and [SEP]
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) <= content_limit:
        encoded = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return [encoded]

    windows: list[dict[str, Any]] = []
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    prefix = [cls_id] if cls_id is not None else []
    suffix = [sep_id] if sep_id is not None else []
    eff_limit = max_length - len(prefix) - len(suffix)

    import torch

    start = 0
    while start < len(ids):
        chunk = ids[start : start + eff_limit]
        seq = prefix + chunk + suffix
        attn = [1] * len(seq)
        pad_n = max_length - len(seq)
        if pad_n > 0:
            seq.extend([pad_id] * pad_n)
            attn.extend([0] * pad_n)
        windows.append(
            {
                "input_ids": torch.tensor([seq], dtype=torch.long),
                "attention_mask": torch.tensor([attn], dtype=torch.long),
            }
        )
        if start + eff_limit >= len(ids):
            break
        start += stride
    return windows


def parse_vip_html_r729_report(html_path: str | Path) -> dict[str, Any]:
    """Natively parse official VIP (维普) 2026 HTML AIGC report (`R729_SPANS` + DOM span text).

    Returns:
      {
        "overall_risk_pct": float | None,
        "spans": [
          {
            "span_id": str,
            "text": str,
            "fragments": list[str],
            "ai_prob": float,
            "calibrated_ai_prob": float,
            "final_risk": float,
            "category": "ai" | "mixed" | "human",
            "rhetorical_role": str,
            "ai_intervention_label": str,
            "section_title": str,
            "reason_items": list[str],
            "label": int,
            "soft_label": float,
          },
          ...
        ]
      }
    """
    raw = Path(html_path).read_text(encoding="utf-8", errors="replace")

    def _strip_tags(s: str) -> str:
        s = re.sub(r"<[^>]+>", "", s)
        return re.sub(r"\s+", " ", _html.unescape(s)).strip()

    # Extract overall risk percentage from summary patch script or DOM
    overall_pct: float | None = None
    m_pct = re.search(r'"html"\s*:\s*"(\d+(?:\.\d+)?)%"', raw)
    if not m_pct:
        m_pct = re.search(r'student-analysis-risk[^>]*>(\d+(?:\.\d+)?)%', raw)
    if m_pct:
        overall_pct = float(m_pct.group(1))

    # Extract embedded R729_SPANS JSON
    m_spans = re.search(r"var\s+R729_SPANS\s*=\s*(\{.*?\});", raw, flags=re.S)
    if not m_spans:
        raise ValueError(f"Could not locate `var R729_SPANS` in VIP HTML report: {html_path}")
    span_meta: dict[str, dict[str, Any]] = json.loads(m_spans.group(1))

    # Extract exact rendered text per data-span-id from DOM
    span_texts: dict[str, list[str]] = {}
    for sid, inner in re.findall(r'data-span-id="([^"]+)"[^>]*>(.*?)</span>', raw, flags=re.S):
        txt = _strip_tags(inner)
        if txt:
            span_texts.setdefault(sid, []).append(txt)

    spans_out: list[dict[str, Any]] = []
    for sid, info in span_meta.items():
        frags = span_texts.get(sid, [])
        full_text = "\n".join(frags).strip()
        if not full_text:
            continue
        ai_prob = float(info.get("ai_prob", 0.0))
        cat = str(info.get("category", "human"))
        spans_out.append(
            {
                "span_id": sid,
                "text": full_text,
                "fragments": frags,
                "ai_prob": round(ai_prob, 4),
                "calibrated_ai_prob": round(float(info.get("calibrated_ai_prob", ai_prob)), 4),
                "final_risk": round(float(info.get("final_risk", ai_prob)), 4),
                "category": cat,
                "rhetorical_role": str(info.get("rhetorical_role_label", "")),
                "ai_intervention_label": str(info.get("ai_intervention_label", "")),
                "section_title": str(info.get("section_title", "")),
                "reason_items": list(info.get("reason_items") or []),
                "label": 0 if (cat == "human" and ai_prob < 0.5) else 1,
                "soft_label": round(ai_prob, 4),
            }
        )
    return {"overall_risk_pct": overall_pct, "spans": spans_out}

