"""Release v1.1 Non-Rebound Factual, Polarity, Acronym & Academic-Tone Guard.

Design Principle (Zero De-AIGC Rebound):
1. NEVER rewrite final Local-V5 / Cascade prose with an external API model (which would re-inject API fingerprints).
2. Layer 1 (Deterministic, 0 ms, 0 API cost):
   - Polarity / partial-negation flip guard (e.g., "并不完全依赖" -> "不依赖").
   - Acronym typo guard (e.g., hallucinated 1-edit typo "BISI" alongside "BSI").
   - Soft colloquialism tie-breaking penalty (prefers formal academic V5 candidates without forcing fallback to high-AI originals).
3. Layer 2 (Read-Only DeepSeek Fact Critic, ~¥0.0005/para, JSON, temperature=0.0):
   - Audits ONLY selected rewritten candidates for number-entity binding, polarity/logic, term accuracy, and severe colloquial/broken grammar.
   - Acts strictly as a selector across existing V5-washed candidates (or triggers surgical Local-V5 repair), NEVER as a final rewriter!
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .deepseek_client import DeepSeekClient

_PARTIAL_NEG_CUES = ("并不完全", "并非完全", "不完全", "并非仅", "并非只", "并不是唯一", "并非绝对")
_PARTIAL_SCOPE_MARKERS = (
    "完全",
    "全部",
    "仅仅",
    "仅",
    "只",
    "单一",
    "唯一",
    "绝对",
    "并非全",
    "并不全",
    "不仅",
    "不止",
    "不只是",
    "并非只是",
)
_ABS_NEG_FLIPS = ("不依赖", "并不依赖", "无需依赖", "毫不依赖", "完全不", "彻底不", "绝不", "绝非")

_STAT_NEG_CUES = ("没有显著差异", "无显著差异", "不显著", "不再具有统计意义", "尚不足以", "不能直接外推", "尚不清楚")
_NEG_TOKENS = ("不", "无", "没", "非", "未", "尚", "难", "不足", "有限", "欠缺", "缺乏")

_ACRO_RE = re.compile(r"(?<![A-Za-z])[A-Z][A-Z0-9]{2,9}(?![A-Za-z])")
_DECLARED_ACRO_RE = re.compile(r"[\(（][^()（）]{3,60}[,，\s]([A-Z][A-Z0-9]{1,9})[\)）]")

_HEAVY_COLLOQ_PHRASES = (
    "重新看了一下",
    "我的论断是",
    "说白了",
    "老实说",
    "其实呢",
    "大家觉得",
    "换句话讲呢",
    "咱们",
    "搞清楚",
    "挺好的",
    "我看了一下",
    "说实话",
    "我个人认为",
    "在我看来呢",
    "挺不错",
    "大白话",
)
_MODAL_PARTICLE_RE = re.compile(r"(?:呢|啦|嘛|哇|呀)[，。！？]")


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if abs(len(a) - len(b)) > 2:
        return 3
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def check_polarity_preservation(source: str, candidate: str) -> tuple[bool, list[str]]:
    """Detect critical scientific negation/scope reversals without false positives on valid paraphrases."""
    reasons: list[str] = []
    # 1. Partial-negation flip: e.g. "并不完全依赖" -> "不依赖于"
    if any(cue in source for cue in _PARTIAL_NEG_CUES):
        has_scope_marker = any(m in candidate for m in _PARTIAL_SCOPE_MARKERS)
        introduced_abs_flip = any(fl in candidate and fl not in source for fl in _ABS_NEG_FLIPS)
        if not has_scope_marker and introduced_abs_flip:
            reasons.append("polarity_partial_neg_flip")

    # 2. Statistical non-significance / limitation cue completely stripped of negation
    for cue in _STAT_NEG_CUES:
        if cue in source and not any(nt in candidate for nt in _NEG_TOKENS):
            reasons.append(f"polarity_stat_neg_dropped:{cue}")
            break

    return len(reasons) == 0, reasons


def check_acronym_integrity(source: str, candidate: str) -> tuple[bool, list[str]]:
    """Detect hallucinated 1-edit-distance acronym typos (e.g., BISI next to BSI) while allowing clean glosses."""
    reasons: list[str] = []
    src_acros = set(_ACRO_RE.findall(source or ""))
    cand_acros = set(_ACRO_RE.findall(candidate or ""))
    declared_in_cand = set(_DECLARED_ACRO_RE.findall(candidate or ""))
    reference_pool = src_acros | declared_in_cand

    for tok in sorted(cand_acros - src_acros - declared_in_cand):
        for ref in sorted(reference_pool):
            if tok != ref and _levenshtein(tok, ref) == 1:
                reasons.append(f"acronym_typo:{tok}~{ref}")
                break

    return len(reasons) == 0, reasons


def compute_colloquial_penalty(source: str, candidate: str) -> tuple[float, list[str]]:
    """Soft academic-tone tie-breaker penalty in [0.0, 0.15]. Never hard-rejects low-AI candidates."""
    hits: list[str] = []
    pen = 0.0
    for ph in _HEAVY_COLLOQ_PHRASES:
        if ph in candidate and ph not in source:
            hits.append(ph)
            pen += 0.06
    pen = min(pen, 0.12)

    src_modals = len(_MODAL_PARTICLE_RE.findall(source or ""))
    cand_modals = _MODAL_PARTICLE_RE.findall(candidate or "")
    extra_modals = max(0, len(cand_modals) - src_modals)
    if extra_modals > 0:
        hits.extend(cand_modals[:extra_modals])
        pen += min(0.08, 0.035 * extra_modals)

    return round(min(pen, 0.15), 4), hits


def run_deterministic_fact_guards(source: str, candidate: str) -> tuple[bool, list[str], float, list[str]]:
    """Combine all zero-cost deterministic checks -> (det_fact_ok, fact_reasons, tone_penalty, tone_hits)."""
    pol_ok, pol_reasons = check_polarity_preservation(source, candidate)
    acro_ok, acro_reasons = check_acronym_integrity(source, candidate)
    tone_pen, tone_hits = compute_colloquial_penalty(source, candidate)
    reasons = pol_reasons + acro_reasons
    return (pol_ok and acro_ok), reasons, tone_pen, tone_hits


@dataclass
class FactAuditResult:
    number_binding_ok: bool = True
    polarity_logic_ok: bool = True
    term_accuracy_ok: bool = True
    severe_colloquial_or_broken: bool = False
    distortion_detected: bool = False
    issue: str = "OK"
    audited: bool = False
    strict_mode: bool = False
    det_reasons: list[str] = field(default_factory=list)

    @property
    def factual_ok(self) -> bool:
        return bool(
            self.number_binding_ok
            and self.polarity_logic_ok
            and self.term_accuracy_ok
            and not self.distortion_detected
            and not self.det_reasons
        )

    @property
    def fully_clean(self) -> bool:
        return self.factual_ok and not self.severe_colloquial_or_broken


FACT_CRITIC_SYSTEM_PROMPT = (
    "你是一名严格的中文学术论文事实核查员。请对比【原文】与【改写候选】，只做只读核验，绝不改写文本。\n"
    "请严格按以下 4 项输出纯 JSON（不要输出任何 Markdown 或多余文字）：\n"
    "1. number_binding_ok (bool)：所有数字、百分比、统计值(F/p值)、年份、样本量是否仍然绑定到与原文完全一致的实验组/条件/对象？"
    "仅在出现真实配对错位、数值篡改或对象张冠李戴时判 false；正常的语序调整或同义改写判 true。\n"
    "2. polarity_logic_ok (bool)：否定词、限定范围（如“并不完全”“不显著”“尚不足以”“有限”）、因果与对比方向是否保持原意？"
    "仅在意思反转、把部分否定改成绝对否定、或删掉核心研究结论/限定条件时判 false。\n"
    "3. term_accuracy_ok (bool)：专业术语、人名、英文缩写、公式符号是否准确无拼写错误（如把 BSI 写成 BISI、残留乱码/错括号）？"
    "正常把英文术语补写常见中文译名或保留标准缩写判 true。\n"
    "4. severe_colloquial_or_broken (bool)：是否出现明显破坏学术严谨度的口语化/聊天体（如“重新看了一下”“我的论断是”“咱们”“说白了”）"
    "或严重语病/缺主语残句？轻微平实直白的学者表达判 false。\n"
    "5. issue (string)：若前 3 项全 true 且第 4 项为 false，写 \"OK\"；否则用不超过 30 字精准指出具体错误点。\n"
    '输出格式：{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"issue":"OK"}'
)

STRICT_HIGH_RISK_FACT_PROMPT = (
    "你是一名极其严谨的中文学术论文高风险段落事实与数据核查员。下面给出【原文】与【改写候选】。\n"
    "该段落属于高风险或大幅重构段，请你逐项对照核验，只做只读裁判，绝不改写文本，严格输出纯 JSON（不要输出任何 Markdown 或多余文字）：\n"
    "1. number_binding_ok (bool)：逐一核对原文每一个数字、年份、月份、百分比、金额/量级单位（万/亿/元/亩等）、样本量、模型版本号（如 GPT-3/o1/R1）、"
    "统计值（F/p/r/t）与参考文献编号（如 [1][8]），确认其数值与绑定的主体/指标/实验组在改写稿中完全对得上、无增删篡改、无张冠李戴；"
    "正常的语序调整或同义替换判 true，仅在出现真实数据错位、量级错误、遗漏或臆造数据时判 false。\n"
    "2. polarity_logic_ok (bool)：核对核心论断、因果方向、对比关系、否定与限定范围（如“并不完全”“并非”“不显著”“仅”“至少”“反例条件”“未用”）是否与原文一致，"
    "确认未发生意思反转、偷换概念或删去核心前提。\n"
    "3. term_accuracy_ok (bool)：核对专业术语、人名、地名、机构名、英文缩写、公式符号是否准确无拼写错误或乱码。\n"
    "4. severe_colloquial_or_broken (bool)：是否出现明显破坏学术严谨度的口语化/聊天体、缺主语残句或严重语病？轻微平实学者表达判 false。\n"
    "5. distortion_detected (bool)：综合以上各项，只要存在任何数据与原稿对不上、事实失真或核心论点跑偏即判 true；数据全部对得上且忠实原意判 false。\n"
    "6. issue (string)：若前 3 项全 true 且第 4、5 项均为 false，写 \"OK\"；否则用不超过 35 字精准指出具体哪个数、哪个主体或哪个逻辑对不上。\n"
    '输出格式：{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
)


def _parse_fact_json(raw: str) -> dict[str, Any] | None:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def audit_candidate_fidelity(
    source: str,
    candidate: str,
    ds_client: DeepSeekClient | None = None,
    strict_high_risk: bool = False,
) -> FactAuditResult:
    """Run deterministic guards + optional Read-Only DeepSeek Fact Critic (temperature=0.0, disk-cached).

    When `strict_high_risk=True`, runs an enhanced item-by-item data-alignment & anti-distortion check
    for high-risk (`orig_v5 >= 0.45`), short-relaxed (`<115c`), or Phase-4b rescued/washed paragraphs.
    """
    det_ok, det_reasons, _, _ = run_deterministic_fact_guards(source, candidate)
    if not det_ok:
        return FactAuditResult(
            number_binding_ok=True,
            polarity_logic_ok=not any(r.startswith("polarity_") for r in det_reasons),
            term_accuracy_ok=not any(r.startswith("acronym_") for r in det_reasons),
            severe_colloquial_or_broken=False,
            distortion_detected=True,
            issue="; ".join(det_reasons)[:60],
            audited=True,
            strict_mode=strict_high_risk,
            det_reasons=det_reasons,
        )

    if ds_client is None or source.strip() == candidate.strip():
        return FactAuditResult(audited=(ds_client is not None), strict_mode=strict_high_risk, det_reasons=[])

    sys_prompt = STRICT_HIGH_RISK_FACT_PROMPT if strict_high_risk else FACT_CRITIC_SYSTEM_PROMPT
    user_msg = f"【原文】\n{source}\n\n【改写候选】\n{candidate}"
    try:
        raw = ds_client.chat(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=260 if strict_high_risk else 180,
        )
        parsed = _parse_fact_json(raw)
        if not parsed and strict_high_risk:
            # Retry once with explicit JSON-only reminder before failing closed on high-risk paragraphs
            raw_retry = ds_client.chat(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg + "\n\n注意：只输出合法单行JSON对象，不要输出其他任何字符。"},
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=300,
            )
            parsed = _parse_fact_json(raw_retry)
        if not parsed:
            if strict_high_risk:
                return FactAuditResult(
                    audited=False,
                    strict_mode=True,
                    distortion_detected=True,
                    issue="critic_parse_failed",
                    det_reasons=[],
                )
            return FactAuditResult(audited=False, strict_mode=False, issue="critic_parse_failed")
        return FactAuditResult(
            number_binding_ok=bool(parsed.get("number_binding_ok", True)),
            polarity_logic_ok=bool(parsed.get("polarity_logic_ok", True)),
            term_accuracy_ok=bool(parsed.get("term_accuracy_ok", True)),
            severe_colloquial_or_broken=bool(parsed.get("severe_colloquial_or_broken", False)),
            distortion_detected=bool(parsed.get("distortion_detected", False)),
            issue=str(parsed.get("issue", "OK"))[:80] or "OK",
            audited=True,
            strict_mode=strict_high_risk,
            det_reasons=[],
        )
    except Exception:
        # Strict high-risk mode fails closed so unaudited candidates are NEVER marked verified
        return FactAuditResult(
            audited=False,
            strict_mode=strict_high_risk,
            distortion_detected=bool(strict_high_risk),
            issue="critic_error" if strict_high_risk else "critic_skipped",
        )
