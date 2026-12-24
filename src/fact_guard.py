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


_CLAUSE_SPLIT_RE = re.compile(r"[，。；！？!?]+")
_STAT_TOPIC_CUES = ("显著", "差异", "统计", "意义", "外推", "清楚", "变化")
_DIRECT_NEG_TOKENS = ("不", "无", "没", "非", "未", "难", "缺乏", "尚无", "未见")


def check_polarity_preservation(source: str, candidate: str) -> tuple[bool, list[str]]:
    """Heuristic red-line guard detecting critical scientific negation/scope reversals.

    Note: This is a deterministic heuristic red-line check, NOT a formal semantic-equivalence proof.
    """
    reasons: list[str] = []
    cand_clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(candidate) if c.strip()]

    # 1. Partial-negation flip: e.g. "并不完全依赖" -> "不依赖", "完全依赖", or bare positive "依赖"
    if any(cue in source for cue in _PARTIAL_NEG_CUES):
        has_scope_marker = any(m in candidate for m in _PARTIAL_SCOPE_MARKERS)
        introduced_abs_flip = any(fl in candidate and fl not in source for fl in _ABS_NEG_FLIPS)
        if not has_scope_marker and introduced_abs_flip:
            reasons.append("polarity_partial_neg_flip")
        else:
            scope_clauses = [c for c in cand_clauses if any(m in c for m in _PARTIAL_SCOPE_MARKERS)]
            if scope_clauses and not any(any(nt in sc for nt in _NEG_TOKENS) for sc in scope_clauses):
                reasons.append("polarity_partial_neg_dropped_neg")
            elif not scope_clauses and not any(nt in candidate for nt in _DIRECT_NEG_TOKENS):
                # Caught bare stripping of partial negation ("并不完全依赖" -> "依赖")
                reasons.append("polarity_partial_neg_dropped_neg")

    # 2. Statistical non-significance / limitation cue stripped of negation (clause-aware!)
    for cue in _STAT_NEG_CUES:
        if cue in source:
            # 2a. Explicit positive assertion of "显著差异" when source negated it ("无显著差异" -> "存在显著差异，差异幅度有限")
            if cue in ("没有显著差异", "无显著差异", "不显著"):
                sig_diff_clauses = [c for c in cand_clauses if "显著差异" in c]
                if sig_diff_clauses and any(
                    not any(dnt in sc for dnt in _DIRECT_NEG_TOKENS) for sc in sig_diff_clauses
                ):
                    reasons.append(f"polarity_stat_neg_flipped:{cue}")
                    break

            topic_clauses = [c for c in cand_clauses if any(tc in c for tc in _STAT_TOPIC_CUES)]
            if topic_clauses:
                if not any(any(nt in tc for nt in _NEG_TOKENS) for tc in topic_clauses):
                    reasons.append(f"polarity_stat_neg_dropped:{cue}")
                    break
            elif not any(nt in candidate for nt in _NEG_TOKENS):
                reasons.append(f"polarity_stat_neg_dropped:{cue}")
                break

    return len(reasons) == 0, reasons


def check_acronym_integrity(source: str, candidate: str) -> tuple[bool, list[str]]:
    """Detect hallucinated 1-edit-distance acronym typos (e.g., BISI next to BSI) and dropped source acronyms."""
    reasons: list[str] = []
    src_acros = set(_ACRO_RE.findall(source or ""))
    cand_acros = set(_ACRO_RE.findall(candidate or ""))
    declared_in_cand = set(_DECLARED_ACRO_RE.findall(candidate or ""))
    reference_pool = src_acros | declared_in_cand

    # 1. Catch silently dropped source uppercase acronyms (e.g., dropping "BSI" completely)
    for missing_acro in sorted(src_acros - cand_acros):
        reasons.append(f"acronym_dropped:{missing_acro}")

    # 2. Block self-declared acronyms that are themselves 1-edit typos of a source acronym (prevents gloss bypass)
    for decl in sorted(declared_in_cand - src_acros):
        for ref in sorted(src_acros):
            if decl != ref and _levenshtein(decl, ref) == 1:
                reasons.append(f"acronym_typo:{decl}~{ref}")
                break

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


_CLEAN_ISSUE_SENTINELS = {
    "OK",
    "PASS",
    "PASSED",
    "NONE",
    "N/A",
    "NO ISSUE",
    "NO ISSUES",
    "无",
    "无误",
    "无错",
    "无错误",
    "无问题",
    "无异常",
    "无明显问题",
    "无事实错误",
    "无失真",
    "无偏差",
    "无遗漏",
    "正常",
    "通过",
    "一致",
    "完全一致",
    "准确",
    "准确无误",
    "事实一致",
    "数据一致",
    "术语无误",
    "数据无误",
    "逻辑无误",
}
_CLEAN_CLAUSE_RE = re.compile(
    r"^(?:(?:数据|数字|数值|事实|术语|逻辑|极性|语义|内容|表达|语气|全部|各项|整体|均|完全|基本)?(?:无误|无错|无错误|无问题|无异常|无失真|无偏差|无遗漏|准确|准确无误|一致|正常|通过|合格|OK))$"
)
_TONE_ONLY_CUE_RE = re.compile(
    r"(?:口语|聊天|语气|语病|流畅|生硬|不通顺|通顺|残句|缺主语|书面|冗余|风格|措辞|colloquial|tone|broken|grammar|style)",
    re.IGNORECASE,
)


def _is_clean_issue_text(issue: str) -> bool:
    """Return True strictly when `issue` is an unambiguous clean confirmation (never trips on '术语无误')."""
    raw = (issue or "").strip()
    if not raw:
        return False
    norm = re.sub(r"[\s。\.!！;；,，:：]+$", "", raw).upper()
    if norm in _CLEAN_ISSUE_SENTINELS:
        return True
    parts = [p.strip() for p in re.split(r"[，,、；;]+", norm) if p.strip()]
    if parts and all(_CLEAN_CLAUSE_RE.match(p) for p in parts):
        return True
    return False


def _issue_conflicts_with_clean_bools(issue: str, *, severe_colloquial_or_broken: bool = False) -> bool:
    """Fail-closed check: any non-clean `issue` when all booleans claim clean is treated as a conflict (R-11).

    Avoids brittle negative keyword blocklists that both miss phrasings like '限定词缺失'/'主语更换为对照组'
    and falsely reject positive confirmations like '术语无误'.
    """
    s = (issue or "").strip()
    if not s:
        return True
    if _is_clean_issue_text(s):
        return False
    # If LLM explicitly flagged ONLY `severe_colloquial_or_broken=True`, allow tone_review iff `issue` describes tone/style.
    if severe_colloquial_or_broken and _TONE_ONLY_CUE_RE.search(s):
        return False
    return True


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
    unchanged: bool = False
    det_reasons: list[str] = field(default_factory=list)

    @property
    def factual_ok(self) -> bool:
        """True strictly when an audited rewrite passed all factual checks without distortion or issue conflict."""
        if self.det_reasons or self.distortion_detected:
            return False
        if self.unchanged or not self.audited:
            return False
        if not (self.number_binding_ok and self.polarity_logic_ok and self.term_accuracy_ok):
            return False
        if _issue_conflicts_with_clean_bools(self.issue, severe_colloquial_or_broken=self.severe_colloquial_or_broken):
            return False
        return True

    @property
    def fully_clean(self) -> bool:
        if not self.factual_ok or self.severe_colloquial_or_broken:
            return False
        return _is_clean_issue_text(self.issue)


FACT_CRITIC_SYSTEM_PROMPT = (
    "你是一名极其严格的中文学术期刊审稿事实核查员。请对比【原文】与【改写候选】，只做只读核验，绝不改写文本。\n"
    "请严格按以下 4 项输出纯 JSON（不要输出任何 Markdown 或多余文字）：\n"
    "1. number_binding_ok (bool)：所有数字、百分比、统计值(F/p值)、年份/年代、样本量、图表/公式编号（如公式(4)、图2）及文献引用是否仍绑定到与原文完全一致的实验组/条件/对象？"
    "出现配对错位、遗漏公式/引文编号、年代时序错乱或对象张冠李戴必须判 false；正常语序调整或同义改写判 true。\n"
    "2. polarity_logic_ok (bool)：否定词、程度与范围限定（如“缓解/改善”不得夸大为“解决”，“可能/有望/可应用于”不得夸大为“必然/有广泛应用”，“较早”不得改为“最早”，“相对有限”不得改为“很小”，“并不完全/不显著/无显著差异”不得反转）"
    "以及因果、主客体与对比方向是否忠于原意？出现程度拔高、范围偷换、主客颠倒或凭空臆造结论必须判 false。\n"
    "3. term_accuracy_ok (bool)：专业术语、概念类别、人名、英文缩写、公式符号是否精准无误？"
    "严禁偷换相近但不同的概念（如“归一化”改为“标准化”、“递延所得税负债”缩为“递延所得税”、“学科”改为“技术”、“现场调研”改为“统计分析”）或混淆指标与操作（如把评估指标误写成处理步骤）；"
    "正常补写常见中文译名或保留标准缩写判 true。\n"
    "4. severe_colloquial_or_broken (bool)：是否出现破坏学术严谨度的口语化/聊天体、别字/错字（如“再利用”误作“在利用”）、"
    "搭配不当（如“用户的电影”“达到最大的后”“无限制的增加”）、缺主语/缺谓语残句或畸形标点（如“，，”）？轻微平实直白的学者表达判 false。\n"
    "5. issue (string)：若前 3 项全 true 且第 4 项为 false，写 \"OK\"；否则用不超过 35 字精准指出具体错误点。\n"
    '输出格式：{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"issue":"OK"}'
)

STRICT_HIGH_RISK_FACT_PROMPT = (
    "你是一名极其严谨的中文学术论文高风险段落审稿级事实与数据核查员。下面给出【原文】与【改写候选】。\n"
    "该段落属于高风险或大幅重构段，请你逐句逐项对照核验，只做只读裁判，绝不改写文本，严格输出纯 JSON（不要输出任何 Markdown 或多余文字）：\n"
    "1. number_binding_ok (bool)：逐一核对原文每一个数字、年份/年代、月份、百分比、金额/量级单位（万/亿/元/亩等）、样本量、模型版本号（如 GPT-3/o1/R1）、"
    "统计值（F/p/r/t）、公式/图表编号（如公式(4)/图2）与参考文献编号（如 [1][8]），确认其数值与绑定的主体/指标/实验组完全一致、无遗漏、无增删篡改、无张冠李戴。\n"
    "2. polarity_logic_ok (bool)：核对核心论断、因果方向、主客体归属、对比关系、否定词及程度/范围限定（严禁将“缓解”夸大为“解决”、“可能/可应用于”夸大为“必然/有广泛应用”、“较早”改为“最早”、“并不完全/不显著”反转，严禁凭空添加原文未声明的结论或删除关键前提）。\n"
    "3. term_accuracy_ok (bool)：核对专业术语、概念类别、人名、地名、机构名、英文缩写、公式符号是否准确无拼写错误或概念偷换（如“归一化≠标准化”“递延所得税负债≠递延所得税”“学科≠技术”）。\n"
    "4. severe_colloquial_or_broken (bool)：是否出现破坏学术严谨度的口语化/聊天体、错别字（如“在利用”）、缺主语/缺谓语残句、搭配失当或畸形标点？轻微平实学者表达判 false。\n"
    "5. distortion_detected (bool)：综合以上各项，只要存在任何数据错配、程度夸大、概念偷换、逻辑失真或核心论点跑偏即判 true；全部忠实原意判 false。\n"
    "6. issue (string)：若前 3 项全 true 且第 4、5 项均为 false，写 \"OK\"；否则用不超过 35 字精准指出具体哪个数、哪个术语或哪个逻辑对不上。\n"
    '输出格式：{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
)


def _parse_fact_json(raw: str, strict_high_risk: bool = False) -> dict[str, Any] | None:
    """Strictly parse and schema-validate fact-critic JSON (rejects string booleans & missing required keys)."""
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    required_bools = (
        "number_binding_ok",
        "polarity_logic_ok",
        "term_accuracy_ok",
        "severe_colloquial_or_broken",
    ) + (("distortion_detected",) if strict_high_risk else ())
    for key in required_bools:
        if key not in obj or not isinstance(obj[key], bool):
            return None
    if "distortion_detected" in obj and not isinstance(obj["distortion_detected"], bool):
        return None
    if "issue" not in obj or not isinstance(obj["issue"], str) or not obj["issue"].strip():
        return None
    return obj


def audit_candidate_fidelity(
    source: str,
    candidate: str,
    ds_client: DeepSeekClient | None = None,
    strict_high_risk: bool = False,
) -> FactAuditResult:
    """Run deterministic guards + optional Read-Only DeepSeek Fact Critic (temperature=0.0, disk-cached).

    Always fails closed when an LLM critic is configured (`ds_client is not None`) and parsing/API fails,
    preventing unverified candidates from ever being counted as verified passes.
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

    if source.strip() == candidate.strip():
        return FactAuditResult(
            audited=False,
            unchanged=True,
            strict_mode=strict_high_risk,
            issue="unchanged",
            det_reasons=[],
        )

    if ds_client is None:
        return FactAuditResult(
            audited=False,
            unchanged=False,
            strict_mode=strict_high_risk,
            issue="unverified_no_client",
            det_reasons=[],
        )

    sys_prompt = STRICT_HIGH_RISK_FACT_PROMPT if strict_high_risk else FACT_CRITIC_SYSTEM_PROMPT
    user_msg = f"【原文】\n{source}\n\n【改写候选】\n{candidate}"
    is_reasoner = "reasoner" in str(getattr(ds_client, "model", "") or "").lower()
    req_max_tok = 4096 if is_reasoner else (260 if strict_high_risk else 180)
    retry_max_tok = 4096 if is_reasoner else 300
    try:
        raw = ds_client.chat(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=req_max_tok,
        )
        parsed = _parse_fact_json(raw, strict_high_risk=strict_high_risk)
        if not parsed:
            # Retry once with explicit JSON-only reminder before failing closed
            raw_retry = ds_client.chat(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg + "\n\n注意：只输出合法单行JSON对象，所有布尔值必须是 true/false，不要输出其他任何字符。"},
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=retry_max_tok,
            )
            parsed = _parse_fact_json(raw_retry, strict_high_risk=strict_high_risk)
        if not parsed:
            return FactAuditResult(
                audited=False,
                strict_mode=strict_high_risk,
                distortion_detected=True,
                issue="critic_parse_failed",
                det_reasons=[],
            )
        issue_str = parsed["issue"].strip()[:80]
        bools_clean = bool(
            parsed["number_binding_ok"]
            and parsed["polarity_logic_ok"]
            and parsed["term_accuracy_ok"]
            and not parsed.get("distortion_detected", False)
        )
        contradiction = bools_clean and _issue_conflicts_with_clean_bools(
            issue_str,
            severe_colloquial_or_broken=parsed["severe_colloquial_or_broken"],
        )
        return FactAuditResult(
            number_binding_ok=parsed["number_binding_ok"],
            polarity_logic_ok=parsed["polarity_logic_ok"],
            term_accuracy_ok=parsed["term_accuracy_ok"],
            severe_colloquial_or_broken=parsed["severe_colloquial_or_broken"],
            distortion_detected=bool(parsed.get("distortion_detected", False) or contradiction),
            issue=issue_str,
            audited=True,
            strict_mode=strict_high_risk,
            det_reasons=[],
        )
    except Exception:
        # Always fail closed when LLM critic fails so unaudited candidates are NEVER marked verified
        return FactAuditResult(
            audited=False,
            strict_mode=strict_high_risk,
            distortion_detected=True,
            issue="critic_error" if strict_high_risk else "critic_skipped",
        )
