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
_POS_STAT_SIG_CORE_RE = re.compile(
    r"(?:显著(?:高于|低于|正相关|负相关|相关|影响|提升|降低|改善|下降|上升|促进|抑制|差异)|具有统计学意义)"
)
_POS_STAT_NEG_SUFFIXES = (
    "没有存在",
    "未表现出",
    "不存在",
    "不具备",
    "不具有",
    "未呈现",
    "未达到",
    "未体现",
    "未产生",
    "没有产生",
    "未带来",
    "没有带来",
    "不会产生",
    "不能产生",
    "无法产生",
    "难以产生",
    "并未",
    "未能",
    "难以",
    "无法",
    "不能",
    "不会",
    "不易",
    "很难",
    "缺乏",
    "尚未",
    "尚无",
    "没有",
    "并不",
    "并非",
    "未见",
    "未达",
    "不呈",
    "不显",
    "不",
    "无",
    "非",
    "未",
    "没",
)
_POS_STAT_BRIDGE_VERBS = ("产生", "带来", "造成", "引发", "形成", "呈现", "表现出", "达到")
_POS_STAT_CLAUSE_BOUND_RE = re.compile(r"[，。；！？、,.;!?\n]")
_POS_STAT_SIG_KEEP_CUES = ("显著", "统计学意义", "统计学差异", "统计意义")


def _has_positive_stat_sig_claim(text: str) -> bool:
    """Return True iff `text` contains an unnegated positive statistical-significance claim."""
    s = text or ""
    for m in _POS_STAT_SIG_CORE_RE.finditer(s):
        pre = s[: m.start()]
        parts = _POS_STAT_CLAUSE_BOUND_RE.split(pre)
        clause_pre = (parts[-1] if parts else pre).strip()
        if clause_pre.endswith(_POS_STAT_NEG_SUFFIXES):
            continue
        # Also catch negated light verbs directly before the claim (e.g., "未能产生显著影响", "无法带来显著提升")
        neg_bridged = False
        for bv in _POS_STAT_BRIDGE_VERBS:
            if clause_pre.endswith(bv):
                before_bv = clause_pre[: -len(bv)].rstrip("地得")
                if before_bv.endswith(_POS_STAT_NEG_SUFFIXES):
                    neg_bridged = True
                break
        if neg_bridged:
            continue
        return True
    return False
_NEG_TOKENS = ("不", "无", "没", "非", "未", "尚", "难", "不足", "有限", "欠缺", "缺乏")

_ACRO_RE = re.compile(r"(?<![A-Za-z])[A-Z][A-Z0-9]{2,9}(?![A-Za-z])")
_DECLARED_ACRO_RE = re.compile(r"[\(（][^()（）]{3,60}[,，\s]([A-Z][A-Z0-9]{1,9})[\)）]")
_BILINGUAL_EXP_RE = re.compile(
    r"[\(（]\s*([A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,5})\s*[,，;；]\s*(?:简称|缩写|即)?\s*([A-Z][A-Z0-9]{1,9})\s*[\)）]"
    r"|([A-Za-z][A-Za-z\-]+(?:\s+[A-Za-z][A-Za-z\-]+){1,5})\s*[\(（]\s*([A-Z][A-Z0-9]{1,9})\s*[\)）]"
)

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

    # 3. Positive statistical significance qualifier dropped (e.g. "显著低于" -> "低于", "显著影响" -> "影响")
    if _has_positive_stat_sig_claim(source) and not any(m in candidate for m in _POS_STAT_SIG_KEEP_CUES):
        reasons.append("polarity_stat_sig_dropped")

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

    # 3. Preserve first-mention English multi-word full-name expansions paired with acronyms (e.g., "(Latent Dirichlet Allocation, LDA)")
    cand_lower = (candidate or "").lower()
    for m in _BILINGUAL_EXP_RE.finditer(source or ""):
        full_name = (m.group(1) or m.group(3) or "").strip()
        acro = (m.group(2) or m.group(4) or "").strip()
        if not full_name or not acro:
            continue
        words = [w.lower() for w in re.findall(r"[A-Za-z]{3,}", full_name)]
        if len(words) >= 2 and not all(w in cand_lower for w in words):
            reasons.append(f"acronym_expansion_dropped:{acro}")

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
    "你是一名极其严格的中文学术期刊审稿事实核查员。请逐句对照【原文】与【改写候选】，先做简短差异排查，再给出布尔判定（严禁改写文本）。\n"
    "请严格按以下字段顺序输出单行纯 JSON（不要 Markdown 代码块或多余文字）：\n"
    "1. diffs (string)：先用不超过110字逐句核查五类常见改写隐患：①数字/年份/统计量/公式与图表及列范围编号/引文是否遗漏或错绑对象；"
    "②情态、时态与结论强度是否漂移（如把“能够/可能/可应用于/旨在/有望/加速实现”改为“已经/实现了/必然/广泛”，或反过来把已然事实弱化为“能够”；把“缓解/应对/改善”拔高为“解决”；删漏“显著/潜在/往往/主要/核心/部分”等限定）；"
    "③专业术语、数学符号指代绑定、概念类别、英文首次全称与缩写及并列/括注双对象范围（如“甲或乙”“甲(乙)”被缩为“甲”，或“指标≠数据”“定位≠地位”“影响≠预测”）或主客体/因果/对比关系是否被偷换、截断、遗漏论证维度或擅添原文未提及的前提/结论；"
    "④是否出现错别字、叠词重复（如“方法方法”“模型中模型”）、口语化、缺主语/缺谓语残句（如“由于…使…”无主句）、动宾搭配不当或明显句式杂糅。"
    "若正常学术同义改写且完全忠实通顺，写“无实质偏差”。\n"
    "2. number_binding_ok (bool)：所有数字、年份、公式/图表与列编号、统计值与引文及其绑定对象均准确一致无遗漏。\n"
    "3. polarity_logic_ok (bool)：逻辑方向、因果强度、情态与时态（或然/必然/目标/已然事实）、显著性与范围限定及主客体归属完全忠实原意。\n"
    "4. term_accuracy_ok (bool)：专业术语、概念边界、英文缩写与并列/括注范围均准确无偷换、无截断、无错别字。\n"
    "5. severe_colloquial_or_broken (bool)：是否出现口语化、叠词重复、残句、缺主语/谓语或明显搭配不当/句式杂糅。\n"
    "6. issue (string)：若前3个bool全true且第5项为false，写 \"OK\"；否则用不超过40字精准指出首要缺陷。\n"
    '输出格式：{"diffs":"无实质偏差","number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"issue":"OK"}'
)

STRICT_HIGH_RISK_FACT_PROMPT = (
    "你是一名极其严谨的中文学术论文高风险段落审稿级事实与数据核查员。下面给出【原文】与【改写候选】。\n"
    "该段落属于高风险或大幅重构段，请你逐句对照核验，先做简短差异排查，再给出布尔判定（严禁改写文本），严格按顺序输出单行纯 JSON（不要 Markdown 或多余文字）：\n"
    "1. diffs (string)：先用不超过130字逐一比对原文与改写稿：①每一个数字/年份/年代/百分比/量级单位/样本量/模型版本号/统计值/公式与图表及列范围编号/参考文献编号是否完全对得上绑定主体；"
    "②因果方向、对比关系、主客体归属、否定词、情态/时态与程度限定（如“能够/可能/旨在/有望≠已经/实现了/必然”“缓解/应对≠解决”“显著/潜在/往往/核心”不可漏删，已然结论不可随意改为或然）是否完全忠实；"
    "③专业术语、概念类别、并列与括注双对象范围（如“甲或乙”“甲(乙)”不可缩为“甲”，“指标≠数据”“定位≠地位”“影响≠预测”）及英文首次全称/缩写是否准确无偷换、无截断、无遗漏测量/论证维度；"
    "④是否有错别字、叠词重复、口语词、缺主语/缺谓语残句（如“由于…使…”）、动宾搭配不当或句式杂糅。若完全忠实通顺写“无实质偏差”。\n"
    "2. number_binding_ok (bool)：全部数值、年份/年代、公式/图表与列编号及文献引文与绑定对象完全一致、无遗漏、无张冠李戴。\n"
    "3. polarity_logic_ok (bool)：核心论断、因果/对比方向、主客体归属、否定与情态/时态/显著性限定完全忠于原意，无拔高、无弱化、无臆造。\n"
    "4. term_accuracy_ok (bool)：专业术语、概念类别、英文缩写与并列/括注范围准确无偷换、无截断、无错别字。\n"
    "5. severe_colloquial_or_broken (bool)：是否出现口语化、叠词重复、错别字、缺主语/谓语残句、搭配失当、句式杂糅或畸形标点。\n"
    "6. distortion_detected (bool)：综合以上各项，只要存在任何数据错配、情态/程度偏移、概念偷换、范围缩水、逻辑失真或核心论点跑偏即判 true；全部忠实原意判 false。\n"
    "7. issue (string)：若前3个bool全true且第5、6项均为false，写 \"OK\"；否则用不超过40字精准指出具体缺陷。\n"
    '输出格式：{"diffs":"无实质偏差","number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
)

STRICT_SUBTLE_LOGIC_SYNTAX_PROMPT = (
    "你是一名中文学术期刊终审复核编辑。假设数字与引文已初核，现在请你专门逐句复查【原文】与【改写候选】之间是否存在四类容易被初审漏过的隐蔽实质瑕疵（严禁改写文本）：\n"
    "① 情态/时态与程度漂移：如把“能够/可能/旨在/有望/将/加速实现”改为“已经/实现了/必然/使之成为”，或把已然发现弱化为“能够/可能”；把“缓解/应对/改善”夸大为“解决”；漏删“显著/潜在/主要/核心/往往/部分/较早”等关键限定。\n"
    "② 概念边界与范围偷换：如把并列或括注双对象（“A或B”“A与B”“A(B)”）缩水成单一对象；把专业概念换成不同或更泛的词（如“财务指标→财务数据”“优质服务→客服服务”“影响→预测”“法律定位→法律地位”）；擅自增补原文没有的实体/因果断言，或遗漏原文明确交代的测量维度、列/表范围与核心结论。\n"
    "③ 逻辑与指代错误：主客体颠倒、因果与条件关系错位、强行加入原文没有的“然而/因此”等错误转折因果。\n"
    "④ 学术汉语语法与搭配硬伤：无主语/缺谓语残句（如“由于…使…”）、动宾搭配失当、句式杂糅（如“属于一种处于…”“将…进行…进行…”“推动了…的被…”）、词重复或口语化表达。\n"
    "注意：允许正常的学术同义改写、句式重组与语序调整；只要核心语义、情态强度、概念边界与中文语法完整准确，即判通过，切勿吹毛求疵。严格按顺序输出单行纯 JSON（不要 Markdown 或多余文字）：\n"
    '{"diffs":"无实质偏差","number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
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
    two_stage_verify: bool = False,
) -> FactAuditResult:
    """Run deterministic guards + optional Read-Only DeepSeek Fact Critic (temperature=0.0, disk-cached).

    Always fails closed when an LLM critic is configured (`ds_client is not None`) and parsing/API fails,
    preventing unverified candidates from ever being counted as verified passes.
    When `two_stage_verify=True` and `strict_high_risk=True` (non-reasoner filter), candidates passing
    Pass 1 undergo a focused Pass 2 subtle-logic/modality/concept/syntax verification (same model family,
    completely heterogeneous from any independent `deepseek-reasoner` auditor).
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
    req_max_tok = 4096 if is_reasoner else (540 if strict_high_risk else 420)
    retry_max_tok = 4096 if is_reasoner else 560

    def _run_llm_pass(prompt_str: str, expect_strict: bool) -> FactAuditResult:
        raw = ds_client.chat(
            messages=[
                {"role": "system", "content": prompt_str},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.0,
            top_p=1.0,
            max_tokens=req_max_tok,
        )
        parsed = _parse_fact_json(raw, strict_high_risk=expect_strict)
        if not parsed:
            raw_retry = ds_client.chat(
                messages=[
                    {"role": "system", "content": prompt_str},
                    {"role": "user", "content": user_msg + "\n\n注意：只输出合法单行JSON对象，所有布尔值必须是 true/false，不要输出其他任何字符。"},
                ],
                temperature=0.0,
                top_p=1.0,
                max_tokens=retry_max_tok,
            )
            parsed = _parse_fact_json(raw_retry, strict_high_risk=expect_strict)
        if not parsed:
            return FactAuditResult(
                audited=False,
                strict_mode=expect_strict,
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
            strict_mode=expect_strict,
            det_reasons=[],
        )

    try:
        res1 = _run_llm_pass(sys_prompt, strict_high_risk)
        if two_stage_verify and strict_high_risk and (not is_reasoner) and res1.fully_clean:
            res2 = _run_llm_pass(STRICT_SUBTLE_LOGIC_SYNTAX_PROMPT, True)
            if not res2.fully_clean:
                return res2
        return res1
    except Exception:
        # Always fail closed when LLM critic fails so unaudited candidates are NEVER marked verified
        return FactAuditResult(
            audited=False,
            strict_mode=strict_high_risk,
            distortion_detected=True,
            issue="critic_error" if strict_high_risk else "critic_skipped",
        )
