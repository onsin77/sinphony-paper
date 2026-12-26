"""Hybrid Automated De-AIGC Engine: DeepSeek API (or local QLoRA) + Local Auxiliary Verifier Suite.

Architecture (Generate-Verify-Refine):
1. Scan & Route: Score all paragraphs locally with `V3.5-Qwen0.5B` distilled proxy; skip already-green
   human paragraphs (`v35_prob < skip_threshold`) to preserve authentic writing & save 40-60% API cost.
2. Placeholder Guard: Mask formulas, citations, numbers+units, and acronyms (`⟦...⟧`) before generation.
3. Multi-Strategy Best-of-K (Round 1): Generate K=3 structurally diverse academic rewrites concurrently.
4. Local Auxiliary Verifier Hard Gate + Risk Ranking (all on RTX 5070 8GB, zero API cost):
   - `PlaceholderGuard` (100% rigid token preservation, 0 hallucination)
   - `BAAI/bge-large-zh-v1.5` semantic similarity
   - `IDEA-CCNL/Erlangshen-Roberta-110M-NLI` bidirectional entailment & contradiction
   - `V3.5-Qwen0.5B` distilled proxy (`checkpoints/vip_proxy_qwen05b_v35_distilled/best`)
   - `FluencyPerplexityScorer` (`Qwen2.5-0.5B` PPL + Fast-DetectGPT curvature)
   - 13-gram copy ratio, sentence-length burstiness CV, cliché density
5. Diagnostic Feedback Repair (Round 2): If Round 1 best still >= target_prob or failed hard gate,
   inject concrete verifier diagnostics into a targeted Round 2 repair prompt.
"""

from __future__ import annotations

import concurrent.futures
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .deepseek_client import DeepSeekClient
from .metrics import (
    AI_CLICHE_PATTERNS,
    BgeSimilarityScorer,
    BidirectionalNliScorer,
    FluencyPerplexityScorer,
    ProxyDetectorScorer,
    compute_burstiness,
    compute_cliche_stats,
    compute_copy_ratio,
    verify_factual_gate,
)
from .placeholder_guard import protect_with_placeholders, restore_placeholders

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_SYSTEM_PROMPT = (
    "你是一名中文学术论文润色与去模板化专家，协助作者消除机械化AI套话与商业检测误报。\n"
    "必须严格遵守以下硬性规则：\n"
    "1. 严禁篡改原意、严禁编造或删减任何数据、实验条件、公式或结论；\n"
    "2. 原文中的所有占位符（形如 ⟦NUM_1⟧、⟦CITE_1⟧、⟦TERM_1⟧、⟦FORM_1⟧ 等）必须逐字、逐个原样保留，不得增删或改写；\n"
    "3. 严禁使用高频AI模板词（如：综上所述、值得注意的是、此外、与此同时、不仅如此、具体而言、换言之、显而易见、毫无疑问、在此基础上、进一步而言、扮演着至关重要的角色、具有重要意义、提供了新的思路、奠定了坚实基础、从而显著提升）；\n"
    "4. 仅输出改写后的纯正文段落，不要输出任何解释、标题、Markdown 符号或前后缀。"
)

STRATEGY_INSTRUCTIONS: list[tuple[str, str, float]] = [
    (
        "restructure_rhythm",
        "改写策略【语序重组+长短句交错】：彻底打乱原句的叙述顺序（例如先亮核心机制或现象，再补充约束条件；拆分长定语与总分总框架），"
        "刻意制造明显的句长起伏（将 10-18 字的短断句与 30-50 字的展开句交错排布），消除三连排比与工整对仗。",
        0.78,
    ),
    (
        "scholarly_plain",
        "改写策略【一线学者平实直叙】：模仿高校理工/人文研究者亲手撰写正文初稿的质朴学术笔法，"
        "把抽象名词化表述（如“呈现出显著的优化趋势”“实现了对……的有效赋能”）改为具体主语加直白动词，去掉多余过渡连词，靠前后语义逻辑自然衔接。",
        0.86,
    ),
    (
        "perspective_shift",
        "改写策略【视角切换与精炼表达】：转换主被动或观察切入点（例如从具体对象、瓶颈或实验结果切入而非“本文/该方法”），"
        "压缩套话修饰，适当调整分句边界，保持学术严谨度与专业度不降反升。",
        0.92,
    ),
]

_CLEAN_PREFIX_RE = re.compile(r"^(?:改写后[：:\s]*|润色后[：:\s]*|修改版[：:\s]*|输出[：:\s]*|<摘要>\s*|【摘要】\s*)")
_TAG_ARTIFACT_RE = re.compile(
    r"</?(?:摘要|正文|段落|改写|br|p|div|span|system|user|assistant|output|text|summary|body|content)\b[^<>]*/?>",
    flags=re.IGNORECASE,
)


_HALLUCINATED_SEC_PREFIX_RE = re.compile(r"^(?:[（(][一二三四五六七八九十]+[）)]|[一二三四五六七八九十]+、)")
_ANY_SEC_PREFIX_RE = re.compile(r"^(?:[（(][一二三四五六七八九十\d]+[）)]|[一二三四五六七八九十]+、|\d+(?:\.\d+)*\s)")


def _has_unbalanced_pair(text: str, open_ch: str, close_ch: str) -> bool:
    depth = 0
    for ch in text:
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth < 0:
                return True
    return depth != 0


def has_unbalanced_cjk_delimiters(text: str, source: str = "") -> bool:
    """Detect inverted or unbalanced Chinese quotes/brackets (“”, （）, 《》, 【】) introduced by generation."""
    for o_ch, c_ch in (("“", "”"), ("（", "）"), ("《", "》"), ("【", "】")):
        if _has_unbalanced_pair(text, o_ch, c_ch):
            if not source or not _has_unbalanced_pair(source, o_ch, c_ch):
                return True
    return False


_HALLUCINATED_EN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9-]{2,}")
_HALLUCINATED_EN_2CHAR_UPPER_RE = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}(?![A-Za-z0-9])")
_UNICODE_HYPHEN_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2212\u00ad]")
_HALLUCINATED_EN_ALLOWLIST = frozenset({"ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi", "xii"})
_PLACEHOLDER_STRIP_RE = re.compile(r"⟦[^⟧]*⟧")
_BROAD_CJK_AFTER_PUNC_SPACE_RE = re.compile(r"([。！？；，、：])[ \t\u3000\u00a0]+")
_BROAD_CJK_BEFORE_PUNC_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff”’）》】⟧])[ \t\u3000\u00a0]+([。！？；，、：）》】”’])")


def clean_cjk_punc_spacing(text: str) -> str:
    """Strip spurious horizontal spaces directly after/before full-width Chinese punctuation without touching English/citations."""
    s = (text or "").strip()
    if not s:
        return s
    s = _BROAD_CJK_AFTER_PUNC_SPACE_RE.sub(r"\1", s)
    s = _BROAD_CJK_BEFORE_PUNC_SPACE_RE.sub(r"\1", s)
    return s.strip()


def has_spurious_cjk_punc_space(text: str) -> bool:
    """Detect spurious horizontal whitespace immediately after or before full-width CJK punctuation."""
    s = text or ""
    return bool(_BROAD_CJK_AFTER_PUNC_SPACE_RE.search(s) or _BROAD_CJK_BEFORE_PUNC_SPACE_RE.search(s))


def _english_stem_variants(tok_lower: str) -> set[str]:
    """Lightweight morphological stem set to avoid flagging harmless plural/tense inflections (e.g. ResNet->ResNets)."""
    out = {tok_lower}
    if len(tok_lower) >= 4 and tok_lower.endswith("s") and not tok_lower.endswith("ss"):
        out.add(tok_lower[:-1])
    if len(tok_lower) >= 5 and tok_lower.endswith("es"):
        out.add(tok_lower[:-2])
    if len(tok_lower) >= 5 and tok_lower.endswith("ies"):
        out.add(tok_lower[:-3] + "y")
    if len(tok_lower) >= 5 and tok_lower.endswith("ed"):
        out.add(tok_lower[:-2])
        out.add(tok_lower[:-1])
    if len(tok_lower) >= 6 and tok_lower.endswith("ing"):
        out.add(tok_lower[:-3])
        out.add(tok_lower[:-3] + "e")
    return out


def find_hallucinated_english_tokens(source: str, candidate: str) -> list[str]:
    """Return sorted English words/acronyms (>=3 chars or standalone 2-char uppercase) newly invented in `candidate`.

    Fail-closed when `source` is empty/whitespace (all English tokens in `candidate` are flagged).
    Normalizes Unicode hyphens and tolerates basic morphological inflections (e.g. ResNet->ResNets, model->models).
    """
    if not (candidate or "").strip():
        return []
    src_clean = _UNICODE_HYPHEN_RE.sub("-", _PLACEHOLDER_STRIP_RE.sub(" ", source or ""))
    cand_clean = _UNICODE_HYPHEN_RE.sub("-", _PLACEHOLDER_STRIP_RE.sub(" ", candidate or ""))
    src_tokens = {t.lower().rstrip("-") for t in _HALLUCINATED_EN_TOKEN_RE.findall(src_clean)}
    src_tokens |= {t.replace("-", "") for t in list(src_tokens) if "-" in t}
    src_subtokens = {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9]{1,}", src_clean)}
    src_stems: set[str] = set()
    for t in (src_tokens | src_subtokens):
        src_stems |= _english_stem_variants(t)

    added: set[str] = set()
    cand_tokens = list(_HALLUCINATED_EN_TOKEN_RE.findall(cand_clean)) + list(
        _HALLUCINATED_EN_2CHAR_UPPER_RE.findall(cand_clean)
    )
    for tok in cand_tokens:
        tl_raw = tok.lower()
        tl = tl_raw.rstrip("-")
        if len(tl) < 2 or tl in _HALLUCINATED_EN_ALLOWLIST:
            continue
        if tl_raw in src_tokens or tl in src_tokens or tl in src_subtokens:
            continue
        if _english_stem_variants(tl) & src_stems:
            continue
        if "-" in tl and tl.replace("-", "") in src_tokens:
            continue
        if any(tl in st for st in src_tokens):
            continue
        parts = [p for p in tl.split("-") if p]
        if len(parts) >= 2 and all(
            (p in src_subtokens or bool(_english_stem_variants(p) & src_stems) or p.isdigit()) for p in parts
        ):
            continue
        added.add(tok)
    return sorted(added)


def has_hallucinated_english_tokens(candidate: str, source: str = "") -> bool:
    """Hard gate: reject candidates that hallucinate new English acronyms/words absent from `source` (fail-closed if source empty)."""
    return bool(find_hallucinated_english_tokens(source, candidate))


# Generic Chinese academic stutter / broken-syntax patterns (zero dataset-specific hardcoding)
_CJK_WORD_STUTTER_RE = re.compile(r"([\u4e00-\u9fff]{2,4})\1")
_CJK_BRIDGED_STUTTER_RE = re.compile(r"([\u4e00-\u9fff]{2,4})[上中内里]\1")
_CJK_BROKEN_SYNTAX_PATTERNS = (
    re.compile(r"的的后|最大的后|无限制的(?:增加|增大|增长|提升)"),
    re.compile(r"旨在将[^。！？；]{2,32}得到"),
    re.compile(r"(?:^|[。！？；])\s*随着[^。！？；]{2,24}(?:的兴起|的发展|的推进|的普及)[，,]为"),
    re.compile(r"(?:^|[。！？；])\s*通过[^。！？；]{2,22}对[^。！？；]{2,22}起(?:着|到)"),
    re.compile(r"(?:^|[。！？；])\s*由于[^。！？；]{2,36}[，,]使(?!用|者|命|馆|节|能)(?:得)?"),
    re.compile(r"超过[^。！？；，、]{1,16}(?:以上|之多)|低于[^。！？；，、]{1,16}以下|大于[^。！？；，、]{1,16}以上|小于[^。！？；，、]{1,16}以下"),
    re.compile(r"将[^。！？；，]{1,20}进行[^。！？；，]{1,12}进行"),
    re.compile(
        r"(?:推动|促进|导致|引起|造成|加速|实现)了?[^。！？；，]{1,20}的被[\u4e00-\u9fff]"
        r"|的被(?:重视|忽视|低估|高估|认可|接受|采用|广泛|边缘化|替代|取代|削弱|强化|打破|放大)"
    ),
    re.compile(r"属于一种处于|作为一种[^。！？；，]{2,16}的一种"),
    re.compile(r"[\u4e00-\u9fff]的[\u4e00-\u9fff]{1,6}的的"),
    re.compile(r"，，|。。"),
)
# Legitimate Chinese ABAB reduplications that rarely occur in academic prose (never false-reject if present in source)
_VALID_CJK_ABAB_ALLOWLIST = frozenset({"一一对应", "方方面面"})


def has_word_stutter_or_broken_syntax(candidate: str, source: str = "") -> bool:
    """Deterministic linguistic hard gate: catch LLM word stutters (e.g. '系统系统', '模型中模型') & broken hybrid syntax absent from `source`."""
    cand = (candidate or "").strip()
    src = (source or "").strip()
    if not cand:
        return False
    for m in _CJK_WORD_STUTTER_RE.finditer(cand):
        span = m.group(0)
        if span in _VALID_CJK_ABAB_ALLOWLIST:
            continue
        if span not in src:
            return True
    for m in _CJK_BRIDGED_STUTTER_RE.finditer(cand):
        span = m.group(0)
        if span not in src:
            return True
    for pat in _CJK_BROKEN_SYNTAX_PATTERNS:
        for m in pat.finditer(cand):
            if m.group(0) not in src:
                return True
    return False


def has_runon_comma_splice(text: str, source: str = "") -> bool:
    """Guard against '一逗到底' run-on comma-spliced sentences (e.g., 145+ chars or multi-sentence collapsed into 1 comma chain)."""
    s = (text or "").strip()
    if len(s) < 95:
        return False
    sents = [seg.strip() for seg in re.split(r"[。！？!?]+", s) if seg.strip()]
    if not sents:
        return False
    src_sents = [seg.strip() for seg in re.split(r"[。！？!?]+", (source or "").strip()) if seg.strip()]
    src_max_len = max((len(x) for x in src_sents), default=0)
    src_max_commas = max((x.count("，") for x in src_sents), default=0)

    max_len = max(len(x) for x in sents)
    max_commas = max(x.count("，") for x in sents)
    # Reject single 145+ char clause with >=6 commas unless source itself was already an equally long run-on sentence
    if max_len >= 145 and max_commas >= 6 and not (src_max_len >= 145 and src_max_commas >= 6):
        return True
    # Reject collapsing a multi-sentence source (>=2 sentences) into 1 single >=95c comma-heavy sentence (>=5 commas)
    if len(sents) == 1 and len(src_sents) >= 2 and max_commas >= 5:
        return True
    return False


def has_cjk_typography_leak(text: str, source: str = "") -> bool:
    """Detect ANY half-width CJK punctuation, stray ASCII quote, HTML/role/angle tag, broken braces/quotes, hallucinated heading, or placeholder."""
    if not text:
        return False
    if '"' in text or "⟦" in text or "⟧" in text:
        return True
    if _TAG_ARTIFACT_RE.search(text):
        return True
    if re.search(r"<\s*[\u4e00-\u9fff]|[\u4e00-\u9fff。！？；，]\s*>", text):
        return True
    if text.lstrip().startswith("<") and not (source or "").lstrip().startswith("<"):
        return True
    if re.search(r"([\u4e00-\u9fff]{10,})\s*(?:\[\d+\]\s*)?\1", text):
        return True
    if re.search(r"[\u4e00-\u9fff\u201d\u2019\uff09\u300b\u3011][,\.:;?!]", text):
        return True
    if re.search(r"[A-Za-z0-9\)%]\s*,\s*[\u4e00-\u9fff]", text):
        return True
    if "：。" in text or "，。" in text:
        return True
    if "^^" in text and "^^" not in source:
        return True
    if text.count("{") != text.count("}"):
        return True
    if source and ("{" not in source and "}" not in source) and ("{" in text or "}" in text):
        return True
    if has_unbalanced_cjk_delimiters(text, source=source):
        return True
    if source and not _ANY_SEC_PREFIX_RE.match(source.strip()) and _HALLUCINATED_SEC_PREFIX_RE.match(text.strip()):
        return True
    return False


def normalize_cjk_punctuation(text: str) -> str:
    """Fix HC3-style ASCII punctuation & stray tag/quote artifacts without touching decimals, URLs, or math.

    Prevents both typographic corruption in Word exports AND detector reward-hacking on half-width `, . : ; "` or tags.
    """
    s = _TAG_ARTIFACT_RE.sub("", text or "").strip()
    # Strip stray leading ordinal/emphasis angle tags and unwrap <中文> -> 中文 (never fabricate 《》 or ：)
    s = re.sub(r"^<[一二三四五六七八九十\d]+>[、，：:\s]*", "", s)
    s = re.sub(r"<([\u4e00-\u9fff][^<>\n]{0,26})>", r"\1", s)
    s = re.sub(r"<\s+(?=[\u4e00-\u9fff])", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff。！？；，])\s*>", "", s)
    # Fix stray double caret typo (e.g., QK^^T -> QK^T)
    s = re.sub(r"\^\^", "^", s)
    # Convert paired ASCII double quotes to full-width Chinese quotes “...” and strip any stray unmatched "
    if '"' in s and re.search(r"[\u4e00-\u9fff]", s):
        s = re.sub(r'"([^"\n]+)"', r"“\1”", s)
        s = s.replace('"', "")
    # Replace ASCII parentheses wrapping Chinese text: (内容) -> （内容）
    s = re.sub(r"\(([^()]*[\u4e00-\u9fff][^()]*)\)", r"（\1）", s)
    # Replace ASCII comma between English word / digit / % / closing paren and Chinese text (leaves EEGNet-8,2 & (A, B) intact)
    s = re.sub(r"(?<=[A-Za-z0-9\)%])\s*,\s*(?=[\u4e00-\u9fff])", "，", s)
    # Replace ASCII comma / semicolon / colon directly after CJK or closing CJK punctuation/quotes
    s = re.sub(r"(?<=[\u4e00-\u9fff\u3001\u3002\uff09\u300b\u201d\u2019\u3011\]])\s*,\s*", "，", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff\u3001\u3002\uff09\u300b\u201d\u2019\u3011\]])\s*;\s*", "；", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff\u3001\u3002\uff09\u300b\u201d\u2019\u3011\]])\s*:\s*", "：", s)
    # Replace ASCII period directly after CJK / closing bracket / quote / percentage (never touches 4.82 or URLs)
    s = re.sub(r"(?<=[\u4e00-\u9fff\uff09\u300b\u201d\u2019\u3011\]%])\.(?!\d)(?![a-z]{2,4}\b)", "。", s)
    # Replace ASCII ? / ! directly after CJK or closing Chinese bracket/quote
    s = re.sub(r"(?<=[\u4e00-\u9fff\uff09\u201d\u2019\u3011])\?", "？", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff\uff09\u201d\u2019\u3011])!", "！", s)
    # Fix duplicated units/years (e.g., 2025年年 -> 2025年, 5s秒 -> 5s), double punct, & accidental double "摘要："
    s = re.sub(r"((?:19|20)\d{2}年)年", r"\1", s)
    s = re.sub(r"(\d+(?:\.\d+)?)s秒", r"\1s", s)
    s = re.sub(r"[：:]。", "。", s)
    s = re.sub(r"[，,]。", "。", s)
    s = re.sub(r"^(?:摘要[：:]\s*)+", "摘要：", s)
    return clean_cjk_punc_spacing(s)


def _clean_llm_output(text: str) -> str:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    s = _CLEAN_PREFIX_RE.sub("", s).strip()
    s = re.sub(r"\s*\n+\s*", "", s).strip()
    return normalize_cjk_punctuation(s)


def compute_hybrid_risk(
    v35_prob: float,
    cliche_per_100chars: float,
    burstiness_cv: float,
    ppl: float | None = None,
    sent_count: int | None = None,
) -> float:
    """Calibrated composite risk in [0, 1] anchored on Proxy + rhythm/smoothness anti-hacking."""
    cliche_pen = min(cliche_per_100chars / 1.2, 1.0)
    # Match release single-sentence rule: 1-sentence paras receive 0 CV penalty instead of false 1.0 penalty
    burst_pen = 0.0 if (sent_count is not None and sent_count < 2) else max(0.0, min(1.0, (0.46 - burstiness_cv) / 0.34))
    # Overly smooth LLM outputs often have very low Qwen0.5B PPL (<40); pure human prose often sits at 55-110
    if ppl is not None and ppl > 0:
        ppl_low_pen = max(0.0, min(1.0, (55.0 - ppl) / 35.0))
        score = 0.62 * v35_prob + 0.16 * burst_pen + 0.12 * cliche_pen + 0.10 * ppl_low_pen
    else:
        score = 0.70 * v35_prob + 0.18 * burst_pen + 0.12 * cliche_pen
    return round(float(score), 4)


@dataclass
class CandidateEval:
    strategy: str
    round_idx: int
    text: str
    v35_prob: float
    composite_risk: float
    bge_sim: float
    nli_entail: float
    nli_contra: float
    copy_src: float
    burstiness_cv: float
    cliche_hits: int
    ppl: float
    curvature_d: float
    rigid_ok: bool
    gate_passed: bool
    gate_reasons: list[str]


class LocalAuxiliaryVerifier:
    """All-local GPU auxiliary checker suite (~3.1 GB VRAM total on RTX 5070 8GB)."""

    def __init__(
        self,
        proxy_dir: Path | str = PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v35_distilled" / "best",
        protected_terms: list[str] | None = None,
        bge_min: float = 0.85,
        nli_entail_min: float = 0.45,
        nli_contra_max: float = 0.25,
        copy_src_max: float = 0.60,
        copy_ext_max: float = 0.16,
        ppl_min: float = 2.5,
        ppl_max: float = 180.0,
        reference_texts: list[str] | None = None,
    ) -> None:
        self.proxy_dir = str(proxy_dir)
        self.protected_terms = protected_terms or []
        self.bge_min = bge_min
        self.nli_entail_min = nli_entail_min
        self.nli_contra_max = nli_contra_max
        self.copy_src_max = copy_src_max
        self.copy_ext_max = copy_ext_max
        self.ppl_min = ppl_min
        self.ppl_max = ppl_max
        self.reference_texts = list(reference_texts or [])

        self.proxy = ProxyDetectorScorer(self.proxy_dir)
        self.bge = BgeSimilarityScorer()
        self.nli = BidirectionalNliScorer()
        self.fluency = FluencyPerplexityScorer("Qwen/Qwen2.5-0.5B")

    def score_proxy(self, texts: list[str]) -> list[float]:
        return self.proxy.predict_ai_probs(texts)

    def evaluate_candidates(
        self,
        source: str,
        candidates: list[tuple[str, int, str]],
    ) -> list[CandidateEval]:
        """Batch-score all candidates for one source paragraph across all 4 dimensions."""
        if not candidates:
            return []
        cand_texts = [c[2] for c in candidates]
        srcs = [source] * len(cand_texts)

        v35_probs = self.proxy.predict_ai_probs(cand_texts)
        bge_sims = self.bge.similarity_batch(srcs, cand_texts)
        nli_res_list = self.nli.score_batch(
            srcs,
            cand_texts,
            entail_min=self.nli_entail_min,
            contra_max=self.nli_contra_max,
        )
        ppls, curvs = self.fluency.score_ppl_and_curvature(cand_texts)

        evals: list[CandidateEval] = []
        for idx, (strat, rnd, text) in enumerate(candidates):
            cl = compute_cliche_stats(text)
            bu = compute_burstiness(text)
            c_src = compute_copy_ratio(text, [source], n=13)
            c_ext = compute_copy_ratio(text, self.reference_texts, n=13) if self.reference_texts else 0.0
            ok, reasons, guard = verify_factual_gate(
                source=source,
                candidate=text,
                bge_sim=bge_sims[idx],
                nli_res=nli_res_list[idx],
                copy_ext_ratio=c_ext,
                copy_src_ratio=c_src,
                ppl=ppls[idx],
                bge_min=self.bge_min,
                copy_ext_max=self.copy_ext_max,
                copy_src_max=self.copy_src_max,
                ppl_min=self.ppl_min,
                ppl_max=self.ppl_max,
                terms=self.protected_terms,
            )
            comp = compute_hybrid_risk(
                v35_prob=v35_probs[idx],
                cliche_per_100chars=cl["cliche_per_100chars"],
                burstiness_cv=bu["burstiness_cv"],
                ppl=ppls[idx],
                sent_count=int(bu["sent_count"]),
            )
            evals.append(
                CandidateEval(
                    strategy=strat,
                    round_idx=rnd,
                    text=text,
                    v35_prob=round(v35_probs[idx], 4),
                    composite_risk=comp,
                    bge_sim=round(bge_sims[idx], 4),
                    nli_entail=nli_res_list[idx].bidirectional_entail,
                    nli_contra=nli_res_list[idx].max_contradiction,
                    copy_src=c_src,
                    burstiness_cv=bu["burstiness_cv"],
                    cliche_hits=int(cl["cliche_hits"]),
                    ppl=ppls[idx],
                    curvature_d=curvs[idx],
                    rigid_ok=guard.passed,
                    gate_passed=ok,
                    gate_reasons=reasons,
                )
            )
        return evals


def _build_diagnostic_feedback(best: CandidateEval) -> str:
    """Turn quantitative verifier outputs into actionable Chinese diagnostic repair cues."""
    issues: list[str] = []
    if best.v35_prob >= 0.30:
        issues.append(f"本地商业对齐检测器仍给出较高AI风险分（{best.v35_prob:.2f}），说明行文模板感与词汇分布仍偏AI")
    if best.burstiness_cv < 0.42:
        issues.append(f"句长过于均匀（变异系数 CV={best.burstiness_cv:.2f}），请刻意插入 8-15 字短断句并拉开长短句差距")
    if best.cliche_hits > 0:
        hits = [p for p in AI_CLICHE_PATTERNS if p in best.text][:4]
        issues.append(f"仍残留AI高频过渡词（{', '.join(hits)}），请彻底删除")
    if best.ppl < 45.0:
        issues.append(f"措辞过于平滑可预测（困惑度 PPL={best.ppl:.1f}），请避免常见套话搭配，改用更具体、略带研究者个人习惯的学术实词")
    if best.copy_src > 0.45:
        issues.append(f"与原段连续13字重合度偏高（{best.copy_src:.2f}），请深度重组句式结构而非局部换近义词")
    if not best.rigid_ok:
        issues.append(f"触发刚性保护告警（{', '.join(r for r in best.gate_reasons if 'rigid' in r)}），必须逐字原样保留全部 ⟦...⟧ 占位符且不得新增数字/缩写")
    if best.bge_sim < 0.85 or best.nli_contra > 0.25:
        issues.append(f"存在轻微语义偏离（BGE={best.bge_sim:.3f}, NLI矛盾={best.nli_contra:.3f}），请紧扣原段核心论证不跑题")
    if not issues:
        issues.append("请进一步打破句式对称性，以更自然平实的学者手写笔法重新组织表达")
    return "；".join(issues)


class HybridDeAigcEngine:
    """Orchestrates DeepSeek API generation + LocalAuxiliaryVerifier Generate-Verify-Refine loop."""

    def __init__(
        self,
        verifier: LocalAuxiliaryVerifier,
        deepseek_client: DeepSeekClient,
        skip_threshold: float = 0.28,
        target_prob: float = 0.25,
        max_rounds: int = 2,
        api_workers: int = 3,
    ) -> None:
        self.verifier = verifier
        self.client = deepseek_client
        self.skip_threshold = float(skip_threshold)
        self.target_prob = float(target_prob)
        self.max_rounds = int(max_rounds)
        self.api_workers = int(api_workers)

    def _call_strategy(
        self,
        masked_src: str,
        prev_ctx: str,
        strategy_name: str,
        instruction: str,
        temperature: float,
        round_idx: int,
    ) -> tuple[str, int, str]:
        ctx_block = f"【上文衔接参考（仅作语境，请勿改写上文）】\n{prev_ctx[-180:]}\n\n" if prev_ctx else ""
        user_prompt = (
            f"{ctx_block}"
            f"{instruction}\n\n"
            f"【待润色段落（请严格保留全部 ⟦...⟧ 占位符）】\n{masked_src}"
        )
        raw = self.client.chat(
            messages=[
                {"role": "system", "content": BASE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            top_p=0.92,
            max_tokens=max(400, int(len(masked_src) * 2.5)),
        )
        return strategy_name, round_idx, _clean_llm_output(raw)

    @staticmethod
    def _pick_best(evals: list[CandidateEval]) -> tuple[CandidateEval | None, str]:
        passed = [e for e in evals if e.gate_passed]
        if passed:
            best = min(passed, key=lambda e: (e.composite_risk, e.v35_prob))
            return best, "gate_passed"
        # Soft fallback: rigid_ok + low contradiction + decent BGE
        soft = [e for e in evals if e.rigid_ok and e.nli_contra <= 0.25 and e.bge_sim >= 0.80]
        if soft:
            best = min(soft, key=lambda e: (e.composite_risk, e.v35_prob))
            return best, "soft_fallback"
        return None, "keep_original"

    def rewrite_paragraph(
        self,
        source: str,
        prev_context: str = "",
        force_rewrite: bool = False,
    ) -> dict[str, Any]:
        orig_prob = self.verifier.score_proxy([source])[0]
        orig_bu = compute_burstiness(source)
        orig_cl = compute_cliche_stats(source)
        orig_ppls, orig_curvs = self.verifier.fluency.score_ppl_and_curvature([source])
        orig_risk = compute_hybrid_risk(
            orig_prob,
            orig_cl["cliche_per_100chars"],
            orig_bu["burstiness_cv"],
            orig_ppls[0],
            sent_count=int(orig_bu["sent_count"]),
        )

        if (not force_rewrite) and orig_prob < self.skip_threshold:
            return {
                "status": "skipped_green",
                "source": source,
                "output": source,
                "orig_v35_prob": orig_prob,
                "final_v35_prob": orig_prob,
                "orig_risk": orig_risk,
                "final_risk": orig_risk,
                "rounds_used": 0,
                "selected_strategy": "keep_green",
                "bge_sim": 1.0,
                "nli_entail": 1.0,
                "nli_contra": 0.0,
                "copy_src": 1.0,
                "rigid_ok": True,
                "gate_passed": True,
                "burstiness_cv": orig_bu["burstiness_cv"],
                "ppl": orig_ppls[0],
            }

        masked_src, mapping = protect_with_placeholders(source, terms=self.verifier.protected_terms)
        all_evals: list[CandidateEval] = []

        # Round 1: Parallel 3-strategy candidate generation
        r1_raw: list[tuple[str, int, str]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.api_workers) as pool:
            futs = [
                pool.submit(self._call_strategy, masked_src, prev_context, name, instr, temp, 1)
                for name, instr, temp in STRATEGY_INSTRUCTIONS
            ]
            for fut in concurrent.futures.as_completed(futs):
                s_name, rnd, m_out = fut.result()
                restored, intact = restore_placeholders(m_out, mapping)
                if intact and not has_cjk_typography_leak(restored, source=source):
                    r1_raw.append((s_name, rnd, restored))

        all_evals.extend(self.verifier.evaluate_candidates(source, r1_raw))
        best, sel_mode = self._pick_best(all_evals)
        rounds_used = 1

        # Round 2: Diagnostic feedback repair if not yet meeting target
        need_r2 = (
            self.max_rounds >= 2
            and (best is None or best.v35_prob >= self.target_prob or sel_mode != "gate_passed")
        )
        if need_r2:
            rounds_used = 2
            ref_cand = best if best is not None else min(all_evals, key=lambda e: e.composite_risk)
            diag_msg = _build_diagnostic_feedback(ref_cand)
            repair_specs = [
                (
                    "diag_repair_deep",
                    f"【定向诊断精修任务】\n上轮改写存在以下具体问题：{diag_msg}\n"
                    "请彻底修正上述问题，完全重塑句法节奏与词汇选择，严格保留全部 ⟦...⟧ 占位符与核心事实。",
                    0.88,
                ),
                (
                    "diag_repair_human",
                    f"【定向诊断精修任务（口语化实证学术风）】\n上轮诊断问题：{diag_msg}\n"
                    "请站在论文作者亲自口述修改的视角重写本段：短句干脆利落、长句承载完整论证，避免任何书面套话，严格保留全部 ⟦...⟧ 占位符。",
                    0.95,
                ),
            ]
            r2_raw: list[tuple[str, int, str]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, self.api_workers)) as pool:
                futs = [
                    pool.submit(self._call_strategy, masked_src, prev_context, name, instr, temp, 2)
                    for name, instr, temp in repair_specs
                ]
                for fut in concurrent.futures.as_completed(futs):
                    s_name, rnd, m_out = fut.result()
                    restored, intact = restore_placeholders(m_out, mapping)
                    if intact and not has_cjk_typography_leak(restored, source=source):
                        r2_raw.append((s_name, rnd, restored))

            all_evals.extend(self.verifier.evaluate_candidates(source, r2_raw))
            best, sel_mode = self._pick_best(all_evals)

        # Only accept rewrite if it strictly improves V3.5 risk (or improves composite risk without raising V3.5)
        if best is not None and (
            best.v35_prob < orig_prob or (best.v35_prob <= orig_prob + 0.02 and best.composite_risk < orig_risk)
        ):
            return {
                "status": sel_mode,
                "source": source,
                "output": best.text,
                "orig_v35_prob": orig_prob,
                "final_v35_prob": best.v35_prob,
                "orig_risk": orig_risk,
                "final_risk": best.composite_risk,
                "rounds_used": rounds_used,
                "selected_strategy": best.strategy,
                "bge_sim": best.bge_sim,
                "nli_entail": best.nli_entail,
                "nli_contra": best.nli_contra,
                "copy_src": best.copy_src,
                "rigid_ok": best.rigid_ok,
                "gate_passed": best.gate_passed,
                "gate_reasons": best.gate_reasons,
                "burstiness_cv": best.burstiness_cv,
                "ppl": best.ppl,
                "candidates_tried": len(all_evals),
            }

        return {
            "status": "kept_original_safer",
            "source": source,
            "output": source,
            "orig_v35_prob": orig_prob,
            "final_v35_prob": orig_prob,
            "orig_risk": orig_risk,
            "final_risk": orig_risk,
            "rounds_used": rounds_used,
            "selected_strategy": "keep_original",
            "bge_sim": 1.0,
            "nli_entail": 1.0,
            "nli_contra": 0.0,
            "copy_src": 1.0,
            "rigid_ok": True,
            "gate_passed": True,
            "gate_reasons": [],
            "burstiness_cv": orig_bu["burstiness_cv"],
            "ppl": orig_ppls[0],
            "candidates_tried": len(all_evals),
        }
