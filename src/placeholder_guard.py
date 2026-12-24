"""Bidirectional rigid-token & placeholder protection engine for academic Chinese text.

Fixes all shortcomings of the original regex check:
- Non-overlapping span scanner: `[12]` is NEVER split into `[12]` and `12`.
- Handles fullwidth/halfwidth brackets (`［12］`), dash ranges (`[1–3]`, `[1-3]`), superscripts (`¹²³`),
  and author-year citations (`(Zhang et al., 2024)`, `（张三等，2023）`).
- Normalizes internal spaces & units (`87.4 %` == `87.4%`, `450 °C` == `450℃`).
- Protects LaTeX/inline equations, statistical metrics (`p < 0.001`, `R² = 0.96`), tolerances (`12.5 ± 0.3`),
  years (`2022年`), and custom domain terminology lists.
- Performs BIDIRECTIONAL verification: catches both dropped tokens AND hallucinated new numbers/citations.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

# Ordered by priority: highest precedence first so overlapping spans are never split.
_EQ_PATTERN = r"\$\$[\s\S]+?\$\$|\$[^$\n]+?\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)"
_CITE_BRACKET_PATTERN = r"[\[\［]\s*\d+(?:\s*[-–—~～,，、]\s*\d+)*\s*[\]\］]"
_CITE_SUPERSCRIPT_PATTERN = r"[¹²³⁴⁵⁶⁷⁸⁹⁰]+(?:\s*[-–—,]\s*[¹²³⁴⁵⁶⁷⁸⁹⁰]+)*"
_CITE_AUTHOR_YEAR_PATTERN = (
    r"[（(]\s*[A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\s.&·\-]{1,40}"
    r"[,，]\s*(?:19|20)\d{2}[a-z]?"
    r"(?:\s*[;；]\s*[A-Za-z\u4e00-\u9fff][A-Za-z\u4e00-\u9fff\s.&·\-]{1,40}[,，]\s*(?:19|20)\d{2}[a-z]?)*"
    r"\s*[)）]"
)
_EQ_REF_PATTERN = r"(?:公式|方程|等式|定理|引理|式)\s*[（(]\s*\d+(?:\.\d+)?\s*[)）]"
_ORDINAL_PATTERN = r"[（(]\s*[1-9]\d?\s*[)）]"
_EQ_REF_CONTEXT_RE = re.compile(r"(?:公式|方程|等式|定理|引理|式)\s*[（(]\s*\d+(?:\.\d+)?\s*[)）](?:\s*[和与及、,，]\s*[（(]\s*\d+(?:\.\d+)?\s*[)）])*\s*[和与及、,，]\s*$")
_STAT_PATTERN = (
    r"(?:95%|99%)\s*(?:CI|置信区间)\s*[:：]?\s*[\[\(（]?\s*-?\d+(?:\.\d+)?\s*[,，~～\-–]\s*-?\d+(?:\.\d+)?\s*[\]\)）]?"
    r"|(?<![A-Za-z0-9_])(?:[pPrRtFzZF]|R\^?2|R²|χ²|chi2|AUC|F1)\s*[=<>≤≥≈]\s*-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
)

_TOLERANCE_NUM_PATTERN = (
    r"-?\d+(?:,\d{3})*(?:\.\d+)?\s*[±]\s*\d+(?:\.\d+)?"
    r"(?:\s*(?:%|‰|℃|°C|°F|mg/L|mmol/L|μmol/L|kg|g|mg|μg|km|cm|mm|μm|nm|mL|L|ms|s|min|h|Hz|kHz|MHz|GHz|MPa|kPa|Pa|eV|V|mV|A|mA|W|kW|J|kJ|mol))?"
)
_YEAR_PATTERN = r"(?:19|20)\d{2}\s*年(?:\s*(?:1[0-2]|0?[1-9])\s*月)?"
_SCI_OR_RATIO_PATTERN = r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+|\s*×\s*10\^?-?\d+)|\d+(?:\.\d+)?\s*[:：]\s*\d+(?:\.\d+)?"
# Atomic protection for alphanumeric model/version/tech IDs containing digits (e.g. GPT-3, o1, R1,
# DeepSeek-R1, Qwen3-4B, Llama-3.1-8B, EEGNet-8,2, FP16, H100) so "-3" or "1" is NEVER split off as a number.
_TECH_ID_PATTERN = (
    r"(?<![A-Za-z0-9_])"
    r"(?:"
    r"[A-Za-z][A-Za-z0-9]*\d[A-Za-z0-9.]*(?:-[A-Za-z0-9]+(?:[.,]\d+)*)+"
    r"|[A-Za-z]+(?:-[A-Za-z]+)*-(?=[A-Za-z0-9]*\d)[A-Za-z0-9]+(?:[.,]\d+)*(?:-[A-Za-z0-9]+(?:[.,]\d+)*)*"
    r"|[A-Za-z]{1,12}\d+(?:\.\d+)?[A-Za-z0-9]*"
    r")"
    r"(?![A-Za-z0-9_])"
)
_UNIT_OR_GENERAL_NUM_PATTERN = (
    r"-?\d+(?:,\d{3})*(?:\.\d+)?"
    r"(?:\s*(?:%|‰|℃|°C|°F|mg/L|mmol/L|μmol/L|kg|g|mg|μg|km|cm|mm|μm|nm|mL|L|ms|s|min|h|Hz|kHz|MHz|GHz|GB|MB|TB|MPa|kPa|Pa|eV|V|mV|A|mA|W|kW|J|kJ|mol"
    r"|[多余近约]?\s*(?:万亿元|万亿|亿元|万元|万亩|万吨|万斤|万户|万人|万名|万件|万台|万套|万个|亿|万)|元/亩|元/斤|元/公斤|元/吨))?"
)

_COMBINED_SCANNER = re.compile(
    "|".join(
        [
            f"(?P<EQ>{_EQ_PATTERN})",
            f"(?P<EQ_REF>{_EQ_REF_PATTERN})",
            f"(?P<CITE_BRK>{_CITE_BRACKET_PATTERN})",
            f"(?P<CITE_SUP>{_CITE_SUPERSCRIPT_PATTERN})",
            f"(?P<CITE_AY>{_CITE_AUTHOR_YEAR_PATTERN})",
            f"(?P<STAT>{_STAT_PATTERN})",
            f"(?P<ORDINAL>{_ORDINAL_PATTERN})",
            f"(?P<TOL>{_TOLERANCE_NUM_PATTERN})",
            f"(?P<YEAR>{_YEAR_PATTERN})",
            f"(?P<SCI>{_SCI_OR_RATIO_PATTERN})",
            f"(?P<TECH_ID>{_TECH_ID_PATTERN})",
            f"(?P<NUM>{_UNIT_OR_GENERAL_NUM_PATTERN})",
        ]
    )
)

_SUPERSCRIPT_TRANS = str.maketrans("¹²³⁴⁵⁶⁷⁸⁹⁰—–～，、", "1234567890---,,")


@dataclass
class ExtractedToken:
    kind: str  # EQ, CITE, STAT, NUM, YEAR, TERM
    raw: str
    norm: str
    start: int
    end: int


@dataclass
class GuardResult:
    passed: bool
    missing: list[str] = field(default_factory=list)
    hallucinated: list[str] = field(default_factory=list)
    binding_mismatches: list[str] = field(default_factory=list)
    source_tokens: list[str] = field(default_factory=list)
    candidate_tokens: list[str] = field(default_factory=list)


def _normalize_token(kind: str, raw: str) -> str:
    s = raw.strip()
    if kind == "EQ":
        return re.sub(r"\s+", "", s)
    if kind == "EQ_REF":
        m_num = re.search(r"[（(]\s*(\d+(?:\.\d+)?)\s*[)）]", s)
        return f"({m_num.group(1)})" if m_num else re.sub(r"\s+", "", s)
    if kind in ("CITE_BRK", "CITE_SUP", "CITE_AY"):
        if kind == "CITE_SUP":
            s = f"[{s.translate(_SUPERSCRIPT_TRANS)}]"
        else:
            s = s.replace("［", "[").replace("］", "]").replace("（", "(").replace("）", ")")
            s = s.replace("–", "-").replace("—", "-").replace("～", "~").replace("，", ",").replace("、", ",")
            s = re.sub(r"\s+", "", s)
        return s
    if kind == "STAT":
        s = s.replace("²", "^2").replace("（", "(").replace("）", ")").replace("［", "[").replace("］", "]").replace("，", ",")
        s = re.sub(r"\s+", "", s)
        # Normalize P<0.01 vs p<0.01
        if s[:1] in ("P", "p") and len(s) > 1 and s[1] in "=<>≤≥≈":
            s = "p" + s[1:]
        return s
    if kind in ("TOL", "YEAR", "SCI", "NUM"):
        s = s.replace("°C", "℃").replace("°F", "℉").replace("：", ":").replace(",", "")
        s = re.sub(r"\s+", "", s)
        return s
    return s


def extract_rigid_tokens(
    text: str,
    terms: Iterable[str] | None = None,
    ignore_ordinals: bool = True,
) -> list[ExtractedToken]:
    """Extract non-overlapping normalized rigid tokens from text.

    Resolves overlaps between explicit `terms` and structural patterns via longest-span-first
    (with `TERM` winning exact ties), so `GPT-3` / `ResNet-50` / `GPT-4o` are protected atomically
    as `ID:...` even when `GPT` / `ResNet` appear in `terms`, while `CoMo/Al2O3` stays `TERM:CoMo/Al2O3`.
    """
    candidates: list[tuple[int, int, int, ExtractedToken]] = []

    # 1. Collect explicit domain term spans (ASCII word-boundary aware)
    if terms:
        sorted_terms = sorted({t.strip() for t in terms if t and t.strip()}, key=len, reverse=True)
        if sorted_terms:
            parts: list[str] = []
            for t in sorted_terms:
                esc = re.escape(t)
                pre = r"(?<![A-Za-z0-9])" if t[0].isascii() and t[0].isalnum() else ""
                suf = r"(?![A-Za-z0-9])" if t[-1].isascii() and t[-1].isalnum() else ""
                parts.append(f"{pre}{esc}{suf}")
            term_re = re.compile("|".join(parts))
            for m in term_re.finditer(text):
                st, ed = m.span()
                tok = ExtractedToken(kind="TERM", raw=m.group(0), norm=f"TERM:{m.group(0)}", start=st, end=ed)
                candidates.append((-(ed - st), 0, st, tok))

    # 2. Collect structural mathematical/citation/model-ID/numeric spans
    for m in _COMBINED_SCANNER.finditer(text):
        st, ed = m.span()
        kind = m.lastgroup or "NUM"
        if kind == "ORDINAL" and ignore_ordinals:
            # Protect chained equation/formula numbers such as "公式(1)和(2)" instead of ignoring "(2)" as an ordinal!
            prefix_ctx = text[max(0, st - 28) : st]
            if _EQ_REF_CONTEXT_RE.search(prefix_ctx):
                kind = "EQ_REF"
            else:
                continue
        norm_val = _normalize_token(kind, m.group(0))
        if kind.startswith("CITE"):
            canonical_kind = "CITE"
        elif kind == "EQ_REF":
            canonical_kind = "EQ"
        elif kind in ("TOL", "SCI", "NUM"):
            canonical_kind = "NUM"
        elif kind == "TECH_ID":
            canonical_kind = "ID"
        else:
            canonical_kind = kind
        tok = ExtractedToken(
            kind=canonical_kind,
            raw=m.group(0),
            norm=f"{canonical_kind}:{norm_val}",
            start=st,
            end=ed,
        )
        candidates.append((-(ed - st), 1, st, tok))

    # 3. Greedy non-overlapping selection: longest span first, TERM preferred on exact ties
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    tokens: list[ExtractedToken] = []
    occupied: list[tuple[int, int]] = []
    for _, _, _, tok in candidates:
        st, ed = tok.start, tok.end
        if any(not (ed <= ost or st >= oed) for ost, oed in occupied):
            continue
        occupied.append((st, ed))
        tokens.append(tok)

    tokens.sort(key=lambda t: t.start)
    return tokens


def count_numeric_rigid_tokens(text: str, terms: Iterable[str] | None = None) -> int:
    """Count non-citation numeric/statistical/year/equation rigid tokens that need entity-binding protection."""
    toks = extract_rigid_tokens(text, terms=terms)
    return sum(1 for t in toks if t.kind in ("NUM", "STAT", "YEAR", "EQ"))


def _is_cite_placeholder(placeholder: str) -> bool:
    return bool(re.match(r"^⟦(?:P\d+_)?CITE_\d+⟧$", placeholder))


_BIND_CLAUSE_RE = re.compile(r"[^，,。；;！？!?\n]+")
_BIND_STOPWORDS = set("的了和与及或为是在对从向将把被达到约近逾仅至而但且中上下来去有呈")
_BIND_ASCII_ID_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,16}|(?:19|20)\d{2}年")


def _extract_local_anchor_features(
    text: str,
    tok: ExtractedToken,
    all_toks: list[ExtractedToken],
    *,
    max_left_chars: int = 24,
    include_years: bool = False,
) -> tuple[set[str], set[str]]:
    """Extract (entity_bigrams, high_weight_identifiers) from the clause immediately preceding `tok`."""
    # Locate the clause containing tok.start
    c_start = 0
    for m in _BIND_CLAUSE_RE.finditer(text):
        if m.start() <= tok.start <= m.end():
            c_start = m.start()
            break

    # Stop after any preceding token of the same category inside the same clause so neighboring pairs stay distinct
    left_bound = max(c_start, tok.start - max_left_chars)
    for other in all_toks:
        if other.end <= tok.start and other.end > left_bound:
            if tok.kind == "CITE" and other.kind == "CITE":
                left_bound = other.end
            elif tok.kind != "CITE" and other.kind in ("NUM", "STAT", "EQ"):
                left_bound = other.end
            elif tok.kind == "YEAR" and other.kind == "YEAR":
                left_bound = other.end

    left_raw = text[left_bound : tok.start].strip()
    if not left_raw and tok.start > c_start:
        left_raw = text[max(c_start, tok.start - max_left_chars) : tok.start].strip()

    # High-weight exact identifiers: ASCII group/model labels (e.g. A, B, GroupA, GPT-4) and years (when binding NUM)
    ids: set[str] = set()
    for m in _BIND_ASCII_ID_RE.finditer(left_raw):
        val = m.group(0).strip().lower()
        if not include_years and val.endswith("年"):
            continue
        ids.add(val)

    # Clean CJK/alphanumeric text into character bigrams (removing generic connector particles)
    clean_chars = [
        ch
        for ch in re.sub(r"[\s\[\]\(\)（）【】《》“”\"'：:、·—–\-]+", "", left_raw)
        if ch not in _BIND_STOPWORDS
    ]
    clean_str = "".join(clean_chars)
    bigrams = {clean_str[i : i + 2] for i in range(len(clean_str) - 1)} if len(clean_str) >= 2 else set()
    return bigrams, ids


def _anchor_similarity(a: tuple[set[str], set[str]], b: tuple[set[str], set[str]]) -> float:
    bg_a, id_a = a
    bg_b, id_b = b
    return float(len(bg_a & bg_b)) + 3.0 * float(len(id_a & id_b))


def _detect_token_binding_swaps(
    source: str,
    candidate: str,
    src_toks: list[ExtractedToken],
    cand_toks: list[ExtractedToken],
) -> list[str]:
    """Deterministic heuristic guard catching swapped entity-number pairs and swapped citations (R-03).

    Allows valid clause reordering (where entity & bound value move together) and valid paraphrases,
    while catching direct cross-assignment swaps such as:
    - `实验组A为50%，对照组B为30%` -> `实验组A为30%，对照组B为50%`
    - `方法A有效[1]，方法B较差[2]` -> `方法A有效[2]，方法B较差[1]`
    """
    mismatches: list[str] = []

    def _scan_group(kind_filter: set[str], label: str, include_years: bool) -> None:
        s_group = [t for t in src_toks if t.kind in kind_filter]
        c_group = [t for t in cand_toks if t.kind in kind_filter]
        s_counts = Counter(t.norm for t in s_group)
        c_counts = Counter(t.norm for t in c_group)
        # Focus on uniquely occurring tokens present in both source and candidate
        unique_norms = [norm for norm, cnt in s_counts.items() if cnt == 1 and c_counts.get(norm) == 1]
        if len(unique_norms) < 2:
            return
        s_by_norm = {t.norm: t for t in s_group if t.norm in unique_norms}
        c_by_norm = {t.norm: t for t in c_group if t.norm in unique_norms}
        s_feats = {
            n: _extract_local_anchor_features(source, s_by_norm[n], src_toks, include_years=include_years)
            for n in unique_norms
        }
        c_feats = {
            n: _extract_local_anchor_features(candidate, c_by_norm[n], cand_toks, include_years=include_years)
            for n in unique_norms
        }
        for i in range(len(unique_norms)):
            n1 = unique_norms[i]
            a1 = s_feats[n1]
            if not a1[0] and not a1[1]:
                continue
            for j in range(i + 1, len(unique_norms)):
                n2 = unique_norms[j]
                a2 = s_feats[n2]
                if not a2[0] and not a2[1]:
                    continue
                if a1 == a2:
                    continue
                same_1 = _anchor_similarity(a1, c_feats[n1])
                same_2 = _anchor_similarity(a2, c_feats[n2])
                cross_12 = _anchor_similarity(a1, c_feats[n2])
                cross_21 = _anchor_similarity(a2, c_feats[n1])
                same_score = same_1 + same_2
                swap_score = cross_12 + cross_21
                if swap_score >= 2.0 and swap_score > same_score + 0.5 and cross_12 > same_1 and cross_21 > same_2:
                    mismatches.append(f"{label}:{n1}<->{n2}")

    _scan_group({"NUM", "STAT"}, "number_binding_swap", include_years=True)
    _scan_group({"CITE"}, "citation_binding_swap", include_years=False)
    return mismatches


def check_rigid_tokens(
    source: str,
    candidate: str,
    terms: Iterable[str] | None = None,
    forbid_hallucinated: bool = True,
    allow_dup_cite_consolidation: bool = True,
    strict_multiset: bool = True,
    check_binding: bool = True,
) -> GuardResult:
    """Bidirectional verification: multiset-exact non-citation tokens, citation safety, and deterministic swap detection.

    - Non-citation rigid tokens (NUM, STAT, YEAR, EQ, ID, TERM) require exact multiset equality (`Counter`)
      when `strict_multiset=True` (default), catching dropped duplicate numbers (e.g. two `50%` collapsed to one)
      as well as missing/invented tokens.
    - Citations (CITE) require every unique source citation to survive (>= 1) and never exceed source count
      when `allow_dup_cite_consolidation=True` (explicit policy: repeated identical `[1]...[1]` in merged parallel
      sentences may consolidate into a single `[1]`; set `allow_dup_cite_consolidation=False` for strict multiset).
    - Deterministic entity–number & citation swap guard (`check_binding=True`) catches swapped pairs such as
      `实验组A...50%，对照组B...30%` -> `实验组A...30%，对照组B...50%` or swapped `[1]`/`[2]` even in offline `local` mode.
      Note: heavily paraphrased entity swaps remain subject to LLM strict fact-critic audit when enabled.
    """
    src_toks = extract_rigid_tokens(source, terms=terms)
    cand_toks = extract_rigid_tokens(candidate, terms=terms)

    src_non_cite = Counter(t.norm for t in src_toks if t.kind != "CITE")
    cand_non_cite = Counter(t.norm for t in cand_toks if t.kind != "CITE")

    if strict_multiset:
        missing: list[str] = [
            tok for tok, cnt in sorted((src_non_cite - cand_non_cite).items()) for _ in range(cnt)
        ]
        hallucinated: list[str] = (
            [tok for tok, cnt in sorted((cand_non_cite - src_non_cite).items()) for _ in range(cnt)]
            if forbid_hallucinated
            else []
        )
    else:
        missing = sorted(set(src_non_cite.keys()) - set(cand_non_cite.keys()))
        hallucinated = sorted(set(cand_non_cite.keys()) - set(src_non_cite.keys())) if forbid_hallucinated else []

    src_cites = Counter(t.norm for t in src_toks if t.kind == "CITE")
    cand_cites = Counter(t.norm for t in cand_toks if t.kind == "CITE")
    if allow_dup_cite_consolidation:
        for tok in sorted(src_cites.keys()):
            if cand_cites[tok] == 0:
                missing.append(tok)
        if forbid_hallucinated:
            for tok, cnt in sorted(cand_cites.items()):
                extra = cnt - src_cites.get(tok, 0)
                if extra > 0:
                    hallucinated.extend([tok] * extra)
    else:
        missing.extend(tok for tok, cnt in sorted((src_cites - cand_cites).items()) for _ in range(cnt))
        if forbid_hallucinated:
            hallucinated.extend(tok for tok, cnt in sorted((cand_cites - src_cites).items()) for _ in range(cnt))

    binding_mismatches = (
        _detect_token_binding_swaps(source, candidate, src_toks, cand_toks)
        if check_binding and len(missing) == 0 and len(hallucinated) == 0
        else []
    )
    passed = (len(missing) == 0) and (len(hallucinated) == 0) and (len(binding_mismatches) == 0)
    return GuardResult(
        passed=passed,
        missing=missing,
        hallucinated=hallucinated,
        binding_mismatches=binding_mismatches,
        source_tokens=[t.norm for t in src_toks],
        candidate_tokens=[t.norm for t in cand_toks],
    )


def protect_with_placeholders(
    text: str,
    terms: Iterable[str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Replace rigid spans with deterministic placeholders `⟦KIND_i⟧` before rewriting."""
    tokens = extract_rigid_tokens(text, terms=terms)
    if not tokens:
        return text, {}

    out_parts: list[str] = []
    mapping: dict[str, str] = {}
    last = 0
    for idx, tok in enumerate(tokens):
        placeholder = f"⟦{tok.kind}_{idx}⟧"
        out_parts.append(text[last : tok.start])
        out_parts.append(placeholder)
        mapping[placeholder] = tok.raw
        last = tok.end
    out_parts.append(text[last:])
    return "".join(out_parts), mapping


def restore_placeholders(
    masked_text: str,
    mapping: dict[str, str],
    allow_dup_cite_consolidation: bool = True,
) -> tuple[str, bool]:
    """Restore placeholders and verify non-citation multiplicity, unique citations, and zero residual placeholders."""
    _ph_re = r"⟦[A-Za-z0-9_]+⟧"
    if not mapping:
        extra = re.findall(_ph_re, masked_text)
        return masked_text, len(extra) == 0

    # Group normalized citation values so duplicate identical `[1]` placeholders can consolidate cleanly
    cite_norm_present: set[str] = set()
    if allow_dup_cite_consolidation:
        for ph, raw in mapping.items():
            if _is_cite_placeholder(ph) and ph in masked_text:
                cite_norm_present.add(_normalize_token("CITE_BRK", raw))

    restored = masked_text
    intact = True
    for ph, raw in mapping.items():
        cnt = masked_text.count(ph)
        if _is_cite_placeholder(ph) and allow_dup_cite_consolidation:
            if cnt == 0:
                if _normalize_token("CITE_BRK", raw) not in cite_norm_present:
                    intact = False
            elif cnt > 1:
                intact = False
        else:
            if cnt != 1:
                intact = False
        restored = restored.replace(ph, raw)

    leftover = re.findall(_ph_re, restored)
    if leftover or "⟦" in restored or "⟧" in restored:
        intact = False
    return restored, intact


def align_placeholders_pair(
    source: str,
    target: str,
    terms: Iterable[str] | None = None,
) -> tuple[str, str, dict[str, str], bool]:
    """Mask both source and target into shared normalized placeholders `⟦KIND_i⟧`.

    Returns `(masked_source, masked_target, ph_to_raw_mapping, ok)`.
    Uses normalized unique-token equivalence so repeated mentions (e.g. `450 ℃` mentioned twice)
    map to a shared placeholder across SFT/DPO training pairs.
    """
    src_toks = extract_rigid_tokens(source, terms=terms)
    tgt_toks = extract_rigid_tokens(target, terms=terms)

    src_norms = {t.norm for t in src_toks}
    tgt_norms = {t.norm for t in tgt_toks}
    if src_norms != tgt_norms:
        return "", "", {}, False

    if not src_toks:
        return source, target, {}, True

    norm_to_ph: dict[str, str] = {}
    ph_to_raw: dict[str, str] = {}
    for tok in src_toks:
        if tok.norm not in norm_to_ph:
            ph = f"⟦{tok.kind}_{len(norm_to_ph)}⟧"
            norm_to_ph[tok.norm] = ph
            ph_to_raw[ph] = tok.raw

    def _apply_mask(txt: str, toks: list[ExtractedToken]) -> str:
        parts: list[str] = []
        last = 0
        for tok in toks:
            parts.append(txt[last : tok.start])
            parts.append(norm_to_ph[tok.norm])
            last = tok.end
        parts.append(txt[last:])
        return "".join(parts)

    return _apply_mask(source, src_toks), _apply_mask(target, tgt_toks), ph_to_raw, True
