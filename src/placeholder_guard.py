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
_ORDINAL_PATTERN = r"[（(]\s*[1-9]\d?\s*[)）]"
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
    source_tokens: list[str] = field(default_factory=list)
    candidate_tokens: list[str] = field(default_factory=list)


def _normalize_token(kind: str, raw: str) -> str:
    s = raw.strip()
    if kind == "EQ":
        return re.sub(r"\s+", "", s)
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
            continue
        norm_val = _normalize_token(kind, m.group(0))
        if kind.startswith("CITE"):
            canonical_kind = "CITE"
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


def check_rigid_tokens(
    source: str,
    candidate: str,
    terms: Iterable[str] | None = None,
    forbid_hallucinated: bool = True,
) -> GuardResult:
    """Bidirectional verification: zero missing tokens AND zero hallucinated new numbers/citations."""
    src_toks = extract_rigid_tokens(source, terms=terms)
    cand_toks = extract_rigid_tokens(candidate, terms=terms)

    src_set = {t.norm for t in src_toks}
    cand_set = {t.norm for t in cand_toks}

    missing = sorted(src_set - cand_set)
    hallucinated = sorted(cand_set - src_set) if forbid_hallucinated else []

    passed = (len(missing) == 0) and (len(hallucinated) == 0)
    return GuardResult(
        passed=passed,
        missing=missing,
        hallucinated=hallucinated,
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


def restore_placeholders(masked_text: str, mapping: dict[str, str]) -> tuple[str, bool]:
    """Restore placeholders and verify all placeholders survived intact without fabrication."""
    if not mapping:
        extra = re.findall(r"⟦[A-Z]+_\d+⟧", masked_text)
        return masked_text, len(extra) == 0

    restored = masked_text
    intact = True
    for ph, raw in mapping.items():
        if ph not in restored:
            intact = False
        restored = restored.replace(ph, raw)

    leftover = re.findall(r"⟦[A-Z]+_\d+⟧", restored)
    if leftover:
        intact = False
    return restored, intact


def align_placeholders_pair(
    source: str,
    target: str,
    terms: Iterable[str] | None = None,
) -> tuple[str, str, dict[str, str], bool]:
    """Mask both source and target into shared normalized placeholders `⟦KIND_i⟧`.

    Returns `(masked_source, masked_target, ph_to_raw_mapping, ok)`.
    If `target` drops any rigid token from `source` or invents a new rigid token, returns `ok=False`.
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
