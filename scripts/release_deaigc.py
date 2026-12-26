"""Release v1.0 (V5 Kernel) Production `.docx` De-AIGC CLI — Cascade De-Fingerprinting + Multi-Paragraph Block Rewriting.

Supports:
- Presets (`--mode`): `conservative` | `balanced` | `deep` (default: `deep`)
- Engines (`--engine`): `cascade` (DeepSeek Block Structure -> Local Qwen3-4B V5 De-Fingerprinting -> V5 Verifier) |
                        `local` (100% offline zero-API-cost) | `api` (DeepSeek + V5 Verifier)
- Anti-Reward-Hacking Guarantees:
  * 100% `normalize_cjk_punctuation()` pre-scoring (zero ASCII punctuation cheating!)
  * 100% `PlaceholderGuard` rigid preservation (formulas, citations, numbers, units, acronyms)
  * Joint Single-Paragraph + 2-Paragraph Context-Window V5 risk optimization (targets `is_merge=True` whole-doc detection!)
  * VIP high-weight rhetorical section routing (`摘要`, `方法/机制`, `结论/总结/展望`)
- Deliverables:
  * Format-preserving `.docx` (preserves styles, headings, cover, tables, OMML equations, references)
  * Self-contained static HTML Side-by-Side Diff & QA Review Report (`*_diff_report.html`)
  * Machine-readable JSON & Markdown QA summary
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import difflib
import hashlib
import html as _html
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import (
    BASE_SYSTEM_PROMPT,
    CandidateEval,
    LocalAuxiliaryVerifier,
    _build_diagnostic_feedback,
    _clean_llm_output,
    has_cjk_typography_leak,
    has_hallucinated_english_tokens,
    has_runon_comma_splice,
    has_spurious_cjk_punc_space,
    has_word_stutter_or_broken_syntax,
    normalize_cjk_punctuation,
)
from src.deepseek_client import DeepSeekClient
from src.fact_guard import (
    FactAuditResult,
    audit_candidate_fidelity,
    run_deterministic_fact_guards,
)
from src.local_llm_backend import LocalV5Generator, resolve_local_backend
from src.metrics import ProxyDetectorScorer, compute_burstiness, compute_cliche_stats, compute_copy_ratio
from src.placeholder_guard import (
    check_rigid_tokens,
    count_numeric_rigid_tokens,
    protect_with_placeholders,
    restore_placeholders,
)

PIPELINE_GATE_VERSION = "v6.7.1-en-v2-cjkspace-v2-nlicov-hrrescue-nlitier-localfc-eqref-stutter-v3-cotfg-bilingualexp-statsig-v2-2stagefg-syntaxrep-v2"
# Fail-closed governance (HOLD_DEFAULT_V5): production defaults stay on V5 Clean until a single-run artifact passes ALL Gate 1-8.
DEFAULT_PROXY_REL = "checkpoints/vip_proxy_qwen05b_v5_clean/best"
EXPERIMENTAL_PROXY_REL = "checkpoints/vip_proxy_qwen05b_v6/best"
DEFAULT_LORA_REL = "checkpoints/dpo_qwen3_4b_v5_clean/final_lora"
EXPERIMENTAL_LORA_REL = "checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora"


def resolve_default_proxy_rel(requested: str = "", project_root: Path = PROJECT_ROOT) -> str:
    """Resolve proxy checkpoint relative path: explicit arg -> production default V5 Clean."""
    req = (requested or "").strip()
    if req:
        return req
    _ = project_root
    return DEFAULT_PROXY_REL


def resolve_default_lora_rel(requested: str = "", project_root: Path = PROJECT_ROOT) -> str:
    """Resolve local LoRA checkpoint relative path: explicit arg -> production default V5 Clean."""
    req = (requested or "").strip()
    if req:
        return req
    _ = project_root
    return DEFAULT_LORA_REL
_PIPELINE_FINGERPRINT_FILES = (
    "scripts/release_deaigc.py",
    "src/auto_deaigc_engine.py",
    "src/placeholder_guard.py",
    "src/fact_guard.py",
    "src/local_llm_backend.py",
    "src/metrics.py",
)

PHASE4B_HIGH_RISK_RESIDUAL_PROB = 0.35
PHASE4B_HIGH_RISK_RESIDUAL_MAX_PER_DOC = 5


def effective_nli_contra_max(
    orig_ai_prob: float,
    cfg_nli_max: float = 0.25,
    *,
    use_llm_fact_critic: bool = False,
) -> float:
    """Risk-stratified NLI contradiction ceiling under covering-span NLI (v6.4.1).

    Prevents low-risk paragraphs from accepting high-contradiction rewrites (e.g. 0.15-0.25)
    while preserving full rewriting headroom on high-AI paragraphs.
    """
    p = float(orig_ai_prob)
    if p < 0.35:
        tier_cap = 0.06
    elif p < 0.65:
        tier_cap = 0.10
    else:
        tier_cap = 0.20 if use_llm_fact_critic else 0.14
    return round(min(float(cfg_nli_max), tier_cap), 4)


def compute_nli_risk_penalty(nli_contra: float) -> float:
    """Smooth tie-breaking penalty in joint-risk ranking so low-NLI candidates beat near-cap outliers."""
    c = max(0.0, float(nli_contra))
    if c <= 0.02:
        return 0.0
    return round(min(0.25, (c - 0.02) * 0.8), 4)


def select_capped_high_risk_residual_indices(
    results: list[dict[str, Any]],
    already_queued: set[int],
    *,
    prob_min: float = PHASE4B_HIGH_RISK_RESIDUAL_PROB,
    max_per_doc: int = PHASE4B_HIGH_RISK_RESIDUAL_MAX_PER_DOC,
) -> list[int]:
    """Select up to `max_per_doc` highest-residual high-risk paragraphs for capped Phase-4b local rescue."""
    cands: list[tuple[float, int]] = []
    for rec in results:
        idx = int(rec.get("body_idx", -1))
        if idx < 0 or idx in already_queued:
            continue
        if not bool(rec.get("high_risk_para", False)):
            continue
        if rec.get("selected_strategy") == "keep_original" or rec.get("status") == "reverted_for_fact_safety":
            continue
        fp = float(rec.get("final_v5_prob", 0.0) or 0.0)
        if fp >= prob_min:
            cands.append((fp, idx))
    cands.sort(key=lambda t: (-t[0], t[1]))
    return [idx for _, idx in cands[: max(0, int(max_per_doc))]]


def compute_pipeline_code_sha256() -> str:
    """Full SHA-256 fingerprint over core inference & gating source files for fair benchmark attribution."""
    h = hashlib.sha256()
    for rel in _PIPELINE_FINGERPRINT_FILES:
        fp = PROJECT_ROOT / rel
        h.update(rel.encode("utf-8") + b"\n")
        if fp.is_file():
            h.update(fp.read_bytes())
        h.update(b"\n")
    return h.hexdigest()


def _normalize_repo_rel(raw_path: str | Path | None) -> str:
    if not raw_path:
        return ""
    s = str(raw_path).strip()
    if not s:
        return ""
    p = Path(s)
    if p.is_absolute():
        try:
            return p.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            return p.name
    return s.replace("\\", "/")


def _is_v5_washed_strategy(strategy: str) -> bool:
    return strategy.startswith(("cascade_", "local_v5_", "fact_repair_v5_", "rescue_v5_", "wash_r2_v5_", "zhuque_r"))


def _restore_abstract_prefix(src_txt: str, out_txt: str) -> str:
    """Restore leading '摘要：' prefix and missing trailing '。' if present in source and dropped during rewrite."""
    res = out_txt
    for pref in ("摘要：", "摘要:", "摘 要："):
        if src_txt.startswith(pref) and not res.startswith(("摘要", "摘 要")):
            res = pref + res.lstrip("：: ")
            break
    s_src = (src_txt or "").rstrip()
    s_out = (res or "").rstrip()
    if s_src.endswith("。") and s_out and s_out[-1] not in "。！？!?；;：:”\"）)":
        res = s_out + "。"
    return res


def _parse_block_slots(raw_out: str, expected_count: int) -> dict[int, str]:
    """Parse `<<<P1>>>...<<<Pk>>>` (or 0-based `<<<P0>>>`) multi-paragraph LLM output into 1-based slot map."""
    if not raw_out or expected_count <= 0:
        return {}
    # Support both 1-based (<<<P1>>>..<<<Pk>>>) and 0-based (<<<P0>>>..<<<P{k-1}>>>) markers cleanly
    markers = list(re.finditer(r"<<<P(\d+)>>>", raw_out))
    if not markers:
        return {}
    indices = [int(m.group(1)) for m in markers]
    zero_based = (0 in indices) and (expected_count not in indices)
    parsed: dict[int, str] = {}
    for pos, m in enumerate(markers):
        raw_idx = int(m.group(1))
        slot = raw_idx + 1 if zero_based else raw_idx
        if not (1 <= slot <= expected_count):
            continue
        start = m.end()
        end = markers[pos + 1].start() if pos + 1 < len(markers) else len(raw_out)
        seg = _clean_llm_output(raw_out[start:end])
        if seg and slot not in parsed:
            parsed[slot] = seg
    return parsed


_HARD_PROTECTED_XML_TAGS = {
    "oMath",
    "oMathPara",
    "drawing",
    "pict",
    "imagedata",
    "object",
    # P1-4: strictly protect footnotes, endnotes, comments, simple fields, tracked changes, hyperlinks & SDTs
    "footnoteReference",
    "endnoteReference",
    "commentReference",
    "commentRangeStart",
    "commentRangeEnd",
    "fldSimple",
    "ins",
    "del",
    "sdt",
    "hyperlink",
}
_CITATION_FIELD_INSTR_RE = re.compile(
    r"^\s*(?:REF\s+_Ref\S*|NOTEREF\s+\S+|CITATION\b|ADDIN\s+(?:EN\.CITE|ZOTERO_ITEM|NE\.Ref|Mendeley))",
    re.IGNORECASE,
)
_CITATION_FIELD_DISPLAY_RE = re.compile(r"^\[\s*\d+(?:\s*[-–—,，]\s*\d+)*\s*\]$")
_REF_SECTION_RE = re.compile(
    r"^(?:参考文献|参考资料|references|bibliography|致\s*谢|鸣\s*谢|acknowledgements?)\s*$",
    re.IGNORECASE,
)
_CAPTION_OR_SEC_RE = re.compile(
    r"^(?:图\s*\d+(?:\.\d+)?|表\s*\d+(?:\.\d+)?|fig\.?\s*\d+|figure\s*\d+|table\s*\d+|alg\.?\s*\d+)(?:\s|[:：])(?!的|中|显示|所示|给出|列出|可见)",
    re.IGNORECASE,
)
_CHAPTER_SEC_PREFIX_RE = re.compile(r"^第[一二三四五六七八九十\d]+[章节篇](?:\s|[:：])")
_FORMULA_CUE_RE = re.compile(r"(\\frac|\\big|\\sum|\\int|\\cdot|softmax|≤ft|=|≤|≥|\^|√|θ|α|β|λ|∑|∏)")
_VIP_HIGH_WEIGHT_HEADING_RE = re.compile(
    r"(摘要|方法|机制|拆解|设计|模型|架构|实现|实验|分析|实证|结论|总结|展望|趋势|对策|建议|反思|局限)"
)

MODE_PRESETS: dict[str, dict[str, Any]] = {
    "conservative": {
        "skip_threshold": 0.45,
        "target_prob": 0.35,
        "bge_min": 0.90,
        "max_rounds": 1,
        "block_short_chars": 0,
        "local_cands": 2,
    },
    "balanced": {
        "skip_threshold": 0.22,
        "target_prob": 0.18,
        "bge_min": 0.86,
        "max_rounds": 2,
        "block_short_chars": 140,
        "local_cands": 2,
    },
    "deep": {
        "skip_threshold": 0.02,
        "target_prob": 0.14,
        "bge_min": 0.84,
        "max_rounds": 2,
        "block_short_chars": 155,
        "local_cands": 2,
    },
}

BLOCK_RESTRUCTURE_PROMPT = (
    "你是一名中文学术论文篇章重构专家。下面给出同一小节中连续的几段短正文（用 <<<P0>>>、<<<P1>>>... 标记段落边界）。\n"
    "问题诊断：原稿短段密集且段落内部结构高度同构（例如每段都是“短断言开篇 + 数据罗列 + 短句收尾”），极易触发商业检测器的整篇合并检测。\n"
    "改写任务：\n"
    "1. 在严格保持每段对应的核心事实、数据与 <<<Pk>>> 段落槽位不变的前提下，打破各段之间雷同的起承转合和句长模板；\n"
    "2. 让相邻段落采用截然不同的行文切入点与句式长短节奏（例如上段先叙机制再引数据，下段直接从具体现象/矛盾展开），消除整篇机械感；\n"
    "3. 严禁使用任何 AI 套话（综上所述/值得注意的是/此外/与此同时/不仅如此/从而显著提升）；\n"
    "4. 必须逐字、逐个原样保留全部 ⟦...⟧ 占位符与 <<<Pk>>> 分段标记，全程使用规范中文全角标点（，。：；），仅输出改写后的各段内容。"
)

VIP_SCHOLAR_PROMPT = (
    "改写策略【去解释性生成 + 破短句断言模板】：无论是传统“总分总”模板还是现代“短金句开篇+紧凑收尾”硬核 AI 腔，都会被商业检测器识别。\n"
    "请以高校研究者自然平实的学术行文重写本段：打乱原句逻辑顺序，拆解刻意工整的对仗与短金句，用更平实具体的动词与长短自然交错的复句推进论证，"
    "禁止 AI 过渡套话，全程使用规范中文全角标点，严格逐字保留全部 ⟦...⟧ 占位符与核心事实。"
)

HIGH_RISK_RESCUE_SEED_PROMPT = (
    "【高风险防漏改深度重构】该段落 AI 检测风险较高，且初轮改写过于贴近原句骨架或未能同时满足保真与降 AI 目标。\n"
    "请严格按以下要求重写本段：\n"
    "1. 彻底重排语序与论述切入点，严禁照抄原段开头短语或沿用原段的“短金句开篇+对称断言收尾”结构；\n"
    "2. 采用自然平实、句长有明显起伏的中国高校研究者学术行文，杜绝一切 AI 套话与口语化聊天体；\n"
    "3. 必须逐字、逐个原样保留全部 ⟦...⟧ 占位符，绝不得篡改、漏写、增造任何数字、年份、金额量级、模型版本号或引文编号；\n"
    "4. 严格保持所有否定词、限定范围与因果方向不变，全程使用规范中文全角标点，仅输出改写后的正文段落。"
)

PERSPECTIVE_SHIFT_PROMPT = (
    "改写策略【叙事倒置 + 实证视角切入】：不要沿用原段“先抛抽象判断、再补数据说明”的典型大模型展开顺序。\n"
    "请从具体的实证现象、数据约束、技术矛盾或限定边界切入，再自然引出作者的核心判断；"
    "彻底打散原句的短金句对仗与工整分句，改为长短自然错落、平实克制的中国学者论文书面语；"
    "绝不编造段首序号（如“（一）”“一、”），严禁 AI 过渡套话，全程使用规范中文全角标点，逐字原样保留全部 ⟦...⟧ 占位符。"
)

ANTI_VERBATIM_DEEP_PROMPT = (
    "【防照抄深度重构】此前生成的候选与原段连续重合度过高或未通过硬约束校验。\n"
    "请严禁照搬原段前 10 个字与原有句式骨架：必须更换主语视角、合并或重切分句边界、改用更具体的中文学术实词，使表达焕然一新；\n"
    "同时严格忠实于原文全部数据、时间、模型版本号、主体配对与否定/限定范围，逐字原样保留全部 ⟦...⟧ 占位符，全程规范中文全角标点，绝不加段首序号。"
)

ZHUQUE_TARGETED_BLOCK_PROMPT = (
    "【朱雀整篇标红窗口 · 跨段节奏错位精修（第 {round_idx} 轮）】\n"
    "以下相邻段落被腾讯朱雀整篇合并检测（is_merge=true）判定为疑似/明确 AI 窗口，核心诱因通常是相邻段之间句长分布过匀、衔接词同构或论证模板趋同。\n"
    "请严格按以下要求逐段重写并保留 <<<Pk>>> 分段槽位：\n"
    "1. 让同一窗口内的相邻段落呈现出截然不同的开头方式、长短句起伏和论证推进顺序（例如一段先交代限定条件再出结果，另一段直接切入核心发现与对照关系）；\n"
    "2. 严禁出现任何大模型套话（综上所述/值得注意的是/此外/与此同时/不仅如此/由此可见）或排比总结句；\n"
    "3. 100% 逐字保留全部 ⟦...⟧ 占位符与 <<<Pk>>> 标记，绝不篡改数字、年份、金额单位、主体配对与否定极性；\n"
    "4. 绝不自造段首序号（如“（一）”），全程规范中文全角标点，仅输出改写后的各段正文。"
)

ZHUQUE_TARGETED_SINGLE_PROMPTS = [
    (
        "【朱雀标红段 · 第 1 轮自然学者重塑】本段在整篇检测中仍被朱雀标红，说明当前句式与统计节奏仍贴近大模型习惯。\n"
        "请彻底脱离原句语序与起承转合模板：以中国高校研究者平实克制的论文笔法重新组织语段，刻意拉开长短句差异，将抽象泛化动词替换为具体学术实词；\n"
        "严禁 AI 过渡套话与口语化表达，严禁添加段首编号，必须 100% 逐字保留全部 ⟦...⟧ 占位符、数据配对、时间与否定范围，全程规范中文全角标点。"
    ),
    (
        "【朱雀标红段 · 第 2 轮期刊终审视角转换】本段经首轮精修后仍位于朱雀标红窗口内，需进行更彻底的句法结构重组。\n"
        "请更换主语与切入视角（如由具体实验条件、数据边界或现实矛盾切入，再归结机制或影响），打破工整对偶与短金句收尾；\n"
        "严格忠于原文全部数值、单位、模型名、年份、引文及因果方向，逐字原样保留全部 ⟦...⟧ 占位符，绝不编造新信息或段首序号，全程规范中文全角标点。"
    ),
]


def _is_formula_dominant(txt: str) -> bool:
    """Detect standalone mathematical / LaTeX formula lines so they are never mutilated as prose."""
    s = (txt or "").strip()
    if not s:
        return False
    cjk_cnt = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    return bool(cjk_cnt < 15 and (cjk_cnt / max(len(s), 1)) < 0.22 and _FORMULA_CUE_RE.search(s))


def _count_fldchar_depth_delta(paragraph: Any) -> int:
    """Return net complex-field depth change (+1 per begin, -1 per end) across a paragraph (R-12)."""
    from docx.oxml.ns import qn

    delta = 0
    for el in paragraph._p.iter():
        if el.tag == qn("w:fldChar"):
            ft = el.get(qn("w:fldCharType"))
            if ft == "begin":
                delta += 1
            elif ft == "end":
                delta -= 1
    return delta


def _extract_preservable_citation_fields(
    paragraph: Any,
) -> tuple[bool, dict[str, list[tuple[str, list[Any]]]], set[int]]:
    """Inspect complex Word fields (`w:fldChar`/`w:instrText`) in a paragraph.

    Returns `(safe_to_edit, display_to_field_queue, field_child_indices)`:
    - If the paragraph has no complex fields, returns `(True, {}, set())`.
    - If EVERY complex field is a flat, well-formed citation cross-reference (`REF _Ref...` / EndNote / Zotero / NoteExpress)
      whose displayed text is a bracketed numeric citation (e.g. `[1]`, `[1,2]`, `[1-3]`), returns
      `(True, display_to_field_queue, indices)` where each display string maps to an ordered list of
      `(instr_str, [run_xml_copies...])` so multiple distinct fields sharing the same display text (e.g. `_RefAAA`
      and `_RefBBB` both displaying `[1]`) are preserved individually without collapsing (R-12).
    - Any other field (`TOC`, `PAGEREF`, `SEQ`, figure/table `REF`, nested/unclosed/cross-para fields) returns
      `(False, {}, set())` so the paragraph is skipped and preserved untouched.
    """
    from docx.oxml.ns import qn

    has_any_field = any(
        (el.tag.split("}")[-1] if "}" in el.tag else el.tag) in ("fldChar", "instrText")
        for el in paragraph._p.iter()
    )
    if not has_any_field:
        return True, {}, set()

    field_queues: dict[str, list[tuple[str, list[Any]]]] = {}
    field_indices: set[int] = set()
    depth = 0
    in_result = False
    cur_runs: list[Any] = []
    cur_instr_parts: list[str] = []
    cur_disp_parts: list[str] = []

    children = list(paragraph._p)
    for c_idx, child in enumerate(children):
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag != "r":
            # Any fldChar/instrText nested outside direct <w:r> children -> unsafe
            if any(
                (el.tag.split("}")[-1] if "}" in el.tag else el.tag) in ("fldChar", "instrText")
                for el in child.iter()
            ):
                return False, {}, set()
            if depth > 0:
                return False, {}, set()
            continue

        fld_chars = [el.get(qn("w:fldCharType")) for el in child.iter() if el.tag == qn("w:fldChar")]
        instrs = [el.text or "" for el in child.iter() if el.tag == qn("w:instrText")]
        texts = [el.text or "" for el in child.iter() if el.tag == qn("w:t")]

        if not fld_chars and not instrs and depth == 0:
            continue
        if len(fld_chars) > 1:
            return False, {}, set()

        ft = fld_chars[0] if fld_chars else None
        if ft == "begin":
            if depth != 0:
                return False, {}, set()  # Nested field -> unsafe
            depth = 1
            in_result = False
            cur_runs = [child]
            cur_instr_parts = list(instrs)
            cur_disp_parts = []
            field_indices.add(c_idx)
        elif ft == "separate":
            if depth != 1 or in_result:
                return False, {}, set()
            in_result = True
            cur_runs.append(child)
            field_indices.add(c_idx)
        elif ft == "end":
            if depth != 1 or not in_result:
                return False, {}, set()
            cur_runs.append(child)
            field_indices.add(c_idx)
            instr_str = "".join(cur_instr_parts).strip()
            disp_str = "".join(cur_disp_parts).strip()
            if not _CITATION_FIELD_INSTR_RE.match(instr_str) or not _CITATION_FIELD_DISPLAY_RE.match(disp_str):
                return False, {}, set()
            field_queues.setdefault(disp_str, []).append((instr_str, [copy.deepcopy(r) for r in cur_runs]))
            depth = 0
            in_result = False
            cur_runs = []
            cur_instr_parts = []
            cur_disp_parts = []
        else:
            if depth != 1:
                return False, {}, set()
            cur_runs.append(child)
            field_indices.add(c_idx)
            if in_result:
                cur_disp_parts.extend(texts)
            else:
                cur_instr_parts.extend(instrs)

    if depth != 0:
        return False, {}, set()
    # R-12: If multiple DISTINCT field instructions share the exact same display text (e.g., _RefAAA & _RefBBB both
    # displaying "[1]"), clause reordering during rewrite could misbind bookmarks -> conservatively skip paragraph!
    for entries in field_queues.values():
        if len({instr for instr, _ in entries}) > 1:
            return False, {}, set()
    return True, field_queues, field_indices


def _run_semantic_style_sig(run: Any) -> tuple[bool, bool, bool, bool, str, str, str, str, str]:
    """Return inline formatting signature `(bold, italic, underline, strike, vertAlign, color, highlight, shd, sz)` (R-12)."""
    from docx.oxml.ns import qn

    rpr = run._r.find(qn("w:rPr"))
    vert = ""
    strike = False
    color = ""
    highlight = ""
    shd = ""
    sz = ""
    if rpr is not None:
        va = rpr.find(qn("w:vertAlign"))
        if va is not None:
            vert = str(va.get(qn("w:val")) or "")
        for st_tag in ("w:strike", "w:dstrike"):
            st_el = rpr.find(qn(st_tag))
            if st_el is not None and st_el.get(qn("w:val")) not in ("0", "false", "False"):
                strike = True
        col_el = rpr.find(qn("w:color"))
        if col_el is not None:
            cval = str(col_el.get(qn("w:val")) or "").strip().upper()
            if cval and cval != "AUTO":
                color = cval
        hl_el = rpr.find(qn("w:highlight"))
        if hl_el is not None:
            hval = str(hl_el.get(qn("w:val")) or "").strip().lower()
            if hval and hval != "none":
                highlight = hval
        shd_el = rpr.find(qn("w:shd"))
        if shd_el is not None:
            sval = str(shd_el.get(qn("w:fill")) or "").strip().upper()
            if sval and sval not in ("AUTO", "FFFFFF", "CLEAR"):
                shd = sval
        sz_el = rpr.find(qn("w:sz"))
        if sz_el is not None:
            sz = str(sz_el.get(qn("w:val")) or "").strip()
    return (bool(run.bold), bool(run.italic), bool(run.underline), strike, vert, color, highlight, shd, sz)


def _has_unpreservable_inline_formatting(paragraph: Any, field_child_indices: set[int]) -> bool:
    """Detect inline breaks/tabs or mixed semantic inline runs (italic/superscript/subscript/mid-body bold) (R-12)."""
    children = list(paragraph._p)
    field_r_elems = {children[i] for i in field_child_indices if i < len(children)}
    body_runs = [r for r in paragraph.runs if r._r not in field_r_elems]

    for r in body_runs:
        for el in r._r.iter():
            tag = el.tag.split("}")[-1] if "}" in el.tag else el.tag
            if tag in ("br", "cr", "tab"):
                return True

    non_empty = [r for r in body_runs if (r.text or "").strip()]
    if len(non_empty) < 2:
        return False

    body_run = max(non_empty, key=lambda r: len((r.text or "").strip()))
    body_sig = _run_semantic_style_sig(body_run)
    for idx, r in enumerate(non_empty):
        sig = _run_semantic_style_sig(r)
        if sig == body_sig:
            continue
        # Allow standard short bold paragraph lead-in (e.g. "摘要：") when bold is the only difference
        if (
            idx == 0
            and 1 <= len((r.text or "").strip()) <= 10
            and sig[0]
            and not body_sig[0]
            and sig[1:] == body_sig[1:]
        ):
            continue
        return True
    return False


def _has_omml_or_drawing(paragraph: Any) -> bool:
    for elem in paragraph._p.iter():
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if tag in _HARD_PROTECTED_XML_TAGS:
            return True
    ok_fields, _, field_indices = _extract_preservable_citation_fields(paragraph)
    if not ok_fields:
        return True
    if _has_unpreservable_inline_formatting(paragraph, field_indices):
        return True
    return False


def _is_ref_section_header(txt: str) -> bool:
    s = (txt or "").strip()
    if not s:
        return False
    clean_no_num = re.sub(r"^\d+(?:\.\d+)*\s*", "", s).strip()
    return bool(_REF_SECTION_RE.match(s) or _REF_SECTION_RE.match(clean_no_num))


def _is_heading_paragraph(paragraph: Any) -> bool:
    txt = (paragraph.text or "").strip()
    if not txt:
        return False
    st = ((paragraph.style.name if paragraph.style else "") or "").lower()
    if any(k in st for k in ("heading", "title", "标题")):
        return True
    if len(txt) <= 38 and re.match(
        r"^(?:[一二三四五六七八九十]+、|第[一二三四五六七八九十\d]+[章节]|\d+(?:\.\d+)*\s+|摘\s*要$|引\s*言$|绪\s*论$|结\s*语$|结\s*论$|参考文献$|致\s*谢$)",
        txt,
    ):
        return True
    return False


def _is_editable_body(
    paragraph: Any,
    min_chars: int = 55,
    in_references: bool = False,
    in_cross_para_field: bool = False,
) -> bool:
    if in_references or in_cross_para_field:
        return False
    if _count_fldchar_depth_delta(paragraph) != 0:
        return False
    if _has_omml_or_drawing(paragraph):
        return False
    txt = (paragraph.text or "").strip()
    if len(txt) < min_chars:
        return False
    if _is_formula_dominant(txt):
        return False
    if _is_ref_section_header(txt):
        return False
    if _CAPTION_OR_SEC_RE.match(txt) and len(txt) <= 105 and not txt.endswith("。"):
        return False
    if _CHAPTER_SEC_PREFIX_RE.match(txt) and len(txt) <= 45:
        return False
    st = ((paragraph.style.name if paragraph.style else "") or "").lower()
    if any(k in st for k in ("heading", "title", "subtitle", "toc", "caption", "header", "footer", "标题")):
        return False
    if txt.startswith(("参考文献", "致谢", "关键词：", "关键词:", "Keywords")) and len(txt) < 120:
        return False
    if txt.startswith("[") and "]" in txt[:6]:
        return False
    if "http://" in txt or "https://" in txt:
        return False
    return True


def _verify_rebuilt_para_integrity(
    paragraph: Any,
    expected_text: str,
    expected_distinct_instrs: set[str],
) -> bool:
    """Post-writeback XML integrity check: balanced complex fields, preserved distinct instructions, matching text."""
    from docx.oxml.ns import qn

    begins = 0
    separates = 0
    ends = 0
    instr_buf: list[str] = []
    found_instrs: set[str] = set()
    in_fld = False
    for el in paragraph._p.iter():
        if el.tag == qn("w:fldChar"):
            ft = el.get(qn("w:fldCharType"))
            if ft == "begin":
                begins += 1
                in_fld = True
                instr_buf = []
            elif ft == "separate":
                separates += 1
            elif ft == "end":
                ends += 1
                if in_fld:
                    found_instrs.add("".join(instr_buf).strip())
                    in_fld = False
        elif el.tag == qn("w:instrText") and in_fld:
            instr_buf.append(el.text or "")

    if not (begins == separates == ends):
        return False
    if expected_distinct_instrs and not expected_distinct_instrs.issubset(found_instrs):
        return False
    if (paragraph.text or "").strip() != (expected_text or "").strip():
        return False
    return True


def _replace_para_preserving_style(paragraph: Any, new_text: str) -> bool:
    """Replace paragraph text while preserving dominant styling, surviving inline styled runs, AND distinct Word citation fields.

    Includes post-writeback XML & field integrity verification; rolls back cleanly on any violation (R-12).
    Returns True if updated, False if rolled back to protect XML/field integrity.
    """
    from docx.oxml.ns import qn

    orig_children_backup = [copy.deepcopy(c) for c in list(paragraph._p)]
    ok_fields, field_queues, field_child_indices = _extract_preservable_citation_fields(paragraph)
    if not ok_fields:
        field_queues = {}
        field_child_indices = set()

    # Map direct child <w:r> elements excluding citation field runs (avoids inheriting superscript formatting!)
    children = list(paragraph._p)
    field_r_elems = {children[i] for i in field_child_indices if i < len(children)}
    body_candidates = [
        r for r in paragraph.runs
        if (r.text or "").strip() and r._r not in field_r_elems
    ]
    non_empty_runs = body_candidates or [r for r in paragraph.runs if (r.text or "").strip()]
    if not non_empty_runs:
        paragraph.text = new_text
        return True

    # Dominant body run = longest non-field, non-empty run (prevents bold lead-in or superscript citation contamination)
    body_run = max(non_empty_runs, key=lambda r: len((r.text or "").strip()))
    body_sig = _run_semantic_style_sig(body_run)
    body_rpr_elem = body_run._r.find(qn("w:rPr"))
    body_rpr = copy.deepcopy(body_rpr_elem) if body_rpr_elem is not None else None
    if body_rpr is not None:
        va = body_rpr.find(qn("w:vertAlign"))
        if va is not None:
            body_rpr.remove(va)

    # Capture surviving inline styled runs (e.g. local italic / superscript / subscript) for run-level preservation (R-12)
    styled_inline_specs: list[tuple[str, str, str, Any]] = []  # (left_ctx, span_txt, right_ctx, rpr_copy)
    orig_full = "".join(r.text or "" for r in paragraph.runs)
    cursor_pos = 0
    for r in paragraph.runs:
        r_txt = r.text or ""
        r_start = cursor_pos
        cursor_pos += len(r_txt)
        if not r_txt.strip() or r._r in field_r_elems:
            continue
        if _run_semantic_style_sig(r) != body_sig:
            rpr_el = r._r.find(qn("w:rPr"))
            if rpr_el is not None:
                l_ctx = orig_full[max(0, r_start - 3) : r_start]
                r_ctx = orig_full[cursor_pos : cursor_pos + 3]
                styled_inline_specs.append((l_ctx, r_txt, r_ctx, copy.deepcopy(rpr_el)))

    # Check if paragraph starts with a distinct short bold lead-in (e.g., "摘要：") that still prefixes `new_text`
    lead_prefix = ""
    lead_rpr = None
    first_run = non_empty_runs[0]
    first_txt = first_run.text or ""
    if (
        len(non_empty_runs) >= 2
        and first_run is not body_run
        and 1 <= len(first_txt.strip()) <= 10
        and bool(first_run.bold)
        and not bool(body_run.bold)
        and new_text.startswith(first_txt)
    ):
        lead_prefix = first_txt
        lead_rpr_elem = first_run._r.find(qn("w:rPr"))
        lead_rpr = copy.deepcopy(lead_rpr_elem) if lead_rpr_elem is not None else None

    # Pre-compute expected distinct field instructions that must survive when display tokens occur in `new_text`
    expected_distinct_instrs: set[str] = set()
    for disp_tok, entries in field_queues.items():
        distinct_instrs = {instr for instr, _ in entries}
        # If multiple distinct fields share the same display text (e.g. _RefAAA & _RefBBB both showing [1]),
        # require ALL distinct instructions to survive in the rebuilt paragraph!
        if len(distinct_instrs) > 1:
            expected_distinct_instrs.update(distinct_instrs)
        elif disp_tok in new_text:
            expected_distinct_instrs.update(distinct_instrs)

    # Remove direct <w:r> and <w:hyperlink> elements cleanly without touching <w:pPr> or bookmarks
    for child in list(paragraph._p):
        tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
        if tag in ("r", "hyperlink"):
            paragraph._p.remove(child)

    def _emit_run(text_seg: str, rpr_template: Any) -> None:
        if not text_seg:
            return
        nr = paragraph.add_run(text_seg)
        if rpr_template is not None:
            existing_rpr = nr._r.find(qn("w:rPr"))
            if existing_rpr is not None:
                nr._r.remove(existing_rpr)
            nr._r.insert(0, copy.deepcopy(rpr_template))

    def _emit_plain_with_inline_styles(text_seg: str) -> None:
        if not text_seg:
            return
        if not styled_inline_specs:
            _emit_run(text_seg, body_rpr)
            return
        # Find non-overlapping anchored occurrences of original styled spans inside `text_seg`
        spans: list[tuple[int, int, Any]] = []
        used_mask = [False] * len(text_seg)
        for l_ctx, s_txt, r_ctx, rpr_tpl in styled_inline_specs:
            if not s_txt:
                continue
            target_idx = -1
            if len(s_txt) >= 3:
                pos_found = text_seg.find(s_txt)
                if pos_found >= 0:
                    target_idx = pos_found
            else:
                # Short styled span (e.g. superscript "2" or "3"): require adjacent context match to avoid false styling
                for cand_anchor, offset in (
                    (l_ctx + s_txt + r_ctx, len(l_ctx)),
                    (l_ctx + s_txt, len(l_ctx)),
                    (s_txt + r_ctx, 0),
                ):
                    if len(cand_anchor) > len(s_txt):
                        p_a = text_seg.find(cand_anchor)
                        if p_a >= 0:
                            target_idx = p_a + offset
                            break
            if target_idx >= 0:
                end_idx = target_idx + len(s_txt)
                if not any(used_mask[target_idx:end_idx]):
                    for k in range(target_idx, end_idx):
                        used_mask[k] = True
                    spans.append((target_idx, end_idx, rpr_tpl))

        if not spans:
            _emit_run(text_seg, body_rpr)
            return
        spans.sort(key=lambda x: x[0])
        pos = 0
        for s0, s1, rpr_tpl in spans:
            if s0 > pos:
                _emit_run(text_seg[pos:s0], body_rpr)
            _emit_run(text_seg[s0:s1], rpr_tpl)
            pos = s1
        if pos < len(text_seg):
            _emit_run(text_seg[pos:], body_rpr)

    used_field_counts: dict[str, int] = {}

    def _emit_body_with_fields(text_seg: str) -> None:
        if not text_seg:
            return
        if not field_queues:
            _emit_plain_with_inline_styles(text_seg)
            return
        pat = re.compile("|".join(re.escape(k) for k in sorted(field_queues.keys(), key=len, reverse=True)))
        pos = 0
        for m in pat.finditer(text_seg):
            if m.start() > pos:
                _emit_plain_with_inline_styles(text_seg[pos : m.start()])
            tok = m.group(0)
            q = field_queues[tok]
            use_idx = used_field_counts.get(tok, 0)
            used_field_counts[tok] = use_idx + 1
            _, fld_runs = q[min(use_idx, len(q) - 1)]
            for fld_run in fld_runs:
                paragraph._p.append(copy.deepcopy(fld_run))
            pos = m.end()
        if pos < len(text_seg):
            _emit_plain_with_inline_styles(text_seg[pos:])

    if lead_prefix:
        _emit_run(lead_prefix, lead_rpr)
        _emit_body_with_fields(new_text[len(lead_prefix) :])
    else:
        _emit_body_with_fields(new_text)

    if not _verify_rebuilt_para_integrity(paragraph, new_text, expected_distinct_instrs):
        # Roll back XML cleanly so distinct fields or XML structure are NEVER corrupted!
        for child in list(paragraph._p):
            paragraph._p.remove(child)
        for orig_child in orig_children_backup:
            paragraph._p.append(orig_child)
        return False
    return True


def compute_v5_joint_risk(
    single_v5_prob: float,
    window_v5_prob: float,
    cliche_per_100chars: float,
    burstiness_cv: float,
    sent_count: int,
    ppl: float | None = None,
) -> float:
    """V5 joint risk optimizing BOTH single-paragraph AND 2-paragraph window risk (anti `is_merge=True`)."""
    cliche_pen = min(cliche_per_100chars / 1.2, 1.0)
    # Fix single-sentence CV bug: 1-sentence paras receive 0 CV penalty instead of false 1.0 penalty
    burst_pen = 0.0 if sent_count < 2 else max(0.0, min(1.0, (0.44 - burstiness_cv) / 0.34))
    ppl_pen = max(0.0, min(1.0, (52.0 - ppl) / 34.0)) if (ppl is not None and ppl > 0) else 0.0
    score = 0.44 * single_v5_prob + 0.34 * window_v5_prob + 0.08 * burst_pen + 0.08 * cliche_pen + 0.06 * ppl_pen
    return round(float(score), 4)


def run_block_deepseek_pass(
    body_items: list[dict[str, Any]],
    target_mask: list[bool],
    orig_probs: list[float],
    ds_client: DeepSeekClient,
    terms: list[str],
    block_short_chars: int,
    use_fact_critic: bool = True,
) -> dict[int, list[tuple[str, str]]]:
    """Phase 2 (v1.3): Multi-Seed DeepSeek structural pass + Pre-Wash Anti-Verbatim & Fact Gate (0% GPU).

    Generates genuinely diverse structural seeds (Block/Scholar + Perspective-Shift + Anti-Verbatim when copy > 0.50)
    so Phase 3 Local Qwen3-4B V5 washes clean, deeply restructured seeds into human distribution (ZERO API-fingerprint rebound!).
    """
    ds_cands: dict[int, list[tuple[str, str]]] = {i: [] for i in range(len(body_items))}

    # Group consecutive short target paragraphs within the same section into blocks of 2-3
    # R-13: Guard DeepSeek against pathological overlong paragraphs (>6000 chars) to prevent silent truncation/budget blowup
    max_ds_para_chars = 6000
    blocks: list[list[int]] = []
    singles: list[int] = []
    i = 0
    while i < len(body_items):
        if not target_mask[i]:
            i += 1
            continue
        if len(body_items[i]["text"]) > max_ds_para_chars:
            print(
                f"  [Phase 2 warn] Skipping overlong para #{i+1:02d} ({len(body_items[i]['text'])} > {max_ds_para_chars} chars)",
                flush=True,
            )
            i += 1
            continue
        if block_short_chars > 0 and len(body_items[i]["text"]) <= block_short_chars:
            sec = body_items[i]["section"]
            grp = [i]
            j = i + 1
            while (
                j < len(body_items)
                and len(grp) < 3
                and target_mask[j]
                and body_items[j]["section"] == sec
                and len(body_items[j]["text"]) <= block_short_chars
            ):
                grp.append(j)
                j += 1
            if len(grp) >= 2:
                blocks.append(grp)
                i = j
                continue
        singles.append(i)
        i += 1

    # Also schedule a second diverse narrative-inversion seed for medium/high-risk, short, or VIP target paragraphs
    perspective_targets = [
        idx
        for idx, flag in enumerate(target_mask)
        if flag and (orig_probs[idx] >= 0.25 or len(body_items[idx]["text"].strip()) < 115 or body_items[idx]["vip_high_weight"])
    ]

    print(
        f"[Phase 2/4] Multi-seed DeepSeek pass: {len(blocks)} multi-para blocks "
        f"({sum(len(b) for b in blocks)} short paras) + {len(singles)} standalone + {len(perspective_targets)} perspective-shift seeds...",
        flush=True,
    )

    def _run_block(grp: list[int]) -> list[tuple[int, str, str]]:
        try:
            # Mask placeholders per paragraph with paragraph-scoped prefix so placeholders never collide!
            masked_parts = []
            maps: list[dict[str, str]] = []
            for k, idx in enumerate(grp):
                m_txt, mp = protect_with_placeholders(body_items[idx]["text"], terms=terms)
                scoped_mp = {}
                scoped_txt = m_txt
                for ph, raw in mp.items():
                    sph = ph.replace("⟦", f"⟦P{k}_", 1)
                    scoped_txt = scoped_txt.replace(ph, sph)
                    scoped_mp[sph] = raw
                maps.append(scoped_mp)
                masked_parts.append(f"<<<P{k}>>>\n{scoped_txt}")

            user_msg = "\n\n".join(masked_parts)
            raw_out = ds_client.chat(
                messages=[
                    {"role": "system", "content": BLOCK_RESTRUCTURE_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.86,
                top_p=0.92,
                max_tokens=max(600, int(len(user_msg) * 2.2)),
            )
            out_pairs: list[tuple[int, str, str]] = []
            matched_indices: set[int] = set()
            for k, idx in enumerate(grp):
                pat = rf"<<<P{k}>>>\s*(.*?)(?=<<<P{k+1}>>>|$)"
                m = re.search(pat, raw_out, flags=re.S)
                if not m:
                    continue
                seg = _clean_llm_output(m.group(1))
                restored, intact = restore_placeholders(seg, maps[k])
                restored = normalize_cjk_punctuation(restored)
                if intact and "⟦" not in restored and "⟧" not in restored and len(restored) >= 25:
                    out_pairs.append((idx, "ds_block_restructure", restored))
                    matched_indices.add(idx)
            for idx in grp:
                if idx not in matched_indices:
                    out_pairs.extend(_run_single(idx))
            return out_pairs
        except Exception as exc:
            print(f"  [Phase 2 warn] block {grp} failed ({exc}); falling back per-paragraph", flush=True)
            out_pairs = []
            for idx in grp:
                out_pairs.extend(_run_single(idx))
            return out_pairs

    def _run_single(idx: int) -> list[tuple[int, str, str]]:
        try:
            src = body_items[idx]["text"]
            prev = body_items[idx - 1]["text"][-160:] if idx > 0 else ""
            masked_src, mp = protect_with_placeholders(src, terms=terms)
            ctx = f"【上文语境（仅参考，勿改写）】{prev}\n\n" if prev else ""
            raw_out = ds_client.chat(
                messages=[
                    {"role": "system", "content": BASE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{ctx}{VIP_SCHOLAR_PROMPT}\n\n【待润色段落】\n{masked_src}"},
                ],
                temperature=0.85,
                top_p=0.92,
                max_tokens=max(420, int(len(masked_src) * 2.3)),
            )
            restored, intact = restore_placeholders(_clean_llm_output(raw_out), mp)
            restored = normalize_cjk_punctuation(restored)
            return [(idx, "ds_vip_scholar", restored)] if (intact and len(restored) >= 25) else []
        except Exception as exc:
            print(f"  [Phase 2 warn] para #{idx+1:02d} scholar pass failed: {exc}", flush=True)
            return []

    def _run_perspective(idx: int) -> list[tuple[int, str, str]]:
        try:
            src = body_items[idx]["text"]
            masked_src, mp = protect_with_placeholders(src, terms=terms)
            raw_out = ds_client.chat(
                messages=[
                    {"role": "system", "content": BASE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{PERSPECTIVE_SHIFT_PROMPT}\n\n【待改写段落】\n{masked_src}"},
                ],
                temperature=0.90,
                top_p=0.92,
                max_tokens=max(420, int(len(masked_src) * 2.3)),
            )
            restored, intact = restore_placeholders(_clean_llm_output(raw_out), mp)
            restored = normalize_cjk_punctuation(restored)
            return [(idx, "ds_perspective_shift", restored)] if (intact and len(restored) >= 25) else []
        except Exception as exc:
            print(f"  [Phase 2 warn] para #{idx+1:02d} perspective pass failed: {exc}", flush=True)
            return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = (
            [pool.submit(_run_block, b) for b in blocks]
            + [pool.submit(_run_single, s) for s in singles]
            + [pool.submit(_run_perspective, p_idx) for p_idx in perspective_targets]
        )
        for fut in concurrent.futures.as_completed(futs):
            try:
                for idx, strat, txt in fut.result():
                    ds_cands[idx].append((strat, txt))
            except Exception as exc:
                print(f"  [Phase 2 warn] worker exception: {exc}", flush=True)

    # Pre-Wash Anti-Verbatim & Rigid Check: regenerate deeply restructured seeds for high-risk/short paras
    # whose initial DeepSeek drafts copied >50% of the source or broke rigid tokens/typography!
    anti_verb_targets: list[tuple[int, float]] = []
    for idx, flag in enumerate(target_mask):
        if not flag:
            continue
        src = body_items[idx]["text"]
        if orig_probs[idx] < 0.35 and len(src.strip()) >= 115:
            continue
        good_low_copy = 0
        min_copy = 1.0
        for _, txt in ds_cands[idx]:
            c_ratio = compute_copy_ratio(txt, [src], n=13)
            min_copy = min(min_copy, c_ratio)
            if (
                check_rigid_tokens(src, txt, terms=terms).passed
                and not has_cjk_typography_leak(txt, source=src)
                and not has_hallucinated_english_tokens(txt, source=src)
                and c_ratio <= 0.50
            ):
                good_low_copy += 1
        if good_low_copy < 2:
            anti_verb_targets.append((idx, min_copy))

    if anti_verb_targets:
        print(
            f"  [Phase 2/4] Anti-verbatim deep seed boost on {len(anti_verb_targets)} high-risk/short para(s)...",
            flush=True,
        )

        def _run_anti_verbatim(item: tuple[int, float]) -> list[tuple[int, str, str]]:
            idx, min_cp = item
            try:
                src = body_items[idx]["text"]
                masked_src, mp = protect_with_placeholders(src, terms=terms)
                lead = src[:12]
                prompt = (
                    f"{ANTI_VERBATIM_DEEP_PROMPT}\n"
                    f"（注意：上轮初稿最低重合度={min_cp:.2f}，严禁使用“{lead}”作为开头。）\n\n"
                    f"【待深度重构段落】\n{masked_src}"
                )
                raw_out = ds_client.chat(
                    messages=[{"role": "system", "content": BASE_SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
                    temperature=0.92,
                    top_p=0.92,
                    max_tokens=max(440, int(len(masked_src) * 2.4)),
                )
                restored, intact = restore_placeholders(_clean_llm_output(raw_out), mp)
                restored = normalize_cjk_punctuation(restored)
                return [(idx, "ds_anti_verbatim", restored)] if (intact and len(restored) >= 25) else []
            except Exception as exc:
                print(f"  [Phase 2 warn] para #{idx+1:02d} anti-verbatim pass failed: {exc}", flush=True)
                return []

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            for pairs in pool.map(_run_anti_verbatim, anti_verb_targets):
                for idx, strat, txt in pairs:
                    ds_cands[idx].append((strat, txt))

    # Rank each paragraph's DeepSeek seeds so Phase 3 washes the cleanest, lowest-copy, factually-intact seeds FIRST!
    def _rank_seeds_for_para(idx: int) -> tuple[int, list[tuple[str, str]]]:
        cands = ds_cands.get(idx, [])
        if not cands:
            return idx, []
        src = body_items[idx]["text"]
        is_hi = orig_probs[idx] >= 0.45 or len(src.strip()) < 115
        scored_seeds: list[tuple[tuple[int, int, int, float], str, str]] = []
        seen_t: set[str] = set()
        for strat, txt in cands:
            norm_t = txt.strip()
            if not norm_t or norm_t in seen_t:
                continue
            seen_t.add(norm_t)
            rig_ok = check_rigid_tokens(src, norm_t, terms=terms).passed
            leak = has_cjk_typography_leak(norm_t, source=src) or has_hallucinated_english_tokens(norm_t, source=src)
            det_ok, _, _, _ = run_deterministic_fact_guards(src, norm_t)
            c_ratio = compute_copy_ratio(norm_t, [src], n=13)
            fact_ok = True
            if use_fact_critic and is_hi and rig_ok and not leak and det_ok:
                fa = audit_candidate_fidelity(src, norm_t, ds_client, strict_high_risk=True)
                fact_ok = fa.audited and fa.factual_ok
            # Lower tuple = better seed to feed into Local V5!
            key = (0 if (rig_ok and not leak and det_ok) else 1, 0 if fact_ok else 1, 0 if c_ratio <= 0.55 else 1, c_ratio)
            scored_seeds.append((key, strat, norm_t))
        scored_seeds.sort(key=lambda x: x[0])
        return idx, [(st, t) for _, st, t in scored_seeds]

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for idx, ranked_list in pool.map(_rank_seeds_for_para, [i for i, fl in enumerate(target_mask) if fl]):
            ds_cands[idx] = ranked_list

    return ds_cands


def _run_local_v5_specs(
    gen: LocalV5Generator,
    specs: list[tuple[int, str, str, str, int, float, float, float]],
    terms: list[str],
    out_map: dict[int, list[tuple[str, str]]],
    restore_abstract: bool = False,
    on_para_done: Any = None,
) -> None:
    """Execute a batch of (para_idx, label_prefix, seed_text, orig_src, n_seq, temp, top_p, rep_pen) via LocalV5Generator."""
    if not specs:
        return
    reqs: list[dict[str, Any]] = []
    meta: list[tuple[int, str, str, dict[str, str]]] = []
    para_remaining: dict[int, int] = {}
    for idx, label_prefix, seed_text, orig_src, n_seq, temp, top_p, rep_pen in specs:
        masked_src, mp = protect_with_placeholders(seed_text, terms=terms)
        reqs.append(
            {
                "masked_src": masked_src,
                "n_seq": n_seq,
                "temp": temp,
                "top_p": top_p,
                "rep_pen": rep_pen,
                "max_new": min(560, max(180, int(len(masked_src) * 1.55))),
            }
        )
        meta.append((idx, label_prefix, orig_src, mp))
        para_remaining[idx] = para_remaining.get(idx, 0) + 1

    def _on_req_done(req_idx: int) -> None:
        if on_para_done is None:
            return
        p_idx = meta[req_idx][0]
        para_remaining[p_idx] -= 1
        if para_remaining[p_idx] == 0:
            on_para_done(p_idx)

    raw_batches = gen.generate_raw_batch(reqs, on_request_done=_on_req_done if on_para_done is not None else None)
    for (idx, label_prefix, orig_src, mp), raw_list in zip(meta, raw_batches):
        k = 0
        for raw_txt in raw_list:
            cleaned = _clean_llm_output(raw_txt)
            restored, intact = restore_placeholders(cleaned, mp)
            restored = normalize_cjk_punctuation(restored)
            if restore_abstract:
                restored = _restore_abstract_prefix(orig_src, restored)
            if intact and len(restored) >= 25:
                k += 1
                out_map[idx].append((f"{label_prefix}_{k}", restored))


def _record_local_gen_stats(gen: LocalV5Generator, stats_sink: dict[str, Any] | None, phase_name: str) -> None:
    if stats_sink is None:
        return
    stats_sink["total_gen_tokens"] = int(stats_sink.get("total_gen_tokens", 0)) + int(gen.total_gen_tokens)
    stats_sink["total_gen_sec"] = round(float(stats_sink.get("total_gen_sec", 0.0)) + float(gen.total_gen_sec), 3)
    stats_sink["skipped_overlong_count"] = int(stats_sink.get("skipped_overlong_count", 0)) + int(
        getattr(gen, "skipped_overlong_count", 0)
    )
    stats_sink["tokenize_error_skips"] = int(stats_sink.get("tokenize_error_skips", 0)) + int(
        getattr(gen, "tokenize_error_skips", 0)
    )
    tot_tok = stats_sink["total_gen_tokens"]
    tot_sec = stats_sink["total_gen_sec"]
    stats_sink["tokens_per_sec"] = round(tot_tok / tot_sec, 2) if tot_sec > 0 else 0.0
    phases = stats_sink.setdefault("phases", {})
    phases[phase_name] = {
        "tokens": int(gen.total_gen_tokens),
        "sec": round(float(gen.total_gen_sec), 3),
        "tokens_per_sec": round(gen.total_gen_tokens / gen.total_gen_sec, 2) if gen.total_gen_sec > 0 else 0.0,
    }


def run_local_v5_defingerprint_pass(
    body_items: list[dict[str, Any]],
    target_mask: list[bool],
    orig_probs: list[float],
    ds_cands: dict[int, list[tuple[str, str]]],
    lora_dir: Path,
    cfg: dict[str, Any],
    terms: list[str],
    local_cands: int = 2,
    engine_mode: str = "cascade",
    local_backend: str = "auto",
    gguf_path: Path | None = None,
    llama_server_bin: Path | None = None,
    parallel_slots: int = 4,
    gen_stats: dict[str, Any] | None = None,
) -> dict[int, list[tuple[str, str]]]:
    """Phase 3 (v1.5): Run 0%-HC3 clean Local Qwen3-4B V5 on originals + top 1-2 diverse verified DeepSeek seeds (True Cascade!)."""
    out_map: dict[int, list[tuple[str, str]]] = {i: [] for i in range(len(body_items))}
    target_indices = [i for i, flag in enumerate(target_mask) if flag]
    if not target_indices or engine_mode == "api":
        return out_map

    eff_backend, eff_gguf, eff_srv = resolve_local_backend(
        requested=local_backend,
        gguf_path=gguf_path,
        llama_server_bin=llama_server_bin,
    )
    print(
        f"[Phase 3/4] Loading V5 Clean Local Qwen3-4B (backend={eff_backend}, "
        f"model={eff_gguf.name if eff_gguf else lora_dir.name}) for {len(target_indices)} targets (mode={engine_mode})...",
        flush=True,
    )

    chunk_size = 8 if eff_backend == "llama_cpp" else 10
    with LocalV5Generator(
        backend=eff_backend,
        lora_dir=lora_dir,
        cfg=cfg,
        gguf_path=eff_gguf,
        llama_server_bin=eff_srv,
        parallel_slots=parallel_slots,
    ) as gen:
        print(
            f"  [Phase 3/4] Local V5 model ready ({gen.label}) — generating candidates for {len(target_indices)} paras...",
            flush=True,
        )
        done_paras = 0

        def _report_para_done(_p_idx: int) -> None:
            nonlocal done_paras
            done_paras += 1
            print(f"  [Phase 3/4] Local V5 processed {done_paras}/{len(target_indices)} paras", flush=True)

        for start in range(0, len(target_indices), chunk_size):
            chunk = target_indices[start : start + chunk_size]
            specs: list[tuple[int, str, str, str, int, float, float, float]] = []
            for idx in chunk:
                src = body_items[idx]["text"]
                # 1. Direct local human-distribution rewrites: split into faithful low-temp + diverse shots
                n_direct = 3 if engine_mode == "local" else max(1, local_cands)
                if n_direct >= 2:
                    specs.append((idx, "local_v5_direct_tight", src, src, 1, 0.65, 0.88, 1.05))
                    specs.append((idx, "local_v5_direct", src, src, n_direct - 1, 0.80, 0.92, 1.08))
                else:
                    specs.append((idx, "local_v5_direct", src, src, n_direct, 0.72, 0.90, 1.06))

                # 2. TRUE MULTI-SEED CASCADE DE-FINGERPRINTING:
                # Wash best verified DeepSeek seed with 1 faithful tight-temp shot (0.62) + 1 diverse shot (0.78/0.82)!
                if engine_mode == "cascade" and ds_cands.get(idx):
                    need_dual_seed = (orig_probs[idx] >= 0.35) or (len(src.strip()) < 115)
                    seeds_to_wash = ds_cands[idx][:2] if need_dual_seed else ds_cands[idx][:1]
                    for s_rank, (ds_strat, ds_draft) in enumerate(seeds_to_wash):
                        t_wash = 0.78 if s_rank == 0 else 0.82
                        specs.append((idx, f"cascade_{ds_strat}_to_v5_tight", ds_draft, src, 1, 0.62, 0.88, 1.05))
                        specs.append((idx, f"cascade_{ds_strat}_to_v5", ds_draft, src, 1, t_wash, 0.92, 1.08))

            _run_local_v5_specs(
                gen,
                specs,
                terms=terms,
                out_map=out_map,
                restore_abstract=False,
                on_para_done=_report_para_done,
            )

        tps = (gen.total_gen_tokens / gen.total_gen_sec) if gen.total_gen_sec > 0 else 0.0
        _record_local_gen_stats(gen, gen_stats, "phase3")
        print(
            f"  [Phase 3/4] {gen.label} finished: {gen.total_gen_tokens} tok in {gen.total_gen_sec:.1f}s ({tps:.1f} tok/s)",
            flush=True,
        )

    return out_map


def run_local_v5_phase4b_pass(
    repair_items: list[tuple[int, str, str, list[str]]],
    lora_dir: Path,
    cfg: dict[str, Any],
    terms: list[str],
    local_backend: str = "auto",
    gguf_path: Path | None = None,
    llama_server_bin: Path | None = None,
    parallel_slots: int = 4,
    gen_stats: dict[str, Any] | None = None,
) -> dict[int, list[tuple[str, str]]]:
    """Phase 4b (v1.5): Unified Surgical Local Qwen3-4B V5 pass in ONE VRAM load (dual-seed rescue + mandatory wash).

    Handles 3 targeted buckets:
    - `fact_repair`: tight temp=0.68 V5 repair for paras that failed factual audit;
    - `high_risk_keep_original`: dual-seed anti-verbatim rescue (up to 6 V5 candidates) for stubborn high-risk paras;
    - `unwashed_api_winner`: mandatory Local V5 de-fingerprinting wash for Round-2 / API winners in cascade mode.
    """
    out_map: dict[int, list[tuple[str, str]]] = {idx: [] for idx, _, _, _ in repair_items}
    if not repair_items:
        return out_map

    eff_backend, eff_gguf, eff_srv = resolve_local_backend(
        requested=local_backend,
        gguf_path=gguf_path,
        llama_server_bin=llama_server_bin,
    )
    reason_counts = Counter(reason for _, reason, _, _ in repair_items)
    print(
        f"[Phase 4b/4] Unified Local V5 pass ({eff_backend}) on {len(repair_items)} para(s) {dict(reason_counts)}...",
        flush=True,
    )

    specs: list[tuple[int, str, str, str, int, float, float, float]] = []
    for idx, reason, src_text, verified_seeds in repair_items:
        clean_seeds = [s for s in verified_seeds if s and s.strip() and s.strip() != src_text.strip()]
        if reason in ("fact_repair", "syntax_repair"):
            if clean_seeds:
                specs.append((idx, "fact_repair_v5_src", src_text, src_text, 2, 0.68, 0.88, 1.06))
                for s_i, seed in enumerate(clean_seeds[:2], start=1):
                    specs.append((idx, f"fact_repair_v5_ds{s_i}", seed, src_text, 2, 0.68, 0.88, 1.06))
            else:
                # Local-engine tight-temperature repair (4 diverse low-temp shots, 0 DeepSeek generation)
                specs.append((idx, "fact_repair_v5_src_t62", src_text, src_text, 2, 0.62, 0.86, 1.05))
                specs.append((idx, "fact_repair_v5_src_t68", src_text, src_text, 2, 0.68, 0.88, 1.06))
        elif reason == "unwashed_api_winner":
            primary = clean_seeds[0] if clean_seeds else src_text
            specs.append((idx, "wash_r2_v5_t70", primary, src_text, 2, 0.70, 0.88, 1.06))
            specs.append((idx, "wash_r2_v5_t82", primary, src_text, 2, 0.82, 0.92, 1.08))
            if len(clean_seeds) >= 2:
                specs.append((idx, "wash_r2_v5_alt", clean_seeds[1], src_text, 2, 0.78, 0.90, 1.06))
        elif reason == "high_risk_residual":
            # P2-2 capped residual rescue: high-diversity source shots + 2-hop local shots from safe Round-1 winner
            specs.append((idx, "rescue_v5_res_src_t92", src_text, src_text, 2, 0.92, 0.94, 1.10))
            if clean_seeds:
                specs.append((idx, "rescue_v5_res_hop_t80", clean_seeds[0], src_text, 1, 0.80, 0.90, 1.08))
                specs.append((idx, "rescue_v5_res_hop_t88", clean_seeds[0], src_text, 1, 0.88, 0.92, 1.10))
        else:  # high_risk_keep_original
            if clean_seeds:
                for s_i, seed in enumerate(clean_seeds[:2], start=1):
                    t_val = 0.74 if s_i == 1 else 0.82
                    specs.append((idx, f"rescue_v5_ds{s_i}", seed, src_text, 2, t_val, 0.90, 1.06))
                specs.append((idx, "rescue_v5_src", src_text, src_text, 2, 0.78, 0.90, 1.06))
            else:
                # P2-2 expanded capped local rescue (6 diverse temperature shots; still strictly gated & safe-fallback)
                specs.append((idx, "rescue_v5_src_t74", src_text, src_text, 2, 0.74, 0.88, 1.06))
                specs.append((idx, "rescue_v5_src_t86", src_text, src_text, 2, 0.86, 0.92, 1.08))
                specs.append((idx, "rescue_v5_src_t94", src_text, src_text, 2, 0.94, 0.94, 1.10))

    with LocalV5Generator(
        backend=eff_backend,
        lora_dir=lora_dir,
        cfg=cfg,
        gguf_path=eff_gguf,
        llama_server_bin=eff_srv,
        parallel_slots=parallel_slots,
    ) as gen:
        _run_local_v5_specs(gen, specs, terms=terms, out_map=out_map, restore_abstract=False)
        tps = (gen.total_gen_tokens / gen.total_gen_sec) if gen.total_gen_sec > 0 else 0.0
        _record_local_gen_stats(gen, gen_stats, "phase4b")
        print(
            f"  [Phase 4b/4] Local V5 processed {len(repair_items)}/{len(repair_items)} queued paras "
            f"({gen.total_gen_tokens} tok in {gen.total_gen_sec:.1f}s, {tps:.1f} tok/s)",
            flush=True,
        )

    return out_map


def _group_flagged_blocks(
    flagged_indices: list[int],
    flagged_windows: list[dict[str, Any]],
) -> list[list[int]]:
    """Group contiguous Zhuque-flagged paragraphs within the same red window into 2-3 para blocks."""
    allowed = set(flagged_indices)
    used: set[int] = set()
    blocks: list[list[int]] = []

    for win in flagged_windows:
        w_paras = sorted(i for i in (win.get("para_indices") or []) if i in allowed and i not in used)
        if not w_paras:
            continue
        # Split into contiguous runs of up to 3 paragraphs so block slots stay compact and faithful
        run: list[int] = []
        for idx in w_paras:
            if not run or (idx == run[-1] + 1 and len(run) < 3):
                run.append(idx)
            else:
                blocks.append(run)
                used.update(run)
                run = [idx]
        if run:
            blocks.append(run)
            used.update(run)

    for idx in sorted(allowed - used):
        blocks.append([idx])
    return blocks


def _generate_zhuque_targeted_ds_seeds(
    flagged_indices: list[int],
    flagged_windows: list[dict[str, Any]],
    results: list[dict[str, Any]],
    ds_client: DeepSeekClient,
    terms: list[str],
    round_idx: int,
    use_fact_critic: bool,
    fact_client: DeepSeekClient | None = None,
) -> dict[int, list[tuple[str, str]]]:
    """Generate fresh Zhuque-feedback-targeted DeepSeek seeds (window-block + single-para) for flagged paras ONLY."""
    seeds: dict[int, list[tuple[str, str]]] = {i: [] for i in flagged_indices}
    blocks = _group_flagged_blocks(flagged_indices, flagged_windows)
    block_prompt = ZHUQUE_TARGETED_BLOCK_PROMPT.format(round_idx=round_idx)
    single_prompt = ZHUQUE_TARGETED_SINGLE_PROMPTS[(round_idx - 1) % len(ZHUQUE_TARGETED_SINGLE_PROMPTS)]

    def _run_block(blk: list[int]) -> list[tuple[int, str, str]]:
        if len(blk) < 2:
            return []
        try:
            masked_parts: list[str] = []
            maps: dict[int, dict[str, str]] = {}
            for k, idx in enumerate(blk, start=1):
                # Anchor placeholders strictly to original author source with per-slot prefix so keys never collide
                m_src, mp = protect_with_placeholders(results[idx]["source"], terms=terms)
                scoped_mp: dict[str, str] = {}
                scoped_txt = m_src
                for ph, raw in mp.items():
                    sph = ph.replace("⟦", f"⟦P{k}_", 1)
                    scoped_txt = scoped_txt.replace(ph, sph)
                    scoped_mp[sph] = raw
                maps[k] = scoped_mp
                masked_parts.append(f"<<<P{k}>>>\n{scoped_txt}")
            joined_in = "\n\n".join(masked_parts)
            raw_out = ds_client.chat(
                messages=[
                    {"role": "system", "content": block_prompt},
                    {"role": "user", "content": joined_in},
                ],
                temperature=min(0.95, 0.80 + 0.06 * round_idx),
                top_p=0.92,
                max_tokens=min(2400, max(700, len(joined_in) * 2)),
            )
            parsed = _parse_block_slots(raw_out, len(blk))
            out_items: list[tuple[int, str, str]] = []
            for k, idx in enumerate(blk, start=1):
                if k in parsed and len(parsed[k]) >= 25:
                    restored, intact = restore_placeholders(parsed[k], maps[k])
                    restored = _restore_abstract_prefix(results[idx]["source"], normalize_cjk_punctuation(restored))
                    if intact and len(restored) >= 25:
                        out_items.append((idx, f"ds_zq_r{round_idx}_block", restored))
            return out_items
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"  [Phase 5b warn] block {blk} DeepSeek seed failed: {exc}", flush=True)
            return []

    def _run_single(idx: int) -> list[tuple[int, str, str]]:
        src = results[idx]["source"]
        cur = results[idx]["output"]
        try:
            m_src, mp = protect_with_placeholders(src, terms=terms)
            avoid_hint = f"\n（注意：禁止复写上一版被朱雀标红的开头“{cur[:18]}…”，必须换全新的句式与切入角度。）"
            raw_out = ds_client.chat(
                messages=[
                    {"role": "system", "content": BASE_SYSTEM_PROMPT},
                    {"role": "user", "content": f"{single_prompt}{avoid_hint}\n\n【待精修段落】\n{m_src}"},
                ],
                temperature=min(0.96, 0.82 + 0.06 * round_idx),
                top_p=0.92,
                max_tokens=min(980, max(320, int(len(m_src) * 2.0))),
            )
            restored, intact = restore_placeholders(_clean_llm_output(raw_out), mp)
            restored = _restore_abstract_prefix(src, normalize_cjk_punctuation(restored))
            if intact and len(restored) >= 25:
                return [(idx, f"ds_zq_r{round_idx}_single", restored)]
        except (RuntimeError, ValueError, OSError) as exc:
            print(f"  [Phase 5b warn] para #{idx+1:02d} DeepSeek seed failed: {exc}", flush=True)
        return []

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_run_block, b) for b in blocks if len(b) >= 2]
        futs.extend(pool.submit(_run_single, idx) for idx in flagged_indices)
        for fut in concurrent.futures.as_completed(futs):
            for idx, st_name, txt in fut.result():
                seeds[idx].append((st_name, txt))

    # Rank and pre-validate seeds against original author source
    ranked_seeds: dict[int, list[tuple[str, str]]] = {i: [] for i in flagged_indices}
    for idx in flagged_indices:
        src = results[idx]["source"]
        cur = results[idx]["output"]
        scored: list[tuple[tuple[int, int, float], str, str]] = []
        seen: set[str] = set()
        for st_name, txt in seeds.get(idx, []):
            if not txt or txt in seen or txt == cur:
                continue
            seen.add(txt)
            rig_ok = check_rigid_tokens(src, txt, terms=terms).passed
            leak = has_cjk_typography_leak(txt, source=src) or has_hallucinated_english_tokens(txt, source=src)
            det_ok, _, _, _ = run_deterministic_fact_guards(src, txt)
            c_cur = compute_copy_ratio(txt, [cur], n=13)
            fact_ok = True
            audit_cli = fact_client or ds_client
            if use_fact_critic and audit_cli is not None and rig_ok and not leak and det_ok:
                fa = audit_candidate_fidelity(src, txt, audit_cli, strict_high_risk=True)
                fact_ok = fa.audited and fa.factual_ok
            scored.append(((0 if (rig_ok and not leak and det_ok) else 1, 0 if fact_ok else 1, c_cur), st_name, txt))
        scored.sort(key=lambda x: x[0])
        ranked_seeds[idx] = [(st, t) for _, st, t in scored]
    return ranked_seeds


def _wash_flagged_with_local_v5(
    flagged_indices: list[int],
    results: list[dict[str, Any]],
    ds_seeds: dict[int, list[tuple[str, str]]],
    lora_dir: Path,
    cfg: dict[str, Any],
    terms: list[str],
    round_idx: int,
    engine_mode: str,
    local_backend: str = "auto",
    gguf_path: Path | None = None,
    llama_server_bin: Path | None = None,
    parallel_slots: int = 4,
    gen_stats: dict[str, Any] | None = None,
) -> dict[int, list[tuple[str, str]]]:
    """Wash ONLY Zhuque-flagged paragraphs through Local Qwen3-4B V5 in one compact VRAM pass."""
    out_map: dict[int, list[tuple[str, str]]] = {i: [] for i in flagged_indices}
    if not flagged_indices:
        return out_map
    if engine_mode == "api":
        return {i: list(ds_seeds.get(i, [])) for i in flagged_indices}

    eff_backend, eff_gguf, eff_srv = resolve_local_backend(
        requested=local_backend,
        gguf_path=gguf_path,
        llama_server_bin=llama_server_bin,
    )
    print(
        f"  [Phase 5b/5] Round {round_idx}: Local Qwen3-4B V5 ({eff_backend}) washing {len(flagged_indices)} Zhuque-flagged para(s)...",
        flush=True,
    )

    t_low = min(0.90, 0.74 + 0.05 * round_idx)
    t_hi = min(0.98, 0.84 + 0.05 * round_idx)

    specs: list[tuple[int, str, str, str, int, float, float, float]] = []
    for idx in flagged_indices:
        src = results[idx]["source"]
        seeds = ds_seeds.get(idx, [])[:2]
        if engine_mode == "cascade" and seeds:
            for s_rank, (st_name, seed_txt) in enumerate(seeds):
                temp = t_low if s_rank == 0 else t_hi
                specs.append((idx, f"zhuque_r{round_idx}_{st_name}_v5", seed_txt, src, 2, temp, 0.92, 1.08))
            specs.append((idx, f"zhuque_r{round_idx}_src_v5", src, src, 1, t_hi, 0.92, 1.08))
        else:
            specs.append((idx, f"zhuque_r{round_idx}_local_low", src, src, 2, t_low, 0.92, 1.08))
            specs.append((idx, f"zhuque_r{round_idx}_local_hi", src, src, 2, t_hi, 0.92, 1.08))

    with LocalV5Generator(
        backend=eff_backend,
        lora_dir=lora_dir,
        cfg=cfg,
        gguf_path=eff_gguf,
        llama_server_bin=eff_srv,
        parallel_slots=parallel_slots,
    ) as gen:
        _run_local_v5_specs(gen, specs, terms=terms, out_map=out_map, restore_abstract=True)
        tps = (gen.total_gen_tokens / gen.total_gen_sec) if gen.total_gen_sec > 0 else 0.0
        _record_local_gen_stats(gen, gen_stats, f"phase5b_r{round_idx}")
        print(
            f"  [Phase 5b/5] Round {round_idx} {gen.label}: {gen.total_gen_tokens} tok in {gen.total_gen_sec:.1f}s ({tps:.1f} tok/s)",
            flush=True,
        )

    return out_map


def _select_safe_zhuque_updates(
    flagged_indices: list[int],
    results: list[dict[str, Any]],
    cand_map: dict[int, list[tuple[str, str]]],
    proxy_path: Path,
    ds_client: DeepSeekClient | None,
    terms: list[str],
    preset: dict[str, Any],
    use_fact_critic: bool,
    engine_mode: str,
    round_idx: int,
    cfg_thresholds: dict[str, Any] | None = None,
    mode: str = "deep",
) -> dict[int, dict[str, Any]]:
    """Verify & select strictly factual, gate-passing, non-regressing V5-washed updates for Zhuque-flagged paragraphs."""
    updates: dict[int, dict[str, Any]] = {}
    if not flagged_indices:
        return updates

    thr = cfg_thresholds or {}
    nli_entail_min = float(thr.get("nli_entailment_min", 0.45))
    nli_contra_max = float(thr.get("nli_contradiction_max", 0.25))
    copy_src_max = float(thr.get("copy_13gram_source_max", 0.60))
    copy_ext_max = float(thr.get("copy_13gram_ext_max", 0.16))
    ppl_min = float(thr.get("ppl_min", 2.5))
    ppl_max = float(thr.get("ppl_max", 180.0))

    verifier = LocalAuxiliaryVerifier(
        proxy_dir=str(proxy_path),
        protected_terms=terms,
        bge_min=float(preset["bge_min"]),
        nli_entail_min=nli_entail_min,
        nli_contra_max=nli_contra_max,
        copy_src_max=copy_src_max,
        copy_ext_max=copy_ext_max,
        ppl_min=ppl_min,
        ppl_max=ppl_max,
    )
    try:
        for idx in flagged_indices:
            src = results[idx]["source"]
            cur_out = results[idx]["output"]
            cur_v5 = float(results[idx].get("final_v5_prob", 1.0))
            cur_joint = float(results[idx].get("final_joint_risk", 1.0))
            prev_text = results[idx - 1]["output"] if idx > 0 else ""

            raw_cands = cand_map.get(idx, [])
            dedup: list[tuple[str, int, str]] = []
            seen: set[str] = {cur_out}
            for st_name, txt in raw_cands:
                norm_t = _restore_abstract_prefix(src, normalize_cjk_punctuation(txt))
                if not norm_t or norm_t in seen:
                    continue
                if engine_mode == "cascade" and not _is_v5_washed_strategy(st_name):
                    continue
                seen.add(norm_t)
                dedup.append((st_name, round_idx + 2, norm_t))
            if not dedup:
                continue

            evals = verifier.evaluate_candidates(src, dedup)
            win_inputs = [(prev_text + "\n" + e.text) if prev_text else e.text for e in evals]
            win_probs = verifier.score_proxy(win_inputs)

            short_p = len(src.strip()) < 115
            min_bge = max(0.80, float(preset["bge_min"]) - 0.04) if short_p else float(preset["bge_min"])

            orig_p_i = float(results[idx].get("orig_v5_prob", cur_v5))
            tier_nli_cap = effective_nli_contra_max(
                orig_p_i,
                nli_contra_max,
                use_llm_fact_critic=bool(use_fact_critic and ds_client is not None),
            )
            eligible: list[tuple[float, float, float, CandidateEval, float, float]] = []
            for e, wp in zip(evals, win_probs):
                if not e.rigid_ok:
                    continue
                # R-09: Enforce strict factual/fluency gate & tiered NLI ceiling (aligned with Phase 4!)
                if short_p and not e.gate_passed and e.bge_sim >= min_bge:
                    non_bge_reasons = [r for r in e.gate_reasons if not r.startswith("low_bge:")]
                    if not non_bge_reasons:
                        e.gate_reasons = []
                        e.gate_passed = True
                if not e.gate_passed:
                    continue
                if e.bge_sim < min_bge or e.nli_entail < nli_entail_min or e.nli_contra > tier_nli_cap:
                    continue
                if has_cjk_typography_leak(e.text, source=src):
                    continue
                if has_spurious_cjk_punc_space(e.text):
                    continue
                if has_hallucinated_english_tokens(e.text, source=src):
                    continue
                if has_runon_comma_splice(e.text, source=src):
                    continue
                if has_word_stutter_or_broken_syntax(e.text, source=src):
                    continue
                det_ok, _, tone_pen, _ = run_deterministic_fact_guards(src, e.text)
                if not det_ok:
                    continue
                bu = compute_burstiness(e.text)
                cl = compute_cliche_stats(e.text)
                jr = round(
                    compute_v5_joint_risk(
                        e.v35_prob, wp, cl["cliche_per_100chars"], bu["burstiness_cv"], int(bu["sent_count"]), e.ppl
                    )
                    + tone_pen
                    + compute_nli_risk_penalty(e.nli_contra),
                    4,
                )
                # R-09: Prevent severe local V5/joint-risk regression against current accepted output
                if e.v35_prob > max(cur_v5 + 0.05, 0.25) or jr > max(cur_joint + 0.05, 0.30):
                    continue
                c_cur = compute_copy_ratio(e.text, [cur_out], n=13)
                # Prefer genuinely distinct rewrites that minimize V5 joint risk
                eligible.append((jr + 0.12 * c_cur, e.v35_prob, c_cur, e, wp, jr))

            if not eligible:
                continue
            eligible.sort(key=lambda x: (x[0], x[1], x[2]))

            for _, _, _, best_e, best_wp, best_jr in eligible[:4]:
                if use_fact_critic and ds_client is not None:
                    fa = audit_candidate_fidelity(
                        src,
                        best_e.text,
                        ds_client,
                        strict_high_risk=True,
                        two_stage_verify=(mode == "deep"),
                    )
                    if not (fa.audited and fa.factual_ok):
                        continue
                    fa_status = "zhuque_refined_v5" if fa.fully_clean else "tone_review"
                    fa_issue = fa.issue
                    strict_ok = bool(fa.audited and fa.strict_mode and fa.fully_clean)
                else:
                    fa_status = "unverified_local"
                    fa_issue = "OK"
                    strict_ok = False

                updates[idx] = {
                    "output": _restore_abstract_prefix(src, best_e.text),
                    "final_v5_prob": best_e.v35_prob,
                    "final_win_prob": round(float(best_wp), 4),
                    "final_joint_risk": best_jr,
                    "selected_strategy": best_e.strategy,
                    "bge_sim": best_e.bge_sim,
                    "nli_contra": best_e.nli_contra,
                    "rigid_ok": best_e.rigid_ok,
                    "gate_passed": best_e.gate_passed,
                    "burstiness_cv": best_e.burstiness_cv,
                    "ppl": best_e.ppl,
                    "status": f"zhuque_r{round_idx}_refined",
                    "fact_audit_status": fa_status,
                    "fact_audit_issue": fa_issue,
                    "strict_data_verified": strict_ok,
                    "zhuque_refined_round": round_idx,
                }
                break
    finally:
        del verifier
        free_gpu_memory()

    return updates


def run_zhuque_closed_loop_refinement(
    results: list[dict[str, Any]],
    initial_whole_doc: dict[str, Any],
    target_ai_pct: float,
    max_rounds: int,
    generate_updates_fn: Any,
    zhuque_score_fn: Any,
) -> dict[str, Any]:
    """Phase 5b: Closed-loop Tencent Zhuque targeted refinement with strict monotone rollback & early stopping.

    Only rewrites paragraphs mapped from Zhuque's `segment_labels` red windows (`label in (1, 2)` or `conf >= 0.5`).
    Green paragraphs remain untouched. Accepts a round ONLY if whole-doc Zhuque AI% strictly drops (or ties with lower
    confidence); otherwise rolls back cleanly to the previous best version.
    """
    from src.zhuque_eval import is_zhuque_monotone_improvement

    cur_metrics = dict(initial_whole_doc["final"])
    cur_flagged_windows = list(initial_whole_doc.get("flagged_windows") or [])
    cur_flagged_indices = list(initial_whole_doc.get("flagged_para_indices") or [])
    initial_ai_pct = float(cur_metrics["ai_pct"])

    history: list[dict[str, Any]] = [
        {
            "round": 0,
            "stage": "initial",
            "ai_pct": cur_metrics["ai_pct"],
            "human_pct": cur_metrics["human_pct"],
            "confidence": cur_metrics["confidence"],
            "flagged_para_count": len(cur_flagged_indices),
            "flagged_para_indices": list(cur_flagged_indices),
            "accepted": True,
        }
    ]

    if max_rounds <= 0 or initial_ai_pct <= target_ai_pct:
        return {
            "enabled": max_rounds > 0,
            "triggered": False,
            "target_ai_pct": target_ai_pct,
            "max_rounds": max_rounds,
            "rounds_executed": 0,
            "accepted_rounds": 0,
            "stop_reason": "disabled" if max_rounds <= 0 else "already_below_target",
            "last_error": "",
            "initial_ai_pct": initial_ai_pct,
            "final_ai_pct": initial_ai_pct,
            "refined_para_indices": [],
            "history": history,
            "final_metrics": cur_metrics,
            "final_flagged_windows": cur_flagged_windows,
            "final_flagged_para_indices": cur_flagged_indices,
            "any_accepted": False,
            "changed_indices": [],
        }

    accepted_rounds = 0
    rounds_executed = 0
    changed_indices: set[int] = set()
    stop_reason = "max_rounds_reached"

    for round_idx in range(1, max_rounds + 1):
        # Target ONLY flagged, non-formula paragraphs so green sections stay untouched
        target_indices = [
            i for i in cur_flagged_indices if 0 <= i < len(results) and not _is_formula_dominant(results[i]["source"])
        ]
        if not target_indices:
            stop_reason = "no_flagged_paras"
            break

        rounds_executed += 1
        print(
            f"[Phase 5b/5] Zhuque Closed-Loop Round {round_idx}/{max_rounds}: "
            f"whole-doc AIGC={cur_metrics['ai_pct']:.1f}% > {target_ai_pct:.1f}% | targeting {len(target_indices)} flagged para(s) {[i + 1 for i in target_indices]}",
            flush=True,
        )

        updates: dict[int, dict[str, Any]] = generate_updates_fn(round_idx, target_indices, cur_flagged_windows, results)
        if not updates:
            history.append(
                {
                    "round": round_idx,
                    "stage": "no_safe_candidates",
                    "ai_pct": cur_metrics["ai_pct"],
                    "human_pct": cur_metrics["human_pct"],
                    "confidence": cur_metrics["confidence"],
                    "targeted_para_count": len(target_indices),
                    "updated_para_count": 0,
                    "accepted": False,
                    "rolled_back": False,
                }
            )
            stop_reason = "no_safe_candidates"
            break

        trial_texts = [updates[i]["output"] if i in updates else results[i]["output"] for i in range(len(results))]
        score_res = zhuque_score_fn(trial_texts)
        if not score_res.get("ok"):
            last_error = str(score_res.get("error", "") or "")
            history.append(
                {
                    "round": round_idx,
                    "stage": "zhuque_api_stopped",
                    "ai_pct": cur_metrics["ai_pct"],
                    "human_pct": cur_metrics["human_pct"],
                    "confidence": cur_metrics["confidence"],
                    "targeted_para_count": len(target_indices),
                    "updated_para_count": len(updates),
                    "accepted": False,
                    "rolled_back": False,
                    "api_failed": True,
                    "error": last_error,
                }
            )
            stop_reason = str(score_res.get("status", "api_error"))
            break

        trial_metrics = score_res["metrics"]
        trial_flagged = score_res["flagged"]
        improved = is_zhuque_monotone_improvement(cur_metrics, trial_metrics)
        drop_pct = round(cur_metrics["ai_pct"] - trial_metrics["ai_pct"], 2)

        if improved:
            for idx, upd in updates.items():
                results[idx].update(upd)
            changed_indices.update(updates.keys())
            accepted_rounds += 1
            cur_metrics = dict(trial_metrics)
            cur_flagged_windows = list(trial_flagged.get("flagged_windows") or [])
            cur_flagged_indices = list(trial_flagged.get("flagged_para_indices") or [])

            history.append(
                {
                    "round": round_idx,
                    "stage": "refined",
                    "ai_pct": cur_metrics["ai_pct"],
                    "human_pct": cur_metrics["human_pct"],
                    "confidence": cur_metrics["confidence"],
                    "drop_ai_pct": drop_pct,
                    "targeted_para_count": len(target_indices),
                    "updated_para_count": len(updates),
                    "updated_para_indices": sorted(updates.keys()),
                    "flagged_para_count": len(cur_flagged_indices),
                    "accepted": True,
                    "rolled_back": False,
                }
            )
            print(
                f"  [Phase 5b/5] Round {round_idx} ACCEPTED: AIGC -> {cur_metrics['ai_pct']:.1f}% "
                f"(drop {drop_pct:+.1f}%, Human {cur_metrics['human_pct']:.1f}%, updated {len(updates)} paras)",
                flush=True,
            )

            if cur_metrics["ai_pct"] <= target_ai_pct:
                stop_reason = "target_reached"
                break
            if drop_pct < 2.0 and round_idx < max_rounds and drop_pct < 0.8:
                stop_reason = "marginal_gain"
                break
        else:
            history.append(
                {
                    "round": round_idx,
                    "stage": "monotonic_rollback",
                    "ai_pct": cur_metrics["ai_pct"],
                    "trial_ai_pct": trial_metrics["ai_pct"],
                    "human_pct": cur_metrics["human_pct"],
                    "confidence": cur_metrics["confidence"],
                    "targeted_para_count": len(target_indices),
                    "updated_para_count": len(updates),
                    "accepted": False,
                    "rolled_back": True,
                }
            )
            print(
                f"  [Phase 5b/5] Round {round_idx} ROLLED BACK (monotonic guard): "
                f"trial {trial_metrics['ai_pct']:.1f}% did not beat {cur_metrics['ai_pct']:.1f}%",
                flush=True,
            )
            stop_reason = "monotonic_rollback"
            break

    return {
        "enabled": True,
        "triggered": True,
        "target_ai_pct": target_ai_pct,
        "max_rounds": max_rounds,
        "rounds_executed": rounds_executed,
        "accepted_rounds": accepted_rounds,
        "stop_reason": stop_reason,
        "last_error": next((h.get("error", "") for h in reversed(history) if h.get("error")), ""),
        "initial_ai_pct": initial_ai_pct,
        "final_ai_pct": cur_metrics["ai_pct"],
        "refined_para_indices": sorted(changed_indices),
        "history": history,
        "final_metrics": cur_metrics,
        "final_flagged_windows": cur_flagged_windows,
        "final_flagged_para_indices": cur_flagged_indices,
        "any_accepted": accepted_rounds > 0,
        "changed_indices": sorted(changed_indices),
    }


def render_inline_diff_html(src: str, dst: str) -> str:
    """Produce clean character-level red-strike / green-insert HTML diff."""
    sm = difflib.SequenceMatcher(None, src, dst)
    parts: list[str] = []
    for op, i1, i2, j1, j2 in sm.get_opcodes():
        if op == "equal":
            parts.append(_html.escape(src[i1:i2]))
        elif op == "delete":
            parts.append(f'<del class="d-del">{_html.escape(src[i1:i2])}</del>')
        elif op == "insert":
            parts.append(f'<ins class="d-ins">{_html.escape(dst[j1:j2])}</ins>')
        elif op == "replace":
            parts.append(f'<del class="d-del">{_html.escape(src[i1:i2])}</del>')
            parts.append(f'<ins class="d-ins">{_html.escape(dst[j1:j2])}</ins>')
    return "".join(parts)


def write_html_diff_report(
    html_path: Path,
    title: str,
    summary: dict[str, Any],
    results: list[dict[str, Any]],
) -> None:
    rows_html = []
    for r in results:
        diff_h = render_inline_diff_html(r["source"], r["output"]) if r["output"] != r["source"] else _html.escape(r["output"])
        delta = r["final_v5_prob"] - r["orig_v5_prob"]
        badge_cls = "ok" if r["final_v5_prob"] < 0.35 else ("mid" if r["final_v5_prob"] < 0.60 else "hi")
        fa_st = str(r.get("fact_audit_status", "pass"))
        fa_issue = str(r.get("fact_audit_issue", "OK"))
        strict_ok = bool(r.get("strict_data_verified", False))
        p4b_tag = str(r.get("phase4b_reason", ""))
        if fa_st in ("pass", "repaired_v5", "rescued_v5", "washed_v5", "zhuque_refined_v5", "kept_original"):
            fa_cls = "ok"
            if fa_st == "zhuque_refined_v5":
                zr = r.get("zhuque_refined_round", 1)
                fa_lbl = f"朱雀第{zr}轮靶向精修+数据核验 PASS" if strict_ok else f"朱雀第{zr}轮靶向精修 PASS"
            elif fa_st == "repaired_v5":
                fa_lbl = "事实精修+数据核验 PASS" if strict_ok else "事实精修 PASS"
            elif fa_st == "rescued_v5":
                fa_lbl = "高风险防漏改+数据核验 PASS" if strict_ok else "高风险防漏改 PASS"
            elif fa_st == "washed_v5":
                fa_lbl = "V5强制洗指纹+数据核验 PASS" if strict_ok else "V5强制洗指纹 PASS"
            elif strict_ok and r["output"] != r["source"]:
                fa_lbl = "高风险数据核验 PASS"
            else:
                fa_lbl = "事实核验 PASS"
        elif fa_st == "unverified_local":
            fa_cls = "sec"
            fa_lbl = "离线确定性门禁 PASS"
        else:
            fa_cls = "mid" if fa_st == "tone_review" else "hi"
            fa_lbl = f"复核提示: {fa_issue[:28]}"
        if p4b_tag == "unwashed_api_winner_kept_api":
            fa_lbl = f"{fa_lbl} (API兜底)"
        rows_html.append(
            f"""<div class="card">
  <div class="card-head">
    <span class="idx">段落 #{r['body_idx']+1:02d}</span>
    <span class="sec">{_html.escape(r.get('section', '')[:28])}</span>
    <span class="tag">{_html.escape(r['selected_strategy'])}</span>
    <span class="pill {badge_cls}">V5: {r['orig_v5_prob']:.3f} &rarr; <b>{r['final_v5_prob']:.3f}</b> ({delta:+.3f})</span>
    <span class="pill {fa_cls}">{_html.escape(fa_lbl)}</span>
    <span class="meta">窗口V5={r['final_win_prob']:.3f} | BGE={r['bge_sim']:.3f} | NLI矛盾={r['nli_contra']:.3f} | 刚性={'PASS' if r['rigid_ok'] else 'FAIL'}</span>
  </div>
  <div class="diff-box">{diff_h}</div>
</div>"""
        )

    audited_rw = int(summary.get("fact_audited_rewritten_count", summary.get("fact_audited_count", 0)) or 0)
    clean_cnt = int(summary.get("fact_verified_clean_count", summary.get("fact_verified_pass_count", 0)) or 0)
    tone_cnt = int(summary.get("fact_tone_review_count", 0) or 0)
    clean_rate = summary.get("fact_verified_clean_rate")
    if audited_rw > 0 and clean_rate is not None:
        fact_rate_disp = f"{float(clean_rate):.1%} ({clean_cnt}/{audited_rw}" + (f", 语气复核 {tone_cnt})" if tone_cnt > 0 else ")")
    else:
        fact_rate_disp = "未核验(0段审计)"

    rw_cnt = int(summary.get("rewritten_count", 0) or 0)
    rw_rigid = summary.get("rewritten_rigid_ok_rate")
    rigid_disp = f"{float(rw_rigid):.1%} (改写{rw_cnt}段)" if (rw_cnt > 0 and rw_rigid is not None) else "N/A(0段改写)"
    rw_bge = summary.get("rewritten_mean_bge_sim")
    bge_disp = f"{float(rw_bge):.3f}" if (rw_cnt > 0 and rw_bge is not None) else f"{float(summary.get('mean_bge_sim', 0.0)):.3f}"

    zq_info = summary.get("zhuque_eval") or {}
    zq_ref_info = zq_info.get("refinement") or {}
    zq_err_msg = str(zq_info.get("error") or zq_ref_info.get("last_error") or "").strip()
    zq_banner = ""
    if zq_info.get("whole_doc"):
        wd = zq_info["whole_doc"]
        ref_info = zq_ref_info
        traj_html = ""
        if ref_info.get("triggered"):
            pts = [f"原稿 {wd['orig']['ai_pct']:.1f}%"]
            for h in ref_info.get("history") or []:
                if h.get("round") == 0:
                    pts.append(f"初轮 {h['ai_pct']:.1f}%")
                elif h.get("accepted"):
                    pts.append(f"朱雀闭环第{h['round']}轮 {h['ai_pct']:.1f}%")
                elif h.get("api_failed") or h.get("stage") == "zhuque_api_stopped":
                    err_s = _html.escape(str(h.get("error") or "接口异常")[:40])
                    pts.append(f'<span style="color:#b42348;">第{h["round"]}轮检测中断({err_s})</span>')
                elif h.get("rolled_back"):
                    pts.append(f"第{h['round']}轮未降已安全回滚")
            traj_html = f'<div style="margin-top:6px;font-size:12.5px;">闭环精修轨迹（目标 &le;{ref_info.get("target_ai_pct", 30):.0f}%）：<b>{" &rarr; ".join(pts)}</b></div>'
        zq_banner = (
            f'<div class="zq-banner"><b>腾讯朱雀官方整篇检测（is_merge=true）</b>：'
            f'AIGC 占比 <b>{wd["orig"]["ai_pct"]:.1f}%</b> &rarr; <b class="ok-txt">{wd["final"]["ai_pct"]:.1f}%</b> '
            f'（人工占比 {wd["orig"]["human_pct"]:.1f}% &rarr; <b>{wd["final"]["human_pct"]:.1f}%</b>，'
            f'AI 置信度 {wd["orig"]["confidence"]:.4f} &rarr; <b>{wd["final"]["confidence"]:.4f}</b>）{traj_html}</div>'
        )
        # R-22: Always surface closed-loop/partial errors even when initial whole_doc succeeded!
        if zq_err_msg:
            zq_banner += f'<div class="zq-banner warn"><b>朱雀闭环/检测异常提示</b>：{_html.escape(zq_err_msg)}</div>'
    elif zq_info.get("partial_orig_whole"):
        po = zq_info["partial_orig_whole"]
        zq_banner = (
            f'<div class="zq-banner warn"><b>腾讯朱雀部分结果</b>：原稿整篇 AIGC <b>{po["ai_pct"]:.1f}%</b>'
            f'（置信度 {po["confidence"]:.4f}），但终稿检测失败：{_html.escape(zq_err_msg or "接口异常")}</div>'
        )
    elif zq_info.get("enabled") and zq_err_msg:
        zq_banner = f'<div class="zq-banner warn">腾讯朱雀检测提示：{_html.escape(zq_err_msg)}</div>'

    page = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"/>
<title>Sinphony Paper 审核报告 - {_html.escape(title)}</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;background:#fff9fa;color:#2d2327;margin:0;padding:24px;line-height:1.75}}
.wrap{{max-width:1100px;margin:0 auto}}
.hero{{background:#fff;border-radius:16px;padding:22px 26px;box-shadow:0 8px 28px rgba(232,121,155,.08);margin-bottom:20px;border:1px solid #f6dfe5}}
.hero h1{{margin:0 0 14px;font-size:20px;color:#2d2327}}
.brand{{color:#d96287;font-weight:700}}
.zq-banner{{background:#fdecf1;border:1px solid #f5c6d4;color:#6e2c41;border-radius:10px;padding:10px 14px;margin-bottom:14px;font-size:14px}}
.zq-banner.warn{{background:#fff4e5;border-color:#f5d5a7;color:#8a4f0e}}
.ok-txt{{color:#166534}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}
.kpi{{background:#fff6f8;border:1px solid #f6dfe5;border-radius:10px;padding:12px}}
.kpi .lbl{{font-size:12px;color:#7a636b}}
.kpi .val{{font-size:19px;font-weight:700;margin-top:4px;color:#2d2327}}
.card{{background:#fff;border-radius:12px;padding:15px 18px;margin-bottom:14px;box-shadow:0 4px 16px rgba(232,121,155,.05);border:1px solid #f6dfe5}}
.card-head{{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px;font-size:13px}}
.idx{{font-weight:700;color:#d96287}}
.sec{{color:#7a636b;background:#fff3f6;padding:2px 8px;border-radius:6px}}
.tag{{background:#fdecf1;color:#9d375a;padding:2px 8px;border-radius:6px;font-family:monospace;font-size:12px}}
.pill{{padding:2px 8px;border-radius:6px;font-size:12px}}
.pill.ok{{background:#e7f7ee;color:#1d7a4c}}
.pill.mid{{background:#fff4e5;color:#9a5b13}}
.pill.hi{{background:#fde8ec;color:#b42348}}
.meta{{color:#7a636b;font-size:12px;margin-left:auto}}
.diff-box{{font-size:15px;white-space:pre-wrap}}
del.d-del{{background:#fde8ec;color:#b42348;text-decoration:line-through;padding:0 2px;border-radius:3px}}
ins.d-ins{{background:#e7f7ee;color:#166534;text-decoration:none;padding:0 2px;border-radius:3px}}
</style></head><body><div class="wrap">
<div class="hero">
  <h1><span class="brand">Sinphony Paper</span> 逐段 Diff 审核报告：{_html.escape(title)}</h1>
  {zq_banner}
  <div class="grid">
    <div class="kpi"><div class="lbl">单段 V5 风险均值</div><div class="val">{summary['orig_v5_mean']:.3f} &rarr; {summary['final_v5_mean']:.3f}</div></div>
    <div class="kpi"><div class="lbl">两段滑窗 V5 均值</div><div class="val">{summary['orig_2para_win_mean']:.3f} &rarr; {summary['final_2para_win_mean']:.3f}</div></div>
    <div class="kpi"><div class="lbl">改写段数据锁 / 严格核验洁净率</div><div class="val" style="font-size:15px">{rigid_disp} / {fact_rate_disp}</div></div>
    <div class="kpi"><div class="lbl">改写段 BGE 语义 / 排版泄露</div><div class="val">{bge_disp} / {summary['ascii_cjk_punc_leaks']}</div></div>
  </div>
</div>
{"".join(rows_html)}
</div></body></html>"""
    html_path.write_text(page, encoding="utf-8")


def infer_model_version(gguf_p: Path | None, lora_arg: str | None, eng: str) -> str:
    """Infer normalized model version tag (e.g. 'v5', 'v6', 'v6.2', 'v6.4-ckpt50', 'api', or 'unknown') from active weights."""
    if eng == "api":
        return "api"
    probe = f"{gguf_p.name if gguf_p else ''} {lora_arg or ''}".lower()
    m_ckpt = re.search(r"(?:^|[_\-/\\\s])v(\d)[._]?(\d)[_\-]ckpt(\d+)(?:[_\-./\\\s]|$)", probe)
    if m_ckpt:
        return f"v{m_ckpt.group(1)}.{m_ckpt.group(2)}-ckpt{m_ckpt.group(3)}"
    m = re.search(r"(?:^|[_\-/\\\s])v(\d+)[._](\d+)(?:[_\-./\\\s]|$)", probe)
    if m:
        return f"v{m.group(1)}.{m.group(2)}"
    m = re.search(r"(?:^|[_\-/\\\s])v(\d)(\d)(?:[_\-./\\\s]|$)", probe)
    if m:
        return f"v{m.group(1)}.{m.group(2)}"
    m = re.search(r"(?:^|[_\-/\\\s])v(\d+)(?:[_\-./\\\s]|$)", probe)
    if m:
        return f"v{m.group(1)}"
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Sinphony Paper v1.6.2 (V5 Clean Default + v6.7.1 Hardening + GGUF + Zhuque Closed-Loop) .docx/.pdf De-AIGC CLI")
    parser.add_argument("--input", type=str, required=True, help="Input .docx or .pdf file path")
    parser.add_argument("--output", type=str, required=True, help="Output rewritten .docx file path")
    parser.add_argument("--report-prefix", type=str, default="", help="Output prefix for QA & HTML diff reports")
    parser.add_argument("--mode", choices=["conservative", "balanced", "deep"], default="deep")
    parser.add_argument("--engine", choices=["cascade", "local", "api"], default="cascade")
    parser.add_argument("--proxy-dir", type=str, default="", help=f"Proxy detector dir (default: {DEFAULT_PROXY_REL}; experimental V6: {EXPERIMENTAL_PROXY_REL})")
    parser.add_argument("--local-lora", type=str, default="", help=f"Local LoRA dir (default: {DEFAULT_LORA_REL}; experimental V6.4-ckpt50: {EXPERIMENTAL_LORA_REL})")
    parser.add_argument(
        "--local-backend",
        choices=["auto", "llama_cpp", "transformers"],
        default="auto",
        help="Local Qwen3-4B V5 backend: auto (prefer GGUF llama.cpp when ready) | llama_cpp | transformers",
    )
    parser.add_argument("--gguf-path", type=str, default="", help="Optional path to quantized V5 GGUF file")
    parser.add_argument("--llama-parallel", type=int, default=4, help="Parallel continuous-batching slots for llama-server (default: 4)")
    parser.add_argument("--budget-tokens", type=int, default=5_000_000)
    parser.add_argument("--resume", action="store_true", help="Resume from <report-prefix>_stage_cache.json if present")
    parser.add_argument(
        "--zhuque-eval",
        choices=["off", "merge", "full"],
        default="off",
        help="Optional official Tencent Zhuque before/after evaluation: off | merge (whole-doc, 2 calls) | full (whole-doc + per-para)",
    )
    parser.add_argument("--zhuque-budget", type=int, default=60_000, help="Hard token cap for Zhuque API evaluation")
    parser.add_argument(
        "--zhuque-target-pct",
        type=float,
        default=30.0,
        help="Target whole-doc Zhuque AIGC%% threshold; if exceeded, automatically refine flagged windows (default: 30.0)",
    )
    parser.add_argument(
        "--zhuque-max-rounds",
        type=int,
        default=2,
        help="Max closed-loop Zhuque-guided refinement rounds when whole-doc AIGC exceeds --zhuque-target-pct (0=off, default: 2)",
    )
    parser.add_argument(
        "--no-fact-check",
        action="store_true",
        help="Disable Read-Only DeepSeek Fact Critic (deterministic polarity/acronym/typography guards remain active)",
    )
    parser.add_argument(
        "--fact-critic-model",
        choices=["deepseek-chat", "deepseek-reasoner"],
        default="deepseek-chat",
        help="Model used for Read-Only Fact Critic (default: deepseek-chat; deepseek-reasoner for maximum precision)",
    )
    args = parser.parse_args()

    from docx import Document

    t0 = time.perf_counter()
    preset = MODE_PRESETS[args.mode]
    orig_input_path = Path(args.input)
    in_path = orig_input_path
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_prefix = Path(args.report_prefix) if args.report_prefix else out_path.with_suffix("")
    stage_cache_path = Path(str(rep_prefix) + "_stage_cache.json")

    # Native PDF support: auto-convert structured single-column Chinese academic PDF -> clean .docx
    if in_path.suffix.lower() == ".pdf":
        from scripts.pdf_to_clean_docx import convert_pdf_to_docx

        converted_docx = out_path.parent / f"{in_path.stem}_原稿转换.docx"
        conv_stats = convert_pdf_to_docx(in_path, converted_docx)
        print(f"[PDF->DOCX] Converted {in_path.name} -> {converted_docx.name} | {conv_stats}", flush=True)
        in_path = converted_docx

    cfg = load_config()
    terms = cfg.get("protected_terms", [])

    # Extract editable body paragraphs while tracking section headings, References/Acknowledgements, AND cross-para Word fields (R-12)!
    doc = Document(str(in_path))
    body_items: list[dict[str, Any]] = []
    cur_sec = "正文"
    in_references = False
    open_field_depth = 0
    for p_idx, p in enumerate(doc.paragraphs):
        fld_delta = _count_fldchar_depth_delta(p)
        in_cross_field = open_field_depth > 0
        open_field_depth = max(0, open_field_depth + fld_delta)
        txt = (p.text or "").strip()
        if not txt:
            continue
        if _is_ref_section_header(txt):
            in_references = True
            cur_sec = txt[:35]
            continue
        if _is_heading_paragraph(p):
            cur_sec = txt[:35]
            continue
        if _is_editable_body(p, in_references=in_references, in_cross_para_field=in_cross_field):
            is_vip_hi = bool(_VIP_HIGH_WEIGHT_HEADING_RE.search(cur_sec) or txt.startswith("摘要"))
            body_items.append(
                {
                    "doc_para_idx": p_idx,
                    "text": txt,
                    "section": cur_sec,
                    "vip_high_weight": is_vip_hi,
                }
            )

    texts = [it["text"] for it in body_items]
    resolved_proxy_rel = resolve_default_proxy_rel(args.proxy_dir, PROJECT_ROOT)
    resolved_lora_rel = resolve_default_lora_rel(args.local_lora, PROJECT_ROOT)
    proxy_path = Path(resolved_proxy_rel) if Path(resolved_proxy_rel).is_absolute() else (PROJECT_ROOT / resolved_proxy_rel)
    lora_path = Path(resolved_lora_rel) if Path(resolved_lora_rel).is_absolute() else (PROJECT_ROOT / resolved_lora_rel)
    args.proxy_dir = resolved_proxy_rel
    args.local_lora = resolved_lora_rel
    custom_gguf = Path(args.gguf_path) if args.gguf_path else None
    if args.engine != "api":
        eff_local_backend, eff_gguf_path, eff_llama_bin = resolve_local_backend(
            requested=args.local_backend,
            gguf_path=custom_gguf,
        )
    else:
        eff_local_backend, eff_gguf_path, eff_llama_bin = ("api", None, None)

    model_version = infer_model_version(eff_gguf_path, args.local_lora, args.engine)
    release_version_tag = (
        "v1.6.2-V5-zhuque-closed-loop"
        if model_version == "v5"
        else f"v1.6.2-{model_version.upper()}-zhuque-closed-loop"
    )
    pipeline_code_sha256 = compute_pipeline_code_sha256()
    input_sha256 = hashlib.sha256(in_path.read_bytes()).hexdigest() if in_path.is_file() else ""

    # Graceful empty-body guard (prevents StatisticsError on image-only PDFs or table-only docs)
    if not texts:
        print(f"[WARN] No editable body paragraphs (>=55 chars) found in {in_path.name}; saving untouched copy.", flush=True)
        doc.save(str(out_path))
        empty_summary = {
            "release_version": release_version_tag,
            "model_version": model_version,
            "pipeline_gate_version": PIPELINE_GATE_VERSION,
            "pipeline_code_sha256": pipeline_code_sha256,
            "input_sha256": input_sha256,
            "proxy_dir": _normalize_repo_rel(args.proxy_dir),
            "local_lora": _normalize_repo_rel(args.local_lora),
            "mode": args.mode,
            "engine": args.engine,
            "fact_check_enabled": False,
            "original_input": str(orig_input_path),
            "input": str(in_path),
            "output": str(out_path),
            "n_paras": 0,
            "rewritten_count": 0,
            "skipped_green_count": 0,
            "rigid_ok_rate": 1.0,
            "gate_passed_rate": 1.0,
            "fact_audited_count": 0,
            "fact_verified_pass_rate": None,
            "fact_audit_pass_rate": None,
            "output_fact_accuracy_rate": None,
            "fact_reverted_count": 0,
            "ascii_cjk_punc_leaks": 0,
            "orig_v5_mean": 0.0,
            "final_v5_mean": 0.0,
            "orig_2para_win_mean": 0.0,
            "final_2para_win_mean": 0.0,
            "mean_bge_sim": 1.0,
            "mean_nli_contra": 0.0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
        Path(str(rep_prefix) + "_qa.json").write_text(
            json.dumps({"summary": empty_summary, "paragraphs": []}, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        write_html_diff_report(Path(str(rep_prefix) + "_diff_report.html"), orig_input_path.name, empty_summary, [])
        return

    # Phase 1: Scan all paragraphs + 2-para windows with V5 Clean Dual Proxy (batched bf16!)
    print(f"[Phase 1/4] Scanning {in_path.name} ({len(texts)} body paras) with V5 Clean Proxy...", flush=True)
    scan_proxy = ProxyDetectorScorer(str(proxy_path))
    orig_probs = scan_proxy.predict_ai_probs(texts)
    orig_wins = [texts[i] + "\n" + texts[i + 1] for i in range(len(texts) - 1)]
    orig_win_probs = scan_proxy.predict_ai_probs(orig_wins) if orig_wins else []
    del scan_proxy
    free_gpu_memory()

    target_mask = [False] * len(texts)
    for i, p in enumerate(orig_probs):
        eff_skip = max(0.01, preset["skip_threshold"] - (0.06 if body_items[i]["vip_high_weight"] else 0.0))
        if p >= eff_skip:
            target_mask[i] = True
    for i, wp in enumerate(orig_win_probs):
        if wp >= 0.45:
            target_mask[i] = True
            target_mask[i + 1] = True

    print(
        f"[Phase 1/4] orig_v5_mean={statistics.mean(orig_probs):.4f} | "
        f"orig_2para_win={(statistics.mean(orig_win_probs) if orig_win_probs else 0.0):.4f} | "
        f"targets={sum(target_mask)}/{len(texts)}",
        flush=True,
    )

    stage_cache: dict[str, Any] = {}
    if args.resume and stage_cache_path.exists():
        try:
            loaded = json.loads(stage_cache_path.read_text(encoding="utf-8"))
            if (
                loaded.get("n_paras") == len(texts)
                and loaded.get("engine") == args.engine
                and loaded.get("mode") == args.mode
                and loaded.get("local_backend", eff_local_backend) == eff_local_backend
            ):
                stage_cache = loaded
                print(f"[Resume] Loaded stage cache from {stage_cache_path.name}", flush=True)
        except Exception:
            stage_cache = {}

    local_gen_stats: dict[str, Any] = {
        "backend": eff_local_backend,
        "gguf": eff_gguf_path.name if eff_gguf_path else None,
        "total_gen_tokens": 0,
        "total_gen_sec": 0.0,
        "tokens_per_sec": 0.0,
        "skipped_overlong_count": 0,
        "tokenize_error_skips": 0,
        "phases": {},
    }

    from src.deepseek_client import _load_dotenv_key as _load_ds_key_for_fact

    has_ds_key_for_fact = bool(_load_ds_key_for_fact())
    use_llm_fact_critic = (not args.no_fact_check) and (
        args.engine in ("cascade", "api") or has_ds_key_for_fact
    )
    ds_client: DeepSeekClient | None = (
        DeepSeekClient(model="deepseek-chat", max_tokens_budget=args.budget_tokens)
        if (args.engine in ("cascade", "api") or (use_llm_fact_critic and args.fact_critic_model == "deepseek-chat"))
        else None
    )
    fact_critic_client: DeepSeekClient | None = (
        ds_client
        if (use_llm_fact_critic and args.fact_critic_model == "deepseek-chat" and ds_client is not None)
        else (
            DeepSeekClient(model=args.fact_critic_model, max_tokens_budget=args.budget_tokens)
            if use_llm_fact_critic
            else None
        )
    )

    # Phase 2: Multi-Seed DeepSeek Block-Aware Structural Pass + Pre-Wash Anti-Verbatim Gate (0% GPU)
    ds_cands: dict[int, list[tuple[str, str]]] = {i: [] for i in range(len(texts))}
    if args.engine in ("cascade", "api") and ds_client is not None:
        if "ds_cands" in stage_cache:
            ds_cands = {int(k): [tuple(x) for x in v] for k, v in stage_cache["ds_cands"].items()}
            print(f"[Phase 2/4] Resumed DeepSeek multi-seed cache ({len(ds_cands)} paras)", flush=True)
        else:
            ds_cands = run_block_deepseek_pass(
                body_items=body_items,
                target_mask=target_mask,
                orig_probs=orig_probs,
                ds_client=ds_client,
                terms=terms,
                block_short_chars=preset["block_short_chars"],
                use_fact_critic=use_llm_fact_critic,
            )
            stage_cache.update(
                {
                    "n_paras": len(texts),
                    "engine": args.engine,
                    "mode": args.mode,
                    "local_backend": eff_local_backend,
                    "ds_cands": {str(k): v for k, v in ds_cands.items()},
                }
            )
            stage_cache_path.write_text(json.dumps(stage_cache, ensure_ascii=False), encoding="utf-8")

    # Phase 3: Local Qwen3-4B V5 Clean De-Fingerprinting Pass (Direct + Multi-Seed Cascade!)
    if "local_cands" in stage_cache:
        local_cands = {int(k): [tuple(x) for x in v] for k, v in stage_cache["local_cands"].items()}
        print(f"[Phase 3/4] Resumed Local V5 candidate cache ({len(local_cands)} paras)", flush=True)
    else:
        local_cands = run_local_v5_defingerprint_pass(
            body_items=body_items,
            target_mask=target_mask,
            orig_probs=orig_probs,
            ds_cands=ds_cands,
            lora_dir=lora_path,
            cfg=cfg,
            terms=terms,
            local_cands=preset["local_cands"],
            engine_mode=args.engine,
            local_backend=eff_local_backend,
            gguf_path=eff_gguf_path,
            llama_server_bin=eff_llama_bin,
            parallel_slots=args.llama_parallel,
            gen_stats=local_gen_stats,
        )
        stage_cache.update(
            {
                "n_paras": len(texts),
                "engine": args.engine,
                "mode": args.mode,
                "local_backend": eff_local_backend,
                "local_cands": {str(k): v for k, v in local_cands.items()},
            }
        )
        stage_cache_path.write_text(json.dumps(stage_cache, ensure_ascii=False), encoding="utf-8")

    # Phase 4: Joint Single-Para + 2-Para Window Verification, Non-Rebound Fact Audit & Selection (~2.7 GB VRAM)
    fact_client = fact_critic_client if use_llm_fact_critic else None
    print(
        "[Phase 4/4] Joint verification (Batched V5 Single+Window + 100% Rigid + Adaptive Short-Gate + Clean CJK + "
        f"v1.5 HighRiskDataGuard[llm={use_llm_fact_critic}])...",
        flush=True,
    )
    cfg_thr = cfg.get("thresholds") or {}
    # R-16: Respect `thresholds.bge_similarity_min` live from YAML config (with mode offsets: deep -0.01, balanced 0, conservative +0.04)
    base_cfg_bge = float(cfg_thr.get("bge_similarity_min", 0.86))
    mode_bge_delta = {"deep": -0.01, "balanced": 0.0, "conservative": 0.04}.get(args.mode, 0.0)
    eff_preset_bge_min = round(max(0.70, min(0.96, base_cfg_bge + mode_bge_delta)), 4)
    preset = dict(preset)
    preset["bge_min"] = eff_preset_bge_min

    verifier = LocalAuxiliaryVerifier(
        proxy_dir=proxy_path,
        protected_terms=terms,
        bge_min=float(preset["bge_min"]),
        nli_entail_min=float(cfg_thr.get("nli_entailment_min", 0.45)),
        nli_contra_max=float(cfg_thr.get("nli_contradiction_max", 0.25)),
        copy_src_max=float(cfg_thr.get("copy_13gram_source_max", 0.60)),
        copy_ext_max=float(cfg_thr.get("copy_13gram_ext_max", 0.16)),
        ppl_min=float(cfg_thr.get("ppl_min", 2.5)),
        ppl_max=float(cfg_thr.get("ppl_max", 180.0)),
    )

    def _is_short_para(src_txt: str) -> bool:
        return len(src_txt.strip()) < 115

    def _effective_bge_min(src_txt: str) -> float:
        return max(0.80, preset["bge_min"] - 0.04) if _is_short_para(src_txt) else preset["bge_min"]

    def _score_cand_list(
        src_txt: str,
        prev_txt: str,
        pool: list[tuple[str, int, str]],
        active_verifier: LocalAuxiliaryVerifier,
        orig_ai_prob: float = 0.50,
    ) -> list[tuple[CandidateEval, float, float]]:
        if not pool:
            return []
        evals = active_verifier.evaluate_candidates(src_txt, pool)
        win_texts = [(prev_txt + "\n" + e.text) if prev_txt else e.text for e in evals]
        win_probs = active_verifier.score_proxy(win_texts)
        eff_bge = _effective_bge_min(src_txt)
        is_short = _is_short_para(src_txt)
        cfg_nli_cap = float(cfg_thr.get("nli_contradiction_max", 0.25))
        tier_nli_cap = effective_nli_contra_max(
            orig_ai_prob,
            cfg_nli_cap,
            use_llm_fact_critic=use_llm_fact_critic,
        )
        scored: list[tuple[CandidateEval, float, float]] = []
        for e, wp in zip(evals, win_probs):
            # Adaptive short-paragraph BGE floor (<115c): relax strictly from preset bge_min down to eff_bge (e.g. 0.80),
            # backed downstream by DeepSeek Strict Data Alignment Verification to guarantee zero distortion!
            if is_short and not e.gate_passed and e.rigid_ok and e.bge_sim >= eff_bge:
                filtered_reasons = [r for r in e.gate_reasons if not r.startswith("low_bge:")]
                if len(filtered_reasons) != len(e.gate_reasons):
                    e.gate_reasons = filtered_reasons
                    e.gate_passed = len(e.gate_reasons) == 0
            # Risk-stratified covering-span NLI ceiling (v6.4.1): prevent low/mid-risk NLI outliers
            if e.nli_contra > tier_nli_cap:
                e.gate_passed = False
                e.gate_reasons.append(f"high_nli_contra_tier:{e.nli_contra:.3f}>{tier_nli_cap:.3f}")
            # Hard-forbid ANY CJK ASCII punctuation, ASCII double-quote, unbalanced Chinese quotes/brackets, tag, or placeholder leak!
            if has_cjk_typography_leak(e.text, source=src_txt):
                e.gate_passed = False
                e.gate_reasons.append("ascii_cjk_punc_leak")
            if has_hallucinated_english_tokens(e.text, source=src_txt):
                e.gate_passed = False
                e.gate_reasons.append("hallucinated_english_token")
            # Guard against '一逗到底' run-on comma-spliced sentences & LLM word stutters / broken hybrid syntax
            if has_runon_comma_splice(e.text, source=src_txt):
                e.gate_passed = False
                e.gate_reasons.append("runon_comma_splice")
            if has_word_stutter_or_broken_syntax(e.text, source=src_txt):
                e.gate_passed = False
                e.gate_reasons.append("word_stutter_or_broken_syntax")
            # Zero-cost deterministic polarity/acronym guards + soft colloquial tie-breaker (NEVER causes rebound)
            det_ok, det_reasons, tone_pen, _ = run_deterministic_fact_guards(src_txt, e.text)
            if not det_ok:
                e.gate_passed = False
                e.gate_reasons.extend(det_reasons)
            bu = compute_burstiness(e.text)
            cl = compute_cliche_stats(e.text)
            jr = compute_v5_joint_risk(
                e.v35_prob, wp, cl["cliche_per_100chars"], bu["burstiness_cv"], int(bu["sent_count"]), e.ppl
            )
            jr = round(jr + tone_pen + compute_nli_risk_penalty(e.nli_contra), 4)
            # In cascade mode, add strong anti-API-fingerprint prior to unwashed pure DeepSeek outputs so
            # Local Qwen3-4B V5 / Cascade de-fingerprinted outputs win whenever they pass safety gates!
            if args.engine == "cascade" and not _is_v5_washed_strategy(e.strategy):
                jr = round(jr + 0.20, 4)
            scored.append((e, wp, jr))
        return scored

    def _is_soft_eligible(x: tuple[CandidateEval, float, float], src_txt: str, orig_p_val: float) -> bool:
        e = x[0]
        if not e.rigid_ok:
            return False
        cfg_nli_cap = float(cfg_thr.get("nli_contradiction_max", 0.25))
        tier_nli_cap = effective_nli_contra_max(
            orig_p_val,
            cfg_nli_cap,
            use_llm_fact_critic=use_llm_fact_critic,
        )
        if use_llm_fact_critic:
            soft_bge = 0.78 if _is_short_para(src_txt) else max(0.80, preset["bge_min"] - 0.04)
            soft_contra = max(tier_nli_cap, 0.25 if (orig_p_val >= 0.45 or _is_short_para(src_txt)) else tier_nli_cap)
        else:
            soft_bge = max(0.80, preset["bge_min"] - 0.04)
            soft_contra = tier_nli_cap
        if e.nli_contra > soft_contra or e.bge_sim < soft_bge:
            return False
        for r in e.gate_reasons:
            if (
                r in ("ascii_cjk_punc_leak", "runon_comma_splice", "hallucinated_english_token", "word_stutter_or_broken_syntax", "too_short")
                or r.startswith(("polarity_", "acronym_", "degenerate_rep:", "abnormal_ppl:", "high_nli_contra_tier:"))
            ):
                return False
        return True

    def _rank_candidates(
        items: list[tuple[CandidateEval, float, float]],
        src_txt: str,
        orig_p_val: float,
        v5_only: bool = False,
    ) -> list[tuple[tuple[CandidateEval, float, float], str]]:
        pool = [x for x in items if _is_v5_washed_strategy(x[0].strategy)] if v5_only else items
        passed = sorted([x for x in pool if x[0].gate_passed and x[0].rigid_ok], key=lambda x: (x[2], x[0].v35_prob))
        seen_texts = {x[0].text for x in passed}
        soft = sorted(
            [x for x in pool if x[0].text not in seen_texts and _is_soft_eligible(x, src_txt, orig_p_val)],
            key=lambda x: (x[2], x[0].v35_prob),
        )
        return [(x, "gate_passed") for x in passed] + [(x, "soft_fallback") for x in soft]

    def _select_with_fact_guard(
        src_txt: str,
        orig_p_val: float,
        orig_j_val: float,
        items: list[tuple[CandidateEval, float, float]],
        allow_v5_repair_queue: bool,
        strict_high_risk: bool = False,
        v5_only: bool = False,
    ) -> tuple[tuple[CandidateEval, float, float] | None, str, FactAuditResult, bool]:
        """Non-rebound fact selector with High-Risk Strict DeepSeek Data Alignment Verification."""
        ranked = _rank_candidates(items, src_txt, orig_p_val, v5_only=v5_only)
        if not ranked:
            return None, "keep_original", FactAuditResult(audited=use_llm_fact_critic, strict_mode=strict_high_risk, issue="OK"), False

        c0, m0 = ranked[0]
        if not use_llm_fact_critic:
            return c0, m0, FactAuditResult(audited=False, issue="OK"), False

        def _need_strict(ce: CandidateEval) -> bool:
            return bool(
                args.mode == "deep"
                or strict_high_risk
                or orig_p_val >= 0.45
                or _is_short_para(src_txt)
                or ce.bge_sim < preset["bge_min"]
                or ce.nli_contra > 0.25
                or count_numeric_rigid_tokens(src_txt, terms=terms) >= 2
            )

        def _audit_cand(ce: CandidateEval) -> FactAuditResult:
            use_strict = _need_strict(ce)
            return audit_candidate_fidelity(
                src_txt,
                ce.text,
                fact_client,
                strict_high_risk=use_strict,
                two_stage_verify=(args.mode == "deep" and use_strict),
            )

        audit0 = _audit_cand(c0[0])
        if audit0.fully_clean:
            return c0, m0, audit0, False

        # Tone/syntax-only warning (facts & data 100% intact): switch to another low-risk washed clean candidate, else queue Phase 4b syntax repair!
        if audit0.factual_ok and audit0.severe_colloquial_or_broken:
            checked_alts = 0
            for alt_c, alt_m in ranked[1:]:
                if args.engine == "cascade" and not _is_v5_washed_strategy(alt_c[0].strategy):
                    continue
                if alt_c[2] > c0[2] + 0.18 or alt_c[0].v35_prob > max(0.32, c0[0].v35_prob + 0.22):
                    continue
                alt_audit = _audit_cand(alt_c[0])
                checked_alts += 1
                if alt_audit.fully_clean:
                    return alt_c, alt_m, alt_audit, False
                if checked_alts >= 10:
                    break
            need_syntax_rep = bool(allow_v5_repair_queue and args.engine in ("cascade", "local"))
            return c0, m0, audit0, need_syntax_rep

        # Real factual / data-alignment failure: exhaustively scan up to 10 alternative washed candidates first (ZERO rebound!)
        best_fact_alt: tuple[tuple[CandidateEval, float, float], str, FactAuditResult] | None = None
        checked_alts = 0
        for alt_c, alt_m in ranked[1:]:
            if args.engine == "cascade" and not _is_v5_washed_strategy(alt_c[0].strategy):
                continue
            if alt_c[0].v35_prob > max(0.35, orig_p_val - 0.06) and alt_c[2] > orig_j_val + 0.04:
                continue
            alt_audit = _audit_cand(alt_c[0])
            checked_alts += 1
            if alt_audit.fully_clean:
                return alt_c, alt_m, alt_audit, False
            if alt_audit.factual_ok and best_fact_alt is None:
                best_fact_alt = (alt_c, alt_m, alt_audit)
            if checked_alts >= 10:
                break
        if best_fact_alt is not None:
            need_syntax_rep = bool(allow_v5_repair_queue and args.engine in ("cascade", "local"))
            return best_fact_alt[0], best_fact_alt[1], best_fact_alt[2], need_syntax_rep

        # No existing local/V5-washed candidate passed factual audit -> queue Phase 4b surgical repair!
        if allow_v5_repair_queue and args.engine in ("cascade", "local"):
            return None, "needs_v5_fact_repair", audit0, True

        if v5_only:
            return None, "v5_wash_failed_audit", audit0, False

        # After repair (or in pure API mode): allow factually verified non-V5 candidate if it lowers risk, else keep original
        for alt_c, alt_m in ranked[1:]:
            if alt_c[0].v35_prob >= orig_p_val - 0.03 and alt_c[2] >= orig_j_val:
                continue
            alt_audit = _audit_cand(alt_c[0])
            if alt_audit.factual_ok:
                return alt_c, alt_m, alt_audit, False
        return None, "reverted_for_fact_safety", audit0, False

    def _should_accept(
        picked_cand: tuple[CandidateEval, float, float] | None,
        orig_p_val: float,
        orig_j_val: float,
    ) -> bool:
        """Strictly monotone acceptance: requires gate_passed + rigid_ok AND non-regression on BOTH V5 prob & joint risk (R-09)."""
        if picked_cand is None:
            return False
        cand_eval, cand_win_p, cand_joint = picked_cand
        if not (cand_eval.gate_passed and cand_eval.rigid_ok):
            return False
        is_v5_washed = _is_v5_washed_strategy(cand_eval.strategy)
        # Dual-metric strict improvement: both joint risk AND single-para V5 must improve (no single-metric OR loophole!)
        strict_dual_improve = (cand_joint < orig_j_val) and (cand_eval.v35_prob <= orig_p_val - 0.02)
        deep_defingerprint_ok = (
            args.mode == "deep"
            and is_v5_washed
            and orig_p_val >= 0.28
            and cand_eval.v35_prob <= min(0.22, orig_p_val - 0.02)
            and cand_win_p <= 0.28
            and cand_joint <= orig_j_val
        )
        return strict_dual_improve or deep_defingerprint_ok

    results: list[dict[str, Any]] = []
    # Unified Phase 4b queue: (idx, reason, issue_hint, seed_hint, scored_all)
    repair_queue: list[tuple[int, str, str, str, list[tuple[CandidateEval, float, float]]]] = []
    orig_meta: dict[int, tuple[float, float, float, float, float]] = {}
    prev_out = ""

    for idx, it in enumerate(body_items):
        src = it["text"]
        orig_p = orig_probs[idx]
        is_high_risk_para = bool(orig_p >= 0.45 or (it["vip_high_weight"] and orig_p >= 0.35))
        orig_w_p = verifier.score_proxy([prev_out + "\n" + src])[0] if prev_out else orig_p
        orig_bu = compute_burstiness(src)
        orig_cl = compute_cliche_stats(src)
        orig_ppl = verifier.fluency.score_ppl_and_curvature([src])[0][0]
        orig_joint = compute_v5_joint_risk(
            orig_p, orig_w_p, orig_cl["cliche_per_100chars"], orig_bu["burstiness_cv"], int(orig_bu["sent_count"]), orig_ppl
        )
        orig_meta[idx] = (orig_p, orig_w_p, orig_joint, orig_bu["burstiness_cv"], orig_ppl)

        if not target_mask[idx]:
            rec = {
                "body_idx": idx,
                "doc_para_idx": it["doc_para_idx"],
                "section": it["section"],
                "status": "skipped_green",
                "source": src,
                "output": src,
                "orig_v5_prob": orig_p,
                "final_v5_prob": orig_p,
                "final_win_prob": orig_w_p,
                "orig_joint_risk": orig_joint,
                "final_joint_risk": orig_joint,
                "selected_strategy": "keep_green",
                "bge_sim": 1.0,
                "nli_contra": 0.0,
                "rigid_ok": True,
                "gate_passed": True,
                "burstiness_cv": orig_bu["burstiness_cv"],
                "ppl": orig_ppl,
                "fact_audit_status": "kept_original",
                "fact_audit_issue": "OK",
                "high_risk_para": is_high_risk_para,
                "strict_data_verified": False,
                "phase4b_reason": "",
            }
            results.append(rec)
            prev_out = src
            continue

        # Gather all normalized candidates (Local Direct + Cascade + DeepSeek Block/Scholar)
        cand_pool: list[tuple[str, int, str]] = []
        for st_name, txt in local_cands.get(idx, []):
            cand_pool.append((st_name, 1, _restore_abstract_prefix(src, normalize_cjk_punctuation(txt))))
        for st_name, txt in ds_cands.get(idx, []):
            cand_pool.append((st_name, 1, _restore_abstract_prefix(src, normalize_cjk_punctuation(txt))))

        scored_all = _score_cand_list(src, prev_out, cand_pool, verifier, orig_ai_prob=orig_p)
        ranked_init = _rank_candidates(scored_all, src, orig_p)
        top_init = ranked_init[0][0] if ranked_init else None

        # Optional Round 2 targeted diagnostic repair via DeepSeek (fault-isolated; washed in Phase 4b if selected!)
        eff_target = max(0.08, preset["target_prob"] - (0.04 if it["vip_high_weight"] else 0.0))
        if (
            preset["max_rounds"] >= 2
            and args.engine in ("cascade", "api")
            and ds_client is not None
            and (top_init is None or top_init[0].v35_prob >= eff_target or top_init[1] >= eff_target + 0.12)
        ):
            ref_e = top_init[0] if top_init is not None else (min(scored_all, key=lambda x: x[2])[0] if scored_all else None)
            diag = _build_diagnostic_feedback(ref_e) if ref_e is not None else "段落AI特征偏高，需打破原有句式模板并保留全部硬数据。"
            masked_src, mp = protect_with_placeholders(src, terms=terms)
            r2_specs: list[tuple[str, str, float]] = [
                (
                    "r2_diag_clean",
                    f"【V5 定向诊断精修】上轮问题：{diag}\n"
                    "请彻底改换叙述顺序与主语视角，采用平实自然的中国学者论文表达，打破短金句与总分总结构，绝不加段首序号，"
                    f"全程使用规范中文全角标点，严格逐字保留全部 ⟦...⟧ 占位符。\n\n【待精修段落】\n{masked_src}",
                    0.92,
                )
            ]
            if orig_p >= 0.45 and (top_init is None or top_init[0].v35_prob >= 0.30):
                r2_specs.append(
                    (
                        "r2_diag_invert",
                        f"【V5 逆序深度去模板】上轮诊断：{diag}\n{ANTI_VERBATIM_DEEP_PROMPT}\n\n【待精修段落】\n{masked_src}",
                        0.95,
                    )
                )
            r2_pool: list[tuple[str, int, str]] = []
            for r2_name, r2_prompt, r2_temp in r2_specs:
                try:
                    raw_r2 = ds_client.chat(
                        messages=[{"role": "system", "content": BASE_SYSTEM_PROMPT}, {"role": "user", "content": r2_prompt}],
                        temperature=r2_temp,
                        top_p=0.92,
                        max_tokens=max(420, int(len(masked_src) * 2.3)),
                    )
                    rest_r2, intact_r2 = restore_placeholders(_clean_llm_output(raw_r2), mp)
                    rest_r2 = _restore_abstract_prefix(src, normalize_cjk_punctuation(rest_r2))
                    if intact_r2 and len(rest_r2) >= 25:
                        r2_pool.append((r2_name, 2, rest_r2))
                except Exception as exc:
                    print(f"  [Phase 4 warn] para #{idx+1:02d} {r2_name} failed: {exc}", flush=True)
            if r2_pool:
                scored_all.extend(_score_cand_list(src, prev_out, r2_pool, verifier, orig_ai_prob=orig_p))

        picked, sel_mode, fa_res, needs_repair = _select_with_fact_guard(
            src, orig_p, orig_joint, scored_all, allow_v5_repair_queue=True, strict_high_risk=is_high_risk_para
        )

        if _should_accept(picked, orig_p, orig_joint):
            assert picked is not None
            best_e, best_wp, best_jr = picked
            out_txt = _restore_abstract_prefix(src, best_e.text)
            if not use_llm_fact_critic:
                fa_status = "unverified_local"
            elif fa_res.fully_clean:
                fa_status = "pass"
            elif fa_res.factual_ok:
                fa_status = "tone_review"
            else:
                fa_status = "fact_review"
            rec = {
                "body_idx": idx,
                "doc_para_idx": it["doc_para_idx"],
                "section": it["section"],
                "status": sel_mode,
                "source": src,
                "output": out_txt,
                "orig_v5_prob": orig_p,
                "final_v5_prob": best_e.v35_prob,
                "final_win_prob": best_wp,
                "orig_joint_risk": orig_joint,
                "final_joint_risk": best_jr,
                "selected_strategy": best_e.strategy,
                "bge_sim": best_e.bge_sim,
                "nli_contra": best_e.nli_contra,
                "rigid_ok": best_e.rigid_ok,
                "gate_passed": best_e.gate_passed,
                "burstiness_cv": best_e.burstiness_cv,
                "ppl": best_e.ppl,
                "fact_audit_status": fa_status,
                "fact_audit_issue": fa_res.issue,
                "high_risk_para": is_high_risk_para,
                "strict_data_verified": bool(fa_res.audited and fa_res.strict_mode and fa_res.fully_clean),
                "phase4b_reason": "",
            }
        else:
            rec = {
                "body_idx": idx,
                "doc_para_idx": it["doc_para_idx"],
                "section": it["section"],
                "status": sel_mode if sel_mode in ("needs_v5_fact_repair", "reverted_for_fact_safety") else "kept_original_safer",
                "source": src,
                "output": src,
                "orig_v5_prob": orig_p,
                "final_v5_prob": orig_p,
                "final_win_prob": orig_w_p,
                "orig_joint_risk": orig_joint,
                "final_joint_risk": orig_joint,
                "selected_strategy": "keep_original",
                "bge_sim": 1.0,
                "nli_contra": 0.0,
                "rigid_ok": True,
                "gate_passed": True,
                "burstiness_cv": orig_bu["burstiness_cv"],
                "ppl": orig_ppl,
                "fact_audit_status": (
                    "pending_repair"
                    if (needs_repair and not fa_res.factual_ok)
                    else ("reverted_for_fact_safety" if sel_mode == "reverted_for_fact_safety" else "kept_original")
                ),
                "fact_audit_issue": (
                    fa_res.issue
                    if ((needs_repair and not fa_res.factual_ok) or sel_mode == "reverted_for_fact_safety")
                    else "OK"
                ),
                "high_risk_para": is_high_risk_para,
                "strict_data_verified": False,
                "phase4b_reason": "",
            }

        # Unified Phase 4b queueing (Zero-Escape + Mandatory Cascade Washing):
        if (
            args.engine == "cascade"
            and rec["output"] != src
            and not _is_v5_washed_strategy(rec["selected_strategy"])
        ):
            repair_queue.append(
                (
                    idx,
                    "unwashed_api_winner",
                    f"初轮获胜候选({rec['selected_strategy']})未洗指纹，强制送入Phase 4b本地V5洗指纹",
                    rec["output"],
                    scored_all,
                )
            )
        elif needs_repair and rec["selected_strategy"] != "keep_original":
            repair_queue.append((idx, "syntax_repair", fa_res.issue, rec["output"], scored_all))
        elif needs_repair and not fa_res.factual_ok:
            repair_queue.append((idx, "fact_repair", fa_res.issue, "", scored_all))
        elif (
            args.engine in ("cascade", "local")
            and rec["selected_strategy"] == "keep_original"
            and rec["status"] != "reverted_for_fact_safety"
            and is_high_risk_para
        ):
            repair_queue.append(
                (idx, "high_risk_keep_original", f"高风险原稿回退(V5={orig_p:.3f})，触发Phase 4b二次重抽", "", scored_all)
            )
            rec["fact_audit_status"] = "pending_rescue"

        results.append(rec)
        prev_out = rec["output"]

        print(
            f"  [{idx+1:02d}/{len(texts):02d}] {rec['status']:20s} | V5: {rec['orig_v5_prob']:.3f}->{rec['final_v5_prob']:.3f} "
            f"(win={rec['final_win_prob']:.3f}) | BGE={rec['bge_sim']:.3f} | fact={rec['fact_audit_status']} | win={rec['selected_strategy']}",
            flush=True,
        )

    # Phase 4b (v1.3): Unified Surgical Local Qwen3-4B V5 Pass (Dual-Seed Rescue + Fact Repair + Mandatory R2/API Wash)
    if args.engine in ("cascade", "local"):
        already_q = {item[0] for item in repair_queue}
        res_indices = select_capped_high_risk_residual_indices(results, already_q)
        for r_idx in res_indices:
            cur_rec = results[r_idx]
            repair_queue.append(
                (
                    r_idx,
                    "high_risk_residual",
                    f"高风险段初轮残余偏高(V5={cur_rec['orig_v5_prob']:.3f}->{cur_rec['final_v5_prob']:.3f})，触发Phase 4b扩样二次降险",
                    cur_rec["output"],
                    [],
                )
            )
    phase4b_v5_succeeded = 0
    phase4b_reason_counts = Counter(reason for _, reason, _, _, _ in repair_queue)
    if repair_queue and args.engine in ("cascade", "local"):
        # Prepare factually verified multi-seeds via DeepSeek in parallel (0% GPU; skipped in offline `--engine local`)
        def _prep_seed_item(item: tuple[int, str, str, str, Any]) -> tuple[int, str, str, list[str]]:
            idx, reason, issue_hint, seed_hint, _ = item
            src = body_items[idx]["text"]
            verified_seeds: list[str] = []

            def _is_clean_seed(cand_txt: str, *, require_clean: bool = False) -> bool:
                if len(cand_txt) < 25 or cand_txt.strip() == src.strip():
                    return False
                if not check_rigid_tokens(src, cand_txt, terms=terms).passed:
                    return False
                if has_cjk_typography_leak(cand_txt, source=src):
                    return False
                if has_spurious_cjk_punc_space(cand_txt):
                    return False
                if has_hallucinated_english_tokens(cand_txt, source=src):
                    return False
                if has_word_stutter_or_broken_syntax(cand_txt, source=src):
                    return False
                det_ok, _, _, _ = run_deterministic_fact_guards(src, cand_txt)
                if not det_ok:
                    return False
                if fact_client is not None:
                    fa = audit_candidate_fidelity(
                        src,
                        cand_txt,
                        fact_client,
                        strict_high_risk=True,
                        two_stage_verify=(require_clean and args.mode == "deep"),
                    )
                    return bool(fa.audited and (fa.fully_clean if require_clean else fa.factual_ok))
                return True

            if reason == "unwashed_api_winner":
                if seed_hint:
                    verified_seeds.append(seed_hint)
                # For high-risk API winners, add a second perspective-shifted seed so V5 wash has 6 diverse shots!
                if args.engine == "cascade" and ds_client is not None and float(results[idx]["final_v5_prob"]) >= 0.25:
                    try:
                        masked_src, mp = protect_with_placeholders(src, terms=terms)
                        raw_alt = ds_client.chat(
                            messages=[
                                {"role": "system", "content": BASE_SYSTEM_PROMPT},
                                {"role": "user", "content": f"{PERSPECTIVE_SHIFT_PROMPT}\n\n【待改写段落】\n{masked_src}"},
                            ],
                            temperature=0.93,
                            top_p=0.92,
                            max_tokens=max(440, int(len(masked_src) * 2.4)),
                        )
                        rest_alt, intact_alt = restore_placeholders(_clean_llm_output(raw_alt), mp)
                        rest_alt = _restore_abstract_prefix(src, normalize_cjk_punctuation(rest_alt))
                        if intact_alt and _is_clean_seed(rest_alt) and rest_alt not in verified_seeds:
                            verified_seeds.append(rest_alt)
                    except Exception as exc:
                        print(f"  [Phase 4b seed warn] #{idx+1:02d} alt wash seed failed: {exc}", flush=True)
            elif reason == "high_risk_residual":
                if seed_hint and seed_hint.strip() != src.strip():
                    verified_seeds.append(seed_hint)
            elif args.engine == "cascade" and ds_client is not None:
                masked_src, mp = protect_with_placeholders(src, terms=terms)
                if reason == "high_risk_keep_original":
                    # Generate 2 genuinely distinct anti-verbatim seeds so Local V5 gets 6 diverse zero-rebound shots!
                    lead = src[:12]
                    rescue_prompts = [
                        (f"{HIGH_RISK_RESCUE_SEED_PROMPT}\n（严禁沿用“{lead}”开头。）\n\n【待重构高风险段落】\n{masked_src}", 0.88),
                        (f"{ANTI_VERBATIM_DEEP_PROMPT}\n{PERSPECTIVE_SHIFT_PROMPT}\n\n【待重构高风险段落】\n{masked_src}", 0.94),
                    ]
                    for rp_txt, rp_temp in rescue_prompts:
                        try:
                            raw_seed = ds_client.chat(
                                messages=[{"role": "system", "content": BASE_SYSTEM_PROMPT}, {"role": "user", "content": rp_txt}],
                                temperature=rp_temp,
                                top_p=0.92,
                                max_tokens=max(440, int(len(masked_src) * 2.4)),
                            )
                            rest_seed, intact_seed = restore_placeholders(_clean_llm_output(raw_seed), mp)
                            rest_seed = _restore_abstract_prefix(src, normalize_cjk_punctuation(rest_seed))
                            if intact_seed and _is_clean_seed(rest_seed) and rest_seed not in verified_seeds:
                                verified_seeds.append(rest_seed)
                        except Exception as exc:
                            print(f"  [Phase 4b seed warn] #{idx+1:02d} rescue seed failed: {exc}", flush=True)
                    if len(verified_seeds) < 2:
                        for _, ds_txt in ds_cands.get(idx, []):
                            cln = _restore_abstract_prefix(src, normalize_cjk_punctuation(ds_txt))
                            if cln not in verified_seeds and _is_clean_seed(cln):
                                verified_seeds.append(cln)
                                if len(verified_seeds) >= 2:
                                    break
                elif reason == "syntax_repair":
                    for _, ds_txt in ds_cands.get(idx, []):
                        cln = _restore_abstract_prefix(src, normalize_cjk_punctuation(ds_txt))
                        if cln not in verified_seeds and _is_clean_seed(cln, require_clean=True):
                            verified_seeds.append(cln)
                            if len(verified_seeds) >= 2:
                                break
                    if not verified_seeds:
                        try:
                            syn_prompt = (
                                f"【学术汉语语病与表达修复】此前改写事实无误，但存在语病或口语化瑕疵：{issue_hint}\n"
                                "请在严格忠于原文全部数据、限定词、概念边界与主客体关系的前提下，"
                                "彻底消除缺主语/缺谓语残句、动宾搭配失当、句式杂糅或口语表达，以地道严谨的中文学术书面语重新表述本段，"
                                "严禁加段首序号，严格逐字保留全部 ⟦...⟧ 占位符与规范全角标点。\n\n"
                                f"【待修复段落】\n{masked_src}"
                            )
                            raw_syn = ds_client.chat(
                                messages=[{"role": "system", "content": BASE_SYSTEM_PROMPT}, {"role": "user", "content": syn_prompt}],
                                temperature=0.72,
                                top_p=0.90,
                                max_tokens=max(420, int(len(masked_src) * 2.3)),
                            )
                            rest_syn, intact_syn = restore_placeholders(_clean_llm_output(raw_syn), mp)
                            rest_syn = _restore_abstract_prefix(src, normalize_cjk_punctuation(rest_syn))
                            if intact_syn and _is_clean_seed(rest_syn, require_clean=True):
                                verified_seeds.append(rest_syn)
                        except Exception as exc:
                            print(f"  [Phase 4b seed warn] #{idx+1:02d} syntax seed failed: {exc}", flush=True)
                else:  # fact_repair
                    for _, ds_txt in ds_cands.get(idx, []):
                        cln = _restore_abstract_prefix(src, normalize_cjk_punctuation(ds_txt))
                        if cln not in verified_seeds and _is_clean_seed(cln):
                            verified_seeds.append(cln)
                            if len(verified_seeds) >= 2:
                                break
                    if not verified_seeds:
                        try:
                            fix_prompt = (
                                f"【事实零误差重构】此前改写出现事实偏差：{issue_hint}\n"
                                "请在不丢失任何限定词（如“并不完全”“显著/不显著”）、不改变任何数值-对象配对、不拼错英文缩写的前提下，"
                                "以自然平实的中国学者笔法重述本段，绝不加段首序号，严格逐字保留全部 ⟦...⟧ 占位符与规范全角标点。\n\n"
                                f"【待重构段落】\n{masked_src}"
                            )
                            raw_fix = ds_client.chat(
                                messages=[{"role": "system", "content": BASE_SYSTEM_PROMPT}, {"role": "user", "content": fix_prompt}],
                                temperature=0.72,
                                top_p=0.90,
                                max_tokens=max(420, int(len(masked_src) * 2.3)),
                            )
                            rest_fix, intact_fix = restore_placeholders(_clean_llm_output(raw_fix), mp)
                            rest_fix = _restore_abstract_prefix(src, normalize_cjk_punctuation(rest_fix))
                            if intact_fix and _is_clean_seed(rest_fix):
                                verified_seeds.append(rest_fix)
                        except Exception as exc:
                            print(f"  [Phase 4b seed warn] #{idx+1:02d} fact seed failed: {exc}", flush=True)
            return (idx, reason, src, verified_seeds)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            repair_inputs = list(pool.map(_prep_seed_item, repair_queue))

        # Swap VRAM cleanly ONCE: unload verifier -> run unified Local V5 -> reload verifier
        del verifier
        free_gpu_memory()
        repaired_cands = run_local_v5_phase4b_pass(
            repair_inputs,
            lora_path,
            cfg,
            terms,
            local_backend=eff_local_backend,
            gguf_path=eff_gguf_path,
            llama_server_bin=eff_llama_bin,
            parallel_slots=args.llama_parallel,
            gen_stats=local_gen_stats,
        )
        verifier = LocalAuxiliaryVerifier(
            proxy_dir=proxy_path,
            protected_terms=terms,
            bge_min=float(preset["bge_min"]),
            nli_entail_min=float(cfg_thr.get("nli_entailment_min", 0.45)),
            nli_contra_max=float(cfg_thr.get("nli_contradiction_max", 0.25)),
            copy_src_max=float(cfg_thr.get("copy_13gram_source_max", 0.60)),
            copy_ext_max=float(cfg_thr.get("copy_13gram_ext_max", 0.16)),
            ppl_min=float(cfg_thr.get("ppl_min", 2.5)),
            ppl_max=float(cfg_thr.get("ppl_max", 180.0)),
        )

        for (idx, reason, issue_hint, _seed_hint, _), (_, _, src, verified_seeds) in zip(repair_queue, repair_inputs):
            it = body_items[idx]
            orig_p, orig_w_p, orig_joint, orig_cv, orig_ppl = orig_meta[idx]
            p_prev = results[idx - 1]["output"] if idx > 0 else ""
            fresh_pool = [
                (st_n, 2, _restore_abstract_prefix(src, normalize_cjk_punctuation(txt)))
                for st_n, txt in repaired_cands.get(idx, [])
            ]
            # R-09: In cascade mode NEVER append raw unwashed DeepSeek seeds directly into Phase 4b candidate pool!
            if reason not in ("unwashed_api_winner", "high_risk_residual") and args.engine != "cascade":
                for s_i, vs in enumerate(verified_seeds[:2], start=1):
                    fresh_pool.append((f"ds_fact_verified_seed_{s_i}", 2, _restore_abstract_prefix(src, vs)))
            fresh_scored = _score_cand_list(src, p_prev, fresh_pool, verifier, orig_ai_prob=orig_p)

            if reason == "high_risk_residual":
                cur_v5 = float(results[idx]["final_v5_prob"])
                cur_joint = float(results[idx]["final_joint_risk"])
                picked2, sel_mode2, fa_res2, _ = _select_with_fact_guard(
                    src,
                    cur_v5,
                    cur_joint,
                    fresh_scored,
                    allow_v5_repair_queue=False,
                    strict_high_risk=True,
                    v5_only=True,
                )
                res_ok = (
                    picked2 is not None
                    and picked2[0].gate_passed
                    and picked2[0].rigid_ok
                    and picked2[0].v35_prob < (cur_v5 - 0.02)
                    and picked2[2] < cur_joint
                )
                if res_ok:
                    assert picked2 is not None
                    best_e, best_wp, best_jr = picked2
                    out_txt = _restore_abstract_prefix(src, best_e.text)
                    phase4b_v5_succeeded += 1
                    fa_st2 = "unverified_local" if not use_llm_fact_critic else ("rescued_v5" if fa_res2.fully_clean else "tone_review")
                    results[idx] = {
                        "body_idx": idx,
                        "doc_para_idx": it["doc_para_idx"],
                        "section": it["section"],
                        "status": f"{sel_mode2}_rescued_residual",
                        "source": src,
                        "output": out_txt,
                        "orig_v5_prob": orig_p,
                        "final_v5_prob": best_e.v35_prob,
                        "final_win_prob": best_wp,
                        "orig_joint_risk": orig_joint,
                        "final_joint_risk": best_jr,
                        "selected_strategy": best_e.strategy,
                        "bge_sim": best_e.bge_sim,
                        "nli_contra": best_e.nli_contra,
                        "rigid_ok": best_e.rigid_ok,
                        "gate_passed": best_e.gate_passed,
                        "burstiness_cv": best_e.burstiness_cv,
                        "ppl": best_e.ppl,
                        "fact_audit_status": fa_st2,
                        "fact_audit_issue": fa_res2.issue,
                        "high_risk_para": results[idx]["high_risk_para"],
                        "strict_data_verified": bool(fa_res2.audited and fa_res2.strict_mode and fa_res2.fully_clean),
                        "phase4b_reason": "high_risk_residual_rescued",
                    }
                else:
                    results[idx]["phase4b_reason"] = "high_risk_residual_kept_r1"
            elif reason == "unwashed_api_winner":
                # R-09: Compare washed V5 candidate against CURRENT accepted output (NOT stale orig_p/orig_joint!)
                cur_v5 = float(results[idx]["final_v5_prob"])
                cur_joint = float(results[idx]["final_joint_risk"])
                picked2, sel_mode2, fa_res2, _ = _select_with_fact_guard(
                    src,
                    cur_v5,
                    cur_joint,
                    fresh_scored,
                    allow_v5_repair_queue=False,
                    strict_high_risk=True,
                    v5_only=True,
                )
                wash_ok = (
                    picked2 is not None
                    and picked2[0].gate_passed
                    and picked2[0].rigid_ok
                    and picked2[0].v35_prob <= cur_v5
                    and picked2[2] <= cur_joint
                )
                if wash_ok:
                    assert picked2 is not None
                    best_e, best_wp, best_jr = picked2
                    out_txt = _restore_abstract_prefix(src, best_e.text)
                    phase4b_v5_succeeded += 1
                    fa_st2 = "washed_v5" if fa_res2.fully_clean else ("tone_review" if fa_res2.factual_ok else "fact_review")
                    results[idx] = {
                        "body_idx": idx,
                        "doc_para_idx": it["doc_para_idx"],
                        "section": it["section"],
                        "status": f"{sel_mode2}_washed_v5",
                        "source": src,
                        "output": out_txt,
                        "orig_v5_prob": orig_p,
                        "final_v5_prob": best_e.v35_prob,
                        "final_win_prob": best_wp,
                        "orig_joint_risk": orig_joint,
                        "final_joint_risk": best_jr,
                        "selected_strategy": best_e.strategy,
                        "bge_sim": best_e.bge_sim,
                        "nli_contra": best_e.nli_contra,
                        "rigid_ok": best_e.rigid_ok,
                        "gate_passed": best_e.gate_passed,
                        "burstiness_cv": best_e.burstiness_cv,
                        "ppl": best_e.ppl,
                        "fact_audit_status": fa_st2,
                        "fact_audit_issue": fa_res2.issue,
                        "high_risk_para": results[idx]["high_risk_para"],
                        "strict_data_verified": bool(fa_res2.audited and fa_res2.strict_mode and fa_res2.fully_clean),
                        "phase4b_reason": "unwashed_api_winner",
                    }
                else:
                    results[idx]["phase4b_reason"] = "unwashed_api_winner_kept_api"
            else:
                picked2, sel_mode2, fa_res2, _ = _select_with_fact_guard(
                    src,
                    orig_p,
                    orig_joint,
                    fresh_scored,
                    allow_v5_repair_queue=False,
                    strict_high_risk=True,
                    v5_only=(args.engine == "cascade"),
                )
                accept2 = _should_accept(picked2, orig_p, orig_joint)
                if (
                    accept2
                    and picked2 is not None
                    and args.engine == "cascade"
                    and not _is_v5_washed_strategy(picked2[0].strategy)
                ):
                    accept2 = False

                if reason == "syntax_repair" and not fa_res2.fully_clean:
                    accept2 = False

                if accept2:
                    assert picked2 is not None
                    best_e, best_wp, best_jr = picked2
                    out_txt = _restore_abstract_prefix(src, best_e.text)
                    is_v5_win = _is_v5_washed_strategy(best_e.strategy)
                    if is_v5_win:
                        phase4b_v5_succeeded += 1
                    if not use_llm_fact_critic:
                        fa_st2 = "unverified_local"
                    elif is_v5_win and fa_res2.fully_clean:
                        fa_st2 = "repaired_v5" if reason in ("fact_repair", "syntax_repair") else "rescued_v5"
                    elif fa_res2.fully_clean:
                        fa_st2 = "pass"
                    else:
                        fa_st2 = "tone_review"
                    suffix = "repaired" if reason in ("fact_repair", "syntax_repair") else "rescued"
                    results[idx] = {
                        "body_idx": idx,
                        "doc_para_idx": it["doc_para_idx"],
                        "section": it["section"],
                        "status": f"{sel_mode2}_{suffix}",
                        "source": src,
                        "output": out_txt,
                        "orig_v5_prob": orig_p,
                        "final_v5_prob": best_e.v35_prob,
                        "final_win_prob": best_wp,
                        "orig_joint_risk": orig_joint,
                        "final_joint_risk": best_jr,
                        "selected_strategy": best_e.strategy,
                        "bge_sim": best_e.bge_sim,
                        "nli_contra": best_e.nli_contra,
                        "rigid_ok": best_e.rigid_ok,
                        "gate_passed": best_e.gate_passed,
                        "burstiness_cv": best_e.burstiness_cv,
                        "ppl": best_e.ppl,
                        "fact_audit_status": fa_st2,
                        "fact_audit_issue": fa_res2.issue,
                        "high_risk_para": results[idx]["high_risk_para"],
                        "strict_data_verified": bool(fa_res2.audited and fa_res2.strict_mode and fa_res2.fully_clean),
                        "phase4b_reason": reason,
                    }
                else:
                    if reason == "syntax_repair":
                        results[idx]["phase4b_reason"] = "syntax_repair_kept_r1"
                    elif reason == "fact_repair":
                        results[idx]["status"] = "reverted_for_fact_safety"
                        results[idx]["fact_audit_status"] = "reverted_for_fact_safety"
                        results[idx]["fact_audit_issue"] = issue_hint
                        results[idx]["phase4b_reason"] = "fact_repair_reverted"
                    else:
                        results[idx]["status"] = "kept_original_safer"
                        results[idx]["fact_audit_status"] = "kept_original"
                        results[idx]["fact_audit_issue"] = "OK"
                        results[idx]["phase4b_reason"] = "high_risk_rescue_kept_safe"

            r_now = results[idx]
            print(
                f"  [4b:{reason[:10]:10s} #{idx+1:02d}] {r_now['status']:24s} | V5: {r_now['orig_v5_prob']:.3f}->{r_now['final_v5_prob']:.3f} "
                f"| BGE={r_now['bge_sim']:.3f} | fact={r_now['fact_audit_status']}(strict={r_now['strict_data_verified']}) | win={r_now['selected_strategy']}",
                flush=True,
            )

    # Apply all final verified paragraph updates to Word document in one clean pass
    for rec in results:
        if rec["output"] != rec["source"]:
            ok_wb = _replace_para_preserving_style(doc.paragraphs[rec["doc_para_idx"]], rec["output"])
            if not ok_wb:
                print(
                    f"  [DOCX Integrity Guard] Para #{rec['body_idx']+1:02d} rolled back to original to protect XML/field integrity",
                    flush=True,
                )
                rec["output"] = rec["source"]
                rec["status"] = "kept_original_xml_guard"
                rec["selected_strategy"] = "keep_original_xml_guard"
    doc.save(str(out_path))

    # Final 2-para window score (synced back into results after Phase 4b!)
    new_texts = [r["output"] for r in results]
    new_wins = [new_texts[i] + "\n" + new_texts[i + 1] for i in range(len(new_texts) - 1)]
    new_win_probs = verifier.score_proxy(new_wins) if new_wins else []
    for i, wp in enumerate(new_win_probs):
        results[i + 1]["final_win_prob"] = round(float(wp), 4)
    del verifier
    free_gpu_memory()

    # Optional Phase 5: Official Tencent Zhuque Before/After Evaluation + Phase 5b Closed-Loop Refinement (>30% auto-refine)
    zhuque_eval: dict[str, Any] = {"enabled": False, "status": "disabled", "mode": args.zhuque_eval}
    if args.zhuque_eval in ("merge", "full"):
        from src.zhuque_client import ZhuqueClient, _load_dotenv_key as _load_zq_key
        from src.zhuque_eval import evaluate_paper_with_zhuque, score_whole_doc_with_zhuque

        resolved_zq_key = _load_zq_key()
        shared_zq = (
            ZhuqueClient(api_key=resolved_zq_key, max_tokens_budget=args.zhuque_budget, min_interval_sec=0.1)
            if resolved_zq_key
            else None
        )

        print(f"[Phase 5/5] Calling Tencent Zhuque API (mode={args.zhuque_eval}, budget={args.zhuque_budget:,})...", flush=True)
        zhuque_eval = evaluate_paper_with_zhuque(
            source_paras=[r["source"] for r in results],
            rewritten_paras=[r["output"] for r in results],
            api_key=resolved_zq_key or "",
            mode=args.zhuque_eval,
            max_tokens_budget=args.zhuque_budget,
            zq_client=shared_zq,
        )
        per_zq_map = {row["body_idx"]: row for row in (zhuque_eval.get("per_paragraph") or [])}
        for r in results:
            row = per_zq_map.get(r["body_idx"])
            if row:
                r["orig_zhuque_conf"] = row["orig_conf"]
                r["final_zhuque_conf"] = row["final_conf"]
        if zhuque_eval.get("whole_doc"):
            wd = zhuque_eval["whole_doc"]
            print(
                f"  [Zhuque Whole-Doc] AIGC: {wd['orig']['ai_pct']:.1f}% -> {wd['final']['ai_pct']:.1f}% "
                f"| Human: {wd['orig']['human_pct']:.1f}% -> {wd['final']['human_pct']:.1f}% "
                f"| Conf: {wd['orig']['confidence']:.4f} -> {wd['final']['confidence']:.4f}",
                flush=True,
            )

            # Phase 5b: If whole-doc Zhuque AIGC > target_pct (default 30%), run closed-loop targeted refinement on red windows!
            if shared_zq is not None and args.zhuque_max_rounds > 0:

                def _gen_phase5b_updates(
                    round_idx: int,
                    target_indices: list[int],
                    flagged_windows: list[dict[str, Any]],
                    cur_results: list[dict[str, Any]],
                ) -> dict[int, dict[str, Any]]:
                    ds_seeds: dict[int, list[tuple[str, str]]] = {i: [] for i in target_indices}
                    if args.engine in ("cascade", "api") and ds_client is not None:
                        ds_seeds = _generate_zhuque_targeted_ds_seeds(
                            flagged_indices=target_indices,
                            flagged_windows=flagged_windows,
                            results=cur_results,
                            ds_client=ds_client,
                            terms=terms,
                            round_idx=round_idx,
                            use_fact_critic=use_llm_fact_critic,
                            fact_client=fact_client,
                        )
                    cand_map = _wash_flagged_with_local_v5(
                        flagged_indices=target_indices,
                        results=cur_results,
                        ds_seeds=ds_seeds,
                        lora_dir=lora_path,
                        cfg=cfg,
                        terms=terms,
                        round_idx=round_idx,
                        engine_mode=args.engine,
                        local_backend=eff_local_backend,
                        gguf_path=eff_gguf_path,
                        llama_server_bin=eff_llama_bin,
                        parallel_slots=args.llama_parallel,
                        gen_stats=local_gen_stats,
                    )
                    return _select_safe_zhuque_updates(
                        flagged_indices=target_indices,
                        results=cur_results,
                        cand_map=cand_map,
                        proxy_path=proxy_path,
                        ds_client=fact_client,
                        terms=terms,
                        preset=preset,
                        use_fact_critic=use_llm_fact_critic,
                        engine_mode=args.engine,
                        round_idx=round_idx,
                        cfg_thresholds=cfg_thr,
                        mode=args.mode,
                    )

                ref_out = run_zhuque_closed_loop_refinement(
                    results=results,
                    initial_whole_doc=wd,
                    target_ai_pct=float(args.zhuque_target_pct),
                    max_rounds=int(max(0, args.zhuque_max_rounds)),
                    generate_updates_fn=_gen_phase5b_updates,
                    zhuque_score_fn=lambda trial_paras: score_whole_doc_with_zhuque(
                        trial_paras,
                        zq_client=shared_zq,
                        max_tokens_budget=args.zhuque_budget,
                    ),
                )
                zhuque_eval["refinement"] = {
                    k: ref_out.get(k)
                    for k in (
                        "enabled",
                        "triggered",
                        "target_ai_pct",
                        "max_rounds",
                        "rounds_executed",
                        "accepted_rounds",
                        "stop_reason",
                        "last_error",
                        "initial_ai_pct",
                        "final_ai_pct",
                        "refined_para_indices",
                        "history",
                    )
                }
                if ref_out.get("last_error") and not zhuque_eval.get("error"):
                    zhuque_eval["error"] = f"朱雀闭环精修中断（{ref_out['stop_reason']}）：{ref_out['last_error']}"

                if ref_out["any_accepted"]:
                    # Sync updated paragraphs back to Word document & recompute local 2-para windows!
                    changed_set = set(ref_out["changed_indices"])
                    for rec in results:
                        if rec["body_idx"] in changed_set:
                            _replace_para_preserving_style(doc.paragraphs[rec["doc_para_idx"]], rec["output"])
                    doc.save(str(out_path))

                    new_texts = [r["output"] for r in results]
                    new_wins = [new_texts[i] + "\n" + new_texts[i + 1] for i in range(len(new_texts) - 1)]
                    if new_wins:
                        rescore_proxy = ProxyDetectorScorer(str(proxy_path))
                        new_win_probs = rescore_proxy.predict_ai_probs(new_wins)
                        del rescore_proxy
                        free_gpu_memory()
                        for i, wp in enumerate(new_win_probs):
                            results[i + 1]["final_win_prob"] = round(float(wp), 4)

                    # Update whole_doc metrics to reflect the accepted closed-loop final state
                    fin_m = ref_out["final_metrics"]
                    wd["final"] = fin_m
                    wd["delta_ai_pct"] = round(fin_m["ai_pct"] - wd["orig"]["ai_pct"], 2)
                    wd["delta_confidence"] = round(fin_m["confidence"] - wd["orig"]["confidence"], 4)
                    wd["flagged_windows"] = ref_out["final_flagged_windows"]
                    wd["flagged_para_indices"] = ref_out["final_flagged_para_indices"]

                    # If full per-para mode was requested, refresh ONLY the refined paragraphs cleanly
                    if args.zhuque_eval == "full" and zhuque_eval.get("per_paragraph"):
                        row_by_idx = {row["body_idx"]: row for row in zhuque_eval["per_paragraph"]}
                        for idx in sorted(changed_set):
                            try:
                                r_f = shared_zq.classify(results[idx]["output"], is_merge=False)
                                c_f = round(float(r_f.get("softmax_confidence", 0.0) or 0.0), 4)
                                results[idx]["final_zhuque_conf"] = c_f
                                if idx in row_by_idx:
                                    row_by_idx[idx]["final_conf"] = c_f
                                    row_by_idx[idx]["delta"] = round(c_f - row_by_idx[idx]["orig_conf"], 4)
                            except Exception:
                                break
                        per_rows = zhuque_eval["per_paragraph"]
                        n_per = len(per_rows)
                        if n_per:
                            zhuque_eval["per_paragraph_summary"] = {
                                "evaluated_paras": n_per,
                                "orig_mean_conf": round(statistics.mean(r["orig_conf"] for r in per_rows), 4),
                                "final_mean_conf": round(statistics.mean(r["final_conf"] for r in per_rows), 4),
                                "orig_pass_rate": round(sum(r["orig_conf"] < 0.5 for r in per_rows) / n_per, 4),
                                "final_pass_rate": round(sum(r["final_conf"] < 0.5 for r in per_rows) / n_per, 4),
                            }

                zhuque_eval["usage"] = shared_zq.usage_summary()
        elif zhuque_eval.get("error") or zhuque_eval.get("message"):
            print(f"  [Zhuque Notice] {zhuque_eval.get('error') or zhuque_eval.get('message')}", flush=True)

    n = max(len(results), 1)
    ascii_leaks = sum(1 for r in results if has_cjk_typography_leak(r["output"], source=r["source"]))
    hallucinated_en_paras = sum(
        1
        for r in results
        if r["output"] != r["source"] and has_hallucinated_english_tokens(r["output"], source=r["source"])
    )
    spurious_cjk_space_paras = sum(
        1 for r in results if r["output"] != r["source"] and has_spurious_cjk_punc_space(r["output"])
    )
    rewritten_recs = [r for r in results if r["output"] != r["source"]]
    n_rew = len(rewritten_recs)

    # P1-2 / R-10: Disaggregate fact verification stats transparently.
    # - Never lump `tone_review` into strictly clean verified passes!
    # - Never report a synthetic 1.0 when 0 rewritten paragraphs were LLM-audited (or all were reverted)!
    _verified_clean_statuses = {"pass", "repaired_v5", "rescued_v5", "washed_v5", "zhuque_refined_v5"}
    fact_verified_clean_cnt = sum(1 for r in rewritten_recs if r.get("fact_audit_status") in _verified_clean_statuses)
    fact_tone_review_cnt = sum(1 for r in rewritten_recs if r.get("fact_audit_status") == "tone_review")
    fact_unverified_cnt = sum(1 for r in rewritten_recs if r.get("fact_audit_status") == "unverified_local")
    fact_failed_cnt = sum(
        1
        for r in rewritten_recs
        if r.get("fact_audit_status") not in (_verified_clean_statuses | {"tone_review", "unverified_local"})
    )
    fact_reverted_cnt = sum(1 for r in results if r.get("fact_audit_status") == "reverted_for_fact_safety")
    fact_unchanged_cnt = sum(
        1 for r in results if r["output"] == r["source"] and r.get("fact_audit_status") != "reverted_for_fact_safety"
    )

    fact_audited_rewritten_cnt = fact_verified_clean_cnt + fact_tone_review_cnt + fact_failed_cnt
    # Strictly clean verified rate over LLM-audited rewritten paragraphs ONLY (None when 0 audited!)
    fact_verified_clean_rate = (
        round(fact_verified_clean_cnt / fact_audited_rewritten_cnt, 4) if fact_audited_rewritten_cnt > 0 else None
    )
    # Deprecated alias aligned to strictly clean verified rate (NEVER inflates with unchanged/reverted/tone_review!)
    output_fact_accuracy_rate = (
        fact_verified_clean_rate if (use_llm_fact_critic and fact_audited_rewritten_cnt > 0 and fact_unverified_cnt == 0) else None
    )

    high_risk_recs = [r for r in results if r.get("high_risk_para")]
    unwashed_api_cnt = sum(
        1
        for r in rewritten_recs
        if not _is_v5_washed_strategy(r["selected_strategy"])
    )
    summary = {
        "release_version": release_version_tag,
        "model_version": model_version,
        "pipeline_gate_version": PIPELINE_GATE_VERSION,
        "pipeline_code_sha256": pipeline_code_sha256,
        "input_sha256": input_sha256,
        "proxy_dir": _normalize_repo_rel(args.proxy_dir),
        "local_lora": _normalize_repo_rel(args.local_lora),
        "mode": args.mode,
        "engine": args.engine,
        "local_backend": eff_local_backend,
        "local_gguf": eff_gguf_path.name if eff_gguf_path else None,
        "local_gguf_relpath": _normalize_repo_rel(eff_gguf_path) if eff_gguf_path else None,
        "local_gen_stats": local_gen_stats,
        "fact_check_enabled": use_llm_fact_critic,
        "original_input": str(orig_input_path),
        "input": str(in_path),
        "output": str(out_path),
        "n_paras": len(results),
        "rewritten_count": n_rew,
        "skipped_green_count": sum(r["status"] == "skipped_green" for r in results),
        "high_risk_para_count": len(high_risk_recs),
        "high_risk_rewritten_count": sum(r["output"] != r["source"] for r in high_risk_recs),
        "high_risk_data_verified_count": sum(
            bool(r.get("strict_data_verified")) for r in high_risk_recs if r["output"] != r["source"]
        ),
        "unwashed_api_winner_count": unwashed_api_cnt,
        "rigid_ok_rate": round(sum(r["rigid_ok"] for r in results) / n, 4),
        "rewritten_rigid_ok_rate": round(sum(r["rigid_ok"] for r in rewritten_recs) / n_rew, 4) if n_rew else None,
        "gate_passed_rate": round(sum(r["gate_passed"] for r in results) / n, 4),
        "rewritten_gate_passed_rate": round(sum(r["gate_passed"] for r in rewritten_recs) / n_rew, 4) if n_rew else None,
        "fact_audited_count": fact_audited_rewritten_cnt,
        "fact_audited_rewritten_count": fact_audited_rewritten_cnt,
        "fact_verified_clean_count": fact_verified_clean_cnt,
        "fact_verified_pass_count": fact_verified_clean_cnt,
        "fact_tone_review_count": fact_tone_review_cnt,
        "fact_unverified_count": fact_unverified_cnt,
        "fact_unchanged_count": fact_unchanged_cnt,
        "fact_reverted_count": fact_reverted_cnt,
        "fact_failed_count": fact_failed_cnt,
        "fact_verified_clean_rate": fact_verified_clean_rate,
        "fact_verified_pass_rate": fact_verified_clean_rate,
        "fact_audit_pass_rate": fact_verified_clean_rate,
        "output_fact_accuracy_rate": output_fact_accuracy_rate,
        "binding_verification_mode": "llm_strict_and_deterministic" if use_llm_fact_critic else "deterministic_only_unverified_by_llm",
        "dup_cite_consolidation_policy": "allow_consolidate_identical_cites",
        "phase4b_triggered": len(repair_queue),
        "phase4b_breakdown": dict(phase4b_reason_counts),
        "phase4b_v5_succeeded": phase4b_v5_succeeded,
        "ascii_cjk_punc_leaks": ascii_leaks,
        "hallucinated_en_paras": hallucinated_en_paras,
        "spurious_cjk_space_paras": spurious_cjk_space_paras,
        "orig_v5_mean": round(statistics.mean(r["orig_v5_prob"] for r in results), 4),
        "final_v5_mean": round(statistics.mean(r["final_v5_prob"] for r in results), 4),
        "orig_2para_win_mean": round(statistics.mean(orig_win_probs), 4) if orig_win_probs else 0.0,
        "final_2para_win_mean": round(statistics.mean(new_win_probs), 4) if new_win_probs else 0.0,
        "mean_bge_sim": round(statistics.mean(r["bge_sim"] for r in results), 4),
        "rewritten_mean_bge_sim": round(statistics.mean(r["bge_sim"] for r in rewritten_recs), 4) if n_rew else None,
        "mean_nli_contra": round(statistics.mean(r["nli_contra"] for r in results), 4),
        "rewritten_mean_nli_contra": round(statistics.mean(r["nli_contra"] for r in rewritten_recs), 4) if n_rew else None,
        "winner_breakdown": dict(Counter(r["selected_strategy"] for r in results)),
        "zhuque_eval": zhuque_eval,
        "deepseek_usage": ds_client.usage_summary() if ds_client is not None else {},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    Path(str(rep_prefix) + "_qa.json").write_text(
        json.dumps({"summary": summary, "paragraphs": results}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_html_diff_report(Path(str(rep_prefix) + "_diff_report.html"), orig_input_path.name, summary, results)
    print("\n[Release v1.5 Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
