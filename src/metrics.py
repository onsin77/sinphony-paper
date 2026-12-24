"""Four-dimensional evaluation & anti-reward-hacking scoring metrics.

1. Semantic & Factual Fidelity:
   - BAAI/bge-large-zh-v1.5 cosine similarity (with empirical quantile calibration support)
   - IDEA-CCNL/Erlangshen-Roberta-110M-NLI bidirectional entailment & contradiction checks
   - PlaceholderGuard rigid token preservation (zero drop + zero hallucination)
2. AIGC Risk & Anti-Reward-Hacking:
   - Local RoBERTa proxy probability (sliding-window aggregation for long texts)
   - Sentence-length burstiness (Coefficient of Variation)
   - AI cliché / template transition density
3. Copy Ratio (文字复制比):
   - 13-gram character shingle overlap against source text & reference corpus
4. Fluency (通顺度):
   - Lightweight CausalLM perplexity gating + degenerate repetition / length checks
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .placeholder_guard import GuardResult, check_rigid_tokens
from .runtime import load_hf_with_cache_first

AI_CLICHE_PATTERNS = [
    "综上所述",
    "值得注意的是",
    "总而言之",
    "由此可见",
    "不仅如此",
    "具体而言",
    "换言之",
    "显而易见",
    "毫无疑问",
    "毋庸置疑",
    "与此同时",
    "在此基础上",
    "进一步而言",
    "从某种意义上说",
    "扮演着至关重要的角色",
    "发挥着重要作用",
    "呈现出显著",
    "具有重要意义",
    "提供了新的思路",
    "奠定了坚实基础",
]

_SENT_SPLIT_RE = re.compile(r"[。！？!?；;]+")
_WS_RE = re.compile(r"\s+")


def split_chinese_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    return parts


def compute_cliche_stats(text: str) -> dict[str, float]:
    hits = 0
    for phrase in AI_CLICHE_PATTERNS:
        hits += text.count(phrase)
    char_len = max(len(_WS_RE.sub("", text)), 1)
    density_per_100chars = (hits / char_len) * 100.0
    return {"cliche_hits": float(hits), "cliche_per_100chars": round(density_per_100chars, 4)}


def compute_burstiness(text: str) -> dict[str, float]:
    """Compute sentence-length std & CV (higher CV = more human-like rhythm variation)."""
    sents = split_chinese_sentences(text)
    if len(sents) < 2:
        return {"sent_count": float(len(sents)), "sent_len_std": 0.0, "burstiness_cv": 0.0}
    lengths = np.array([len(_WS_RE.sub("", s)) for s in sents], dtype=np.float32)
    mean_len = float(np.mean(lengths))
    std_len = float(np.std(lengths))
    cv = std_len / mean_len if mean_len > 1e-6 else 0.0
    return {
        "sent_count": float(len(sents)),
        "sent_len_std": round(std_len, 3),
        "burstiness_cv": round(cv, 4),
    }


def extract_13grams(text: str, n: int = 13) -> set[str]:
    clean = re.sub(r"[\s，。、；：！？“”‘’（）()\[\]\-\.\,]+", "", text)
    if len(clean) < n:
        return {clean} if len(clean) >= 5 else set()
    return {clean[i : i + n] for i in range(len(clean) - n + 1)}


def compute_copy_ratio(candidate: str, reference_texts: Iterable[str], n: int = 13) -> float:
    """Compute fraction of candidate's 13-char shingles matched in any reference text."""
    cand_grams = extract_13grams(candidate, n=n)
    if not cand_grams:
        return 0.0
    ref_union: set[str] = set()
    for ref in reference_texts:
        ref_union |= extract_13grams(ref, n=n)
    if not ref_union:
        return 0.0
    matched = len(cand_grams & ref_union)
    return round(matched / len(cand_grams), 4)


def compute_char_ngram_repetition(text: str, n: int = 6) -> float:
    """Detect degenerate looping/gibberish in generated outputs."""
    clean = _WS_RE.sub("", text)
    if len(clean) < n * 2:
        return 0.0
    grams = [clean[i : i + n] for i in range(len(clean) - n + 1)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def _split_aligned_windows(text: str, win_chars: int, stride_chars: int) -> list[str]:
    """Split overlong text into overlapping windows that always cover the full tail."""
    s = (text or "").strip()
    if len(s) <= win_chars:
        return [s]
    chunks: list[str] = []
    start = 0
    while start < len(s):
        end = min(len(s), start + win_chars)
        chunks.append(s[start:end])
        if end >= len(s):
            break
        start += stride_chars
    return chunks


def _split_sentence_chunks(text: str, max_chars: int) -> list[str]:
    """Pack complete sentences into chunks <= max_chars (falling back to overlapping windows only for giant sentences)."""
    s = (text or "").strip()
    if len(s) <= max_chars:
        return [s] if s else [""]
    # Keep sentence terminators attached to each sentence
    raw_parts = re.split(r"(?<=[。！？!?；;])", s)
    sents = [p.strip() for p in raw_parts if p and p.strip()]
    if not sents:
        return _split_aligned_windows(s, win_chars=max_chars, stride_chars=max(64, int(max_chars * 0.78)))

    chunks: list[str] = []
    buf = ""
    for sent in sents:
        if len(sent) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.extend(_split_aligned_windows(sent, win_chars=max_chars, stride_chars=max(64, int(max_chars * 0.78))))
        elif not buf:
            buf = sent
        elif len(buf) + len(sent) <= max_chars:
            buf += sent
        else:
            chunks.append(buf)
            buf = sent
    if buf:
        chunks.append(buf)
    return chunks or [s]


def _char_bigrams(text: str) -> set[str]:
    clean = re.sub(r"[\s，。、；：！？“”‘’（）()\[\]\-\.\,]+", "", text or "")
    if len(clean) < 2:
        return {clean} if clean else set()
    return {clean[i : i + 2] for i in range(len(clean) - 1)}


def _align_chunks_by_overlap(s_chunks: list[str], c_chunks: list[str]) -> list[tuple[str, str]]:
    """Order-invariant & length-shift-tolerant bidirectional alignment between source and candidate chunks (R-13)."""
    if len(s_chunks) == 1 and len(c_chunks) == 1:
        return [(s_chunks[0], c_chunks[0])]
    s_bgs = [_char_bigrams(x) for x in s_chunks]
    c_bgs = [_char_bigrams(x) for x in c_chunks]

    def _jaccard(a: set[str], b: set[str]) -> float:
        if not a or not b:
            return 0.0
        inter = len(a & b)
        return inter / max(len(a | b), 1)

    pair_idx_set: set[tuple[int, int]] = set()
    # Every source chunk aligns to its best matching candidate chunk (catches dropped/corrupted tail)
    for si, sb in enumerate(s_bgs):
        best_ci = max(range(len(c_bgs)), key=lambda ci: (_jaccard(sb, c_bgs[ci]), -abs(si - ci)))
        pair_idx_set.add((si, best_ci))
    # Every candidate chunk aligns to its best matching source chunk (catches hallucinated tail)
    for ci, cb in enumerate(c_bgs):
        best_si = max(range(len(s_bgs)), key=lambda si: (_jaccard(s_bgs[si], cb), -abs(si - ci)))
        pair_idx_set.add((best_si, ci))

    return [(s_chunks[si], c_chunks[ci]) for si, ci in sorted(pair_idx_set)]


def _build_covering_nli_pairs(
    src: str,
    cand: str,
    *,
    max_pair_chars: int = 460,
    chunk_chars: int = 150,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Build asymmetric covering-span (premise, hypothesis) pairs for long-paragraph bidirectional NLI.

    - Forward checks every candidate chunk `c_ch` against a contiguous covering span of source chunks
      (`len(s_span) + len(c_ch) <= max_pair_chars`) so legitimate sentence merges/shifts across chunk
      boundaries are NOT falsely penalized while hallucinations & contradictions remain 100% caught.
    - Backward checks every source chunk `s_ch` against a contiguous covering span of candidate chunks
      so omissions, tail drops, and contradictions remain 100% caught.
    """
    if len(src) + len(cand) <= max_pair_chars:
        return [(src, cand)], [(cand, src)]

    s_chunks = _split_sentence_chunks(src, max_chars=chunk_chars)
    c_chunks = _split_sentence_chunks(cand, max_chars=chunk_chars)
    s_bgs = [_char_bigrams(x) for x in s_chunks]
    c_bgs = [_char_bigrams(x) for x in c_chunks]

    def _best_covering_span(
        hyp: str,
        hyp_bg: set[str],
        hyp_idx: int,
        prem_chunks: list[str],
        prem_bgs: list[set[str]],
    ) -> str:
        if len(prem_chunks) == 1:
            return prem_chunks[0]
        prem_budget = max(chunk_chars, max_pair_chars - len(hyp))
        denom = max(len(hyp_bg), 1)
        best_i = max(
            range(len(prem_chunks)),
            key=lambda i: (
                len(hyp_bg & prem_bgs[i]) / denom,
                len(hyp_bg & prem_bgs[i]) / max(len(hyp_bg | prem_bgs[i]), 1),
                -abs(i - hyp_idx),
            ),
        )
        lo = hi = best_i
        covered = set(hyp_bg & prem_bgs[best_i])
        cur_len = len(prem_chunks[best_i])
        while True:
            uncovered = hyp_bg - covered
            if not uncovered:
                break
            cands_adj: list[tuple[int, int, str]] = []
            if lo > 0 and cur_len + len(prem_chunks[lo - 1]) <= prem_budget:
                gain_l = len(uncovered & prem_bgs[lo - 1])
                if gain_l > 0:
                    cands_adj.append((gain_l, lo - 1, "left"))
            if hi + 1 < len(prem_chunks) and cur_len + len(prem_chunks[hi + 1]) <= prem_budget:
                gain_r = len(uncovered & prem_bgs[hi + 1])
                if gain_r > 0:
                    cands_adj.append((gain_r, hi + 1, "right"))
            if not cands_adj:
                break
            _, pick_idx, side = max(cands_adj, key=lambda t: t[0])
            if side == "left":
                lo = pick_idx
            else:
                hi = pick_idx
            cur_len += len(prem_chunks[pick_idx])
            covered |= hyp_bg & prem_bgs[pick_idx]
        return "".join(prem_chunks[lo : hi + 1])

    fwd_pairs = [
        (_best_covering_span(c_ch, c_bgs[ci], ci, s_chunks, s_bgs), c_ch)
        for ci, c_ch in enumerate(c_chunks)
    ]
    bwd_pairs = [
        (_best_covering_span(s_ch, s_bgs[si], si, c_chunks, c_bgs), s_ch)
        for si, s_ch in enumerate(s_chunks)
    ]
    return fwd_pairs, bwd_pairs


class BgeSimilarityScorer:
    """Wrapper around BAAI/bge-large-zh-v1.5 with sentence-aligned bidirectional long-paragraph windowing."""

    def __init__(self, model_name: str = "BAAI/bge-large-zh-v1.5", device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        st_kwargs = {"dtype": torch.float16} if self.device == "cuda" else {}
        self.model, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: SentenceTransformer(
                name,
                device=self.device,
                model_kwargs=st_kwargs,
                local_files_only=local_files_only,
            ),
            model_name,
        )

    def similarity_batch(self, sources: list[str], candidates: list[str], batch_size: int = 8) -> list[float]:
        assert len(sources) == len(candidates)
        if not sources:
            return []
        # Fast path when all pairs fit comfortably within a single 512-token window
        if all(len(s) <= 440 and len(c) <= 440 for s, c in zip(sources, candidates)):
            src_emb = self.model.encode(sources, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
            cand_emb = self.model.encode(candidates, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False)
            return [float(x) for x in np.sum(src_emb * cand_emb, axis=1).tolist()]

        # Long-paragraph path (R-13): sentence-boundary chunks + bidirectional max-alignment across chunks.
        # Immune to sentence reordering & uneven length expansion, while still catching localized tail drift!
        all_s_chunks: list[str] = []
        all_c_chunks: list[str] = []
        s_ranges: list[tuple[int, int]] = []
        c_ranges: list[tuple[int, int]] = []
        for src, cand in zip(sources, candidates):
            sc = [src] if len(src) <= 440 and len(cand) <= 440 else _split_sentence_chunks(src, max_chars=380)
            cc = [cand] if len(src) <= 440 and len(cand) <= 440 else _split_sentence_chunks(cand, max_chars=380)
            s_ranges.append((len(all_s_chunks), len(all_s_chunks) + len(sc)))
            c_ranges.append((len(all_c_chunks), len(all_c_chunks) + len(cc)))
            all_s_chunks.extend(sc)
            all_c_chunks.extend(cc)

        src_emb = np.asarray(
            self.model.encode(all_s_chunks, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False),
            dtype=np.float32,
        )
        cand_emb = np.asarray(
            self.model.encode(all_c_chunks, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=False),
            dtype=np.float32,
        )

        out_sims: list[float] = []
        for (s0, s1), (c0, c1) in zip(s_ranges, c_ranges):
            sim_mat = src_emb[s0:s1] @ cand_emb[c0:c1].T  # shape (M, K)
            src_cov = np.max(sim_mat, axis=1)  # every source chunk finds its best matching cand chunk
            cand_cov = np.max(sim_mat, axis=0)  # every cand chunk finds its best matching source chunk
            out_sims.append(float(min(float(np.min(src_cov)), float(np.min(cand_cov)))))
        return out_sims

    def calibrate_threshold(
        self,
        positive_pairs: list[tuple[str, str]],
        negative_pairs: list[tuple[str, str]],
        quantile: float = 0.10,
    ) -> dict[str, float]:
        """Measure score separation between valid paraphrases and corrupted/unrelated pairs."""
        pos_sims = self.similarity_batch([a for a, _ in positive_pairs], [b for _, b in positive_pairs])
        neg_sims = self.similarity_batch([a for a, _ in negative_pairs], [b for _, b in negative_pairs])
        pos_arr = np.array(pos_sims, dtype=np.float32)
        neg_arr = np.array(neg_sims, dtype=np.float32)
        suggested = float(np.quantile(pos_arr, quantile)) if len(pos_arr) else 0.86
        return {
            "pos_mean": round(float(np.mean(pos_arr)), 4),
            "pos_p10": round(float(np.quantile(pos_arr, 0.10)), 4),
            "neg_mean": round(float(np.mean(neg_arr)), 4),
            "neg_p90": round(float(np.quantile(neg_arr, 0.90)), 4),
            "suggested_threshold": round(suggested, 4),
        }


@dataclass
class NliResult:
    entail_fwd: float
    entail_bwd: float
    contra_fwd: float
    contra_bwd: float
    bidirectional_entail: float
    max_contradiction: float
    passed: bool


class BidirectionalNliScorer:
    """IDEA-CCNL/Erlangshen-Roberta-110M-NLI bidirectional factual entailment verifier.

    Default Fengshenbang label mapping: 0 = CONTRADICTION, 1 = NEUTRAL, 2 = ENTAILMENT.
    Also inspects `model.config.id2label` dynamically if present.
    """

    def __init__(self, model_name: str = "IDEA-CCNL/Erlangshen-Roberta-110M-NLI", device: str | None = None):
        import torch
        from transformers import BertForSequenceClassification, BertTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        nli_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.tokenizer, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: BertTokenizer.from_pretrained(name, local_files_only=local_files_only),
            model_name,
        )
        nli_model, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: BertForSequenceClassification.from_pretrained(
                name, dtype=nli_dtype, use_kernels=False, local_files_only=local_files_only
            ),
            model_name,
        )
        self.model = nli_model.to(self.device)
        self.model.eval()

        id2label = {int(k): str(v).upper() for k, v in getattr(self.model.config, "id2label", {}).items()}
        self.contra_idx = 0
        self.entail_idx = 2
        for idx, lbl in id2label.items():
            if "CONTRAD" in lbl:
                self.contra_idx = idx
            elif "ENTAIL" in lbl:
                self.entail_idx = idx

    def _predict_pairs(self, premises: list[str], hypotheses: list[str], batch_size: int = 8) -> tuple[list[float], list[float]]:
        import torch

        entails: list[float] = []
        contras: list[float] = []
        with torch.no_grad():
            for i in range(0, len(premises), batch_size):
                p_batch = premises[i : i + batch_size]
                h_batch = hypotheses[i : i + batch_size]
                enc = self.tokenizer(
                    p_batch,
                    h_batch,
                    truncation=True,
                    max_length=512,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)
                entails.extend(probs[:, self.entail_idx].cpu().tolist())
                contras.extend(probs[:, self.contra_idx].cpu().tolist())
        return entails, contras

    def score_batch(
        self,
        sources: list[str],
        candidates: list[str],
        entail_min: float = 0.50,
        contra_max: float = 0.25,
    ) -> list[NliResult]:
        if not sources:
            return []
        # P1-8 + V6.4 covering-span NLI: Pairwise NLI shares a 512-token budget across (premise + hypothesis).
        # Use asymmetric covering spans so sentence boundary shifts across chunks do not cause false entailment
        # drops while hallucinations, omissions, and tail contradictions remain 100% caught.
        fwd_prems: list[str] = []
        fwd_hyps: list[str] = []
        fwd_owners: list[int] = []
        bwd_prems: list[str] = []
        bwd_hyps: list[str] = []
        bwd_owners: list[int] = []
        for idx, (src, cand) in enumerate(zip(sources, candidates)):
            f_pairs, b_pairs = _build_covering_nli_pairs(src, cand)
            for p_txt, h_txt in f_pairs:
                fwd_prems.append(p_txt)
                fwd_hyps.append(h_txt)
                fwd_owners.append(idx)
            for p_txt, h_txt in b_pairs:
                bwd_prems.append(p_txt)
                bwd_hyps.append(h_txt)
                bwd_owners.append(idx)

        ent_f, con_f = self._predict_pairs(fwd_prems, fwd_hyps)
        ent_b, con_b = self._predict_pairs(bwd_prems, bwd_hyps)

        fwd_grouped: list[list[tuple[float, float]]] = [[] for _ in sources]
        for owner, ef, cf in zip(fwd_owners, ent_f, con_f):
            fwd_grouped[owner].append((ef, cf))
        bwd_grouped: list[list[tuple[float, float]]] = [[] for _ in sources]
        for owner, eb, cb in zip(bwd_owners, ent_b, con_b):
            bwd_grouped[owner].append((eb, cb))

        results: list[NliResult] = []
        for f_tuples, b_tuples in zip(fwd_grouped, bwd_grouped):
            ef = min(t[0] for t in f_tuples)
            cf = max(t[1] for t in f_tuples)
            eb = min(t[0] for t in b_tuples)
            cb = max(t[1] for t in b_tuples)
            bi_ent = min(ef, eb)
            max_con = max(cf, cb)
            passed = (bi_ent >= entail_min) and (max_con <= contra_max)
            results.append(
                NliResult(
                    entail_fwd=round(ef, 4),
                    entail_bwd=round(eb, 4),
                    contra_fwd=round(cf, 4),
                    contra_bwd=round(cb, 4),
                    bidirectional_entail=round(bi_ent, 4),
                    max_contradiction=round(max_con, 4),
                    passed=passed,
                )
            )
        return results


class ProxyDetectorScorer:
    """Dynamic-padded batched sliding-window inference wrapper for the fine-tuned VIP/Zhuque proxy classifier."""

    def __init__(self, model_dir: str, device: str | None = None, max_length: int = 512, stride: int = 256):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length
        self.stride = stride
        proxy_dtype = (
            torch.bfloat16
            if (self.device == "cuda" and torch.cuda.is_bf16_supported())
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        self.tokenizer, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: AutoTokenizer.from_pretrained(name, local_files_only=local_files_only),
            model_dir,
        )
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "right"
        proxy_model, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: AutoModelForSequenceClassification.from_pretrained(
                name, dtype=proxy_dtype, use_kernels=False, local_files_only=local_files_only
            ),
            model_dir,
        )
        self.model = proxy_model.to(self.device)
        if getattr(self.model.config, "pad_token_id", None) is None and self.tokenizer.pad_token_id is not None:
            self.model.config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()

    def predict_ai_probs(self, texts: list[str], batch_size: int = 16) -> list[float]:
        import torch

        if not texts:
            return []

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = (
            self.tokenizer.pad_token_id
            if self.tokenizer.pad_token_id is not None
            else (self.tokenizer.eos_token_id or 0)
        )
        prefix = [cls_id] if cls_id is not None else []
        suffix = [sep_id] if sep_id is not None else []
        eff_limit = max(1, self.max_length - len(prefix) - len(suffix))

        flat_seqs: list[list[int]] = []
        owners: list[int] = []
        for idx, txt in enumerate(texts):
            ids = self.tokenizer.encode(txt or "", add_special_tokens=False)
            if not ids:
                flat_seqs.append(prefix + [pad_id] + suffix)
                owners.append(idx)
                continue
            start = 0
            while start < len(ids):
                chunk = ids[start : start + eff_limit]
                flat_seqs.append(prefix + chunk + suffix)
                owners.append(idx)
                if start + eff_limit >= len(ids):
                    break
                start += self.stride

        win_probs_by_idx: list[list[float]] = [[] for _ in texts]
        with torch.no_grad():
            for st in range(0, len(flat_seqs), batch_size):
                batch_seqs = flat_seqs[st : st + batch_size]
                batch_owners = owners[st : st + batch_size]
                max_len = max(len(s) for s in batch_seqs)
                padded_ids = []
                padded_attn = []
                for s in batch_seqs:
                    pad_n = max_len - len(s)
                    padded_ids.append(s + [pad_id] * pad_n)
                    padded_attn.append([1] * len(s) + [0] * pad_n)
                enc = {
                    "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=self.device),
                    "attention_mask": torch.tensor(padded_attn, dtype=torch.long, device=self.device),
                }
                logits = self.model(**enc).logits.float()
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().tolist()
                for owner, p in zip(batch_owners, probs):
                    win_probs_by_idx[owner].append(float(p))

        probs_out: list[float] = []
        for wp in win_probs_by_idx:
            # Combine mean and max so a localized AI chunk in a long paragraph still surfaces
            agg = 0.6 * float(np.mean(wp)) + 0.4 * float(np.max(wp))
            probs_out.append(round(agg, 4))
        return probs_out


class FluencyPerplexityScorer:
    """Lightweight CausalLM perplexity scorer for detecting broken/unreadable rewrites."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-0.5B", device: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        self.tokenizer, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: AutoTokenizer.from_pretrained(name, local_files_only=local_files_only),
            model_name,
        )
        ppl_model, _ = load_hf_with_cache_first(
            lambda name, local_files_only=False: AutoModelForCausalLM.from_pretrained(
                name,
                dtype=dtype,
                low_cpu_mem_usage=True,
                use_kernels=False,
                local_files_only=local_files_only,
            ),
            model_name,
        )
        self.model = ppl_model.to(self.device)
        self.model.eval()

    def score_ppl_and_curvature(self, texts: list[str], max_length: int = 768) -> tuple[list[float], list[float]]:
        """Compute CausalLM perplexity and Fast-DetectGPT analytical conditional probability curvature d(x).

        Uses exact closed-form conditional expectation & variance over next-token logits (ICLR 2024 Eq. 4)
        from the single forward pass without extra sampling calls.
        """
        import torch
        import torch.nn.functional as F

        ppls: list[float] = []
        curvs: list[float] = []
        with torch.no_grad():
            for txt in texts:
                if not txt.strip():
                    ppls.append(9999.0)
                    curvs.append(0.0)
                    continue
                if hasattr(self.tokenizer, "encode"):
                    raw_ids = self.tokenizer.encode(txt, add_special_tokens=True)
                else:
                    raw_ids = self.tokenizer(txt, truncation=True, max_length=max_length, return_tensors="pt")["input_ids"][0].tolist()
                if len(raw_ids) < 6:
                    ppls.append(9999.0)
                    curvs.append(0.0)
                    continue
                # P1-8: Window overlong texts instead of silently truncating past max_length
                overlap = min(128, max(1, max_length // 4))
                stride = max(1, max_length - overlap)
                win_ppls: list[float] = []
                win_curvs: list[float] = []
                start = 0
                while start < len(raw_ids):
                    chunk_ids = raw_ids[start : start + max_length]
                    if len(chunk_ids) < 6 and win_ppls:
                        break
                    input_ids = torch.tensor([chunk_ids], dtype=torch.long, device=self.device)
                    logits = self.model(input_ids=input_ids).logits
                    shift_logits = logits[:, :-1, :].float()
                    shift_labels = input_ids[:, 1:]

                    log_probs = F.log_softmax(shift_logits, dim=-1)
                    probs = log_probs.exp()
                    token_logp = log_probs.gather(dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(-1)

                    mu = (probs * log_probs).sum(dim=-1)
                    var = (probs * (log_probs ** 2)).sum(dim=-1) - (mu ** 2)
                    var = torch.clamp(var, min=0.0)

                    nll = -token_logp.mean().item()
                    win_ppls.append(math.exp(min(nll, 12.0)))
                    denom = torch.sqrt(var.sum() + 1e-6).item()
                    win_curvs.append(float((token_logp - mu).sum().item() / denom))
                    if start + max_length >= len(raw_ids):
                        break
                    start += stride
                # R-13: Lower PPL = more AI-like (higher risk penalty), so min(win_ppls) catches worst AI window!
                ppls.append(round(min(win_ppls), 3))
                # Higher Fast-DetectGPT curvature d(x) = more AI-like, so max(win_curvs) catches worst AI window!
                curvs.append(round(float(max(win_curvs)), 4))
        return ppls, curvs

    def score_batch(self, texts: list[str], max_length: int = 768) -> list[float]:
        ppls, _ = self.score_ppl_and_curvature(texts, max_length=max_length)
        return ppls


def compute_composite_ai_risk(
    proxy_ai_prob: float,
    cliche_per_100chars: float,
    burstiness_cv: float,
    curvature_d: float | None = None,
) -> float:
    """Anti-reward-hacking composite risk score in [0, 1] (lower = more human-like).

    Combines supervised RoBERTa proxy score, cliché density, sentence-length burstiness,
    and (when available) zero-shot Fast-DetectGPT analytical conditional curvature.
    """
    cliche_pen = min(cliche_per_100chars / 1.5, 1.0)
    # Low CV (<0.25) indicates uniform AI pacing; CV >= 0.45 gets 0 penalty
    burst_pen = max(0.0, min(1.0, (0.45 - burstiness_cv) / 0.35))
    if curvature_d is not None:
        curv_pen = 1.0 / (1.0 + math.exp(-(curvature_d - 1.5) / 1.2))
        score = 0.55 * proxy_ai_prob + 0.20 * curv_pen + 0.125 * cliche_pen + 0.125 * burst_pen
    else:
        score = 0.70 * proxy_ai_prob + 0.15 * cliche_pen + 0.15 * burst_pen
    return round(float(score), 4)


def verify_factual_gate(
    source: str,
    candidate: str,
    bge_sim: float,
    nli_res: NliResult,
    copy_ext_ratio: float = 0.0,
    copy_src_ratio: float | None = None,
    ppl: float | None = None,
    bge_min: float = 0.86,
    copy_ext_max: float = 0.16,
    copy_src_max: float = 0.55,
    ppl_min: float = 2.5,
    ppl_max: float = 160.0,
    terms: Iterable[str] | None = None,
) -> tuple[bool, list[str], GuardResult]:
    """Unified hard-constraint gate checking rigid tokens, BGE, bidirectional NLI, dual copy ratios, & fluency."""
    reasons: list[str] = []
    guard = check_rigid_tokens(source, candidate, terms=terms, forbid_hallucinated=True)
    if not guard.passed:
        if guard.missing:
            reasons.append(f"missing_rigid:{','.join(guard.missing[:4])}")
        if guard.hallucinated:
            reasons.append(f"hallucinated_rigid:{','.join(guard.hallucinated[:4])}")

    if bge_sim < bge_min:
        reasons.append(f"low_bge:{bge_sim:.3f}<{bge_min}")
    if not nli_res.passed:
        reasons.append(
            f"nli_fail:ent={nli_res.bidirectional_entail:.3f},con={nli_res.max_contradiction:.3f}"
        )
    if copy_ext_ratio > copy_ext_max:
        reasons.append(f"high_ext_copy:{copy_ext_ratio:.3f}>{copy_ext_max}")
    if copy_src_ratio is not None and copy_src_ratio > copy_src_max:
        reasons.append(f"high_src_copy:{copy_src_ratio:.3f}>{copy_src_max}")
    rep = compute_char_ngram_repetition(candidate)
    if rep > 0.20:
        reasons.append(f"degenerate_rep:{rep:.3f}")
    if ppl is not None and not (ppl_min <= ppl <= ppl_max):
        reasons.append(f"abnormal_ppl:{ppl:.1f}")
    if len(candidate.strip()) < max(30, int(len(source.strip()) * 0.45)):
        reasons.append("too_short")

    return len(reasons) == 0, reasons, guard
