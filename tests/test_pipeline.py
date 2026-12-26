"""Automated unit test suite covering critical audit fixes before GPU execution."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.metrics import (
    FluencyPerplexityScorer,
    compute_burstiness,
    compute_cliche_stats,
    compute_composite_ai_risk,
    compute_copy_ratio,
)
from src.placeholder_guard import (
    align_placeholders_pair,
    check_rigid_tokens,
    extract_rigid_tokens,
    protect_with_placeholders,
    restore_placeholders,
)
from src.prompts import build_messages, format_dpo_prompt
from src.runtime import (
    PROJECT_ROOT,
    ResponseOnlyDataCollator,
    chunked_causal_lm_loss,
    load_config,
    sanitize_qwen_instruct_tokenizer,
)
from src.vip_report_parser import align_paragraphs_with_vip_annotations, parse_vip_annotations, sliding_window_chunks


class _MockQwenTokenizer:
    """Minimal deterministic tokenizer simulating Qwen2.5 ChatML tokens for CPU unit tests."""

    pad_token_id = 0
    eos_token_id = 2
    cls_token_id = 101
    sep_token_id = 102

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "system": 8948,
            "user": 872,
            "assistant": 77091,
            "\n": 198,
        }
        self._next_id = 200

    def _tok_id(self, piece: str) -> int:
        if piece not in self.vocab:
            self.vocab[piece] = self._next_id
            self._next_id += 1
        return self.vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False, truncation: bool = False, max_length: int = 4096) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            if text.startswith("<|im_start|>", i):
                ids.append(self.vocab["<|im_start|>"])
                i += len("<|im_start|>")
            elif text.startswith("<|im_end|>", i):
                ids.append(self.vocab["<|im_end|>"])
                i += len("<|im_end|>")
            elif text.startswith("assistant", i):
                ids.append(self.vocab["assistant"])
                i += len("assistant")
            elif text.startswith("system", i):
                ids.append(self.vocab["system"])
                i += len("system")
            elif text.startswith("user", i):
                ids.append(self.vocab["user"])
                i += len("user")
            else:
                ids.append(self._tok_id(text[i]))
                i += 1
        if truncation and len(ids) > max_length:
            ids = ids[:max_length]
        return ids

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool = False, add_generation_prompt: bool = False) -> str:
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        text = "".join(parts)
        return self.encode(text) if tokenize else text

    def __call__(self, text: str, truncation: bool = True, max_length: int = 512, padding: str = "max_length", return_tensors: str = "pt"):
        import torch

        ids = self.encode(text)[: max_length - 2]
        seq = [self.cls_token_id] + ids + [self.sep_token_id]
        attn = [1] * len(seq)
        if padding == "max_length":
            pad_n = max_length - len(seq)
            seq += [self.pad_token_id] * pad_n
            attn += [0] * pad_n
        return {
            "input_ids": torch.tensor([seq], dtype=torch.long),
            "attention_mask": torch.tensor([attn], dtype=torch.long),
        }


def test_placeholder_guard_extraction_and_bidirectional_checks() -> None:
    src = (
        "实验表明，在 450 ℃ 条件下，CoMo/Al2O3 催化剂转化率达到 87.4 % [12]；"
        "与对照组相比差异显著（p < 0.001），区间覆盖 [1–3] 与［4, 5］，公式满足 $E=mc^2$。"
    )
    toks = extract_rigid_tokens(src, terms=["CoMo/Al2O3"])
    norms = [t.norm for t in toks]

    # [12] must be extracted strictly as CITE:[12], NOT duplicated as NUM:12
    assert "CITE:[12]" in norms
    assert "NUM:12" not in norms
    assert "CITE:[1-3]" in norms
    assert "CITE:[4,5]" in norms
    assert "NUM:450℃" in norms
    assert "NUM:87.4%" in norms
    assert "STAT:p<0.001" in norms
    assert "EQ:$E=mc^2$" in norms
    assert "TERM:CoMo/Al2O3" in norms

    # Legitimate rewrite normalizing spaces and °C -> ℃ should PASS
    good_rewrite = (
        "当温度维持在 450 °C 时，CoMo/Al2O3 催化体系转化率升至 87.4%[12]，"
        "显著优于对照组(p<0.001)[1-3][4,5]，其能量关系符合 $E=mc^2$。"
    )
    res_good = check_rigid_tokens(src, good_rewrite, terms=["CoMo/Al2O3"])
    assert res_good.passed, f"Unexpected failure: missing={res_good.missing}, hall={res_good.hallucinated}"

    # Missing datum -> FAIL
    dropped = good_rewrite.replace("87.4%[12]", "较高水平[12]")
    res_drop = check_rigid_tokens(src, dropped, terms=["CoMo/Al2O3"])
    assert not res_drop.passed
    assert "NUM:87.4%" in res_drop.missing

    # Hallucinated new number / citation -> FAIL
    hallucinated = good_rewrite + " 此外在 2025 年补充测试中性能提升至 93.1% [99]。"
    res_hall = check_rigid_tokens(src, hallucinated, terms=["CoMo/Al2O3"])
    assert not res_hall.passed
    assert any("93.1%" in x or "[99]" in x for x in res_hall.hallucinated)

    # Placeholder round-trip
    masked, mapping = protect_with_placeholders(src, terms=["CoMo/Al2O3"])
    assert "⟦" in masked
    restored, intact = restore_placeholders(masked, mapping)
    assert intact
    assert restored == src


def test_response_only_collator() -> None:
    tok = _MockQwenTokenizer()
    msgs = build_messages(source_para="综上所述，实验结果良好。", target_para="实验效果较好。")
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    collator = ResponseOnlyDataCollator(tok, response_template="<|im_start|>assistant\n", max_length=512)

    batch = collator([{"text": text}, {"text": text + "补充句。"}])
    ids_0 = batch["input_ids"][0].tolist()
    labels_0 = batch["labels"][0].tolist()

    # Locate assistant header end
    header = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
    start_idx = -1
    for i in range(len(ids_0) - len(header) + 1):
        if ids_0[i : i + len(header)] == header:
            start_idx = i + len(header)
            break
    assert start_idx > 0

    # All prompt tokens strictly masked to -100
    assert all(lbl == -100 for lbl in labels_0[:start_idx])
    # Response tokens unmasked (until padding)
    target_part = labels_0[start_idx:]
    non_pad = [x for x in target_part if x != -100]
    assert len(non_pad) > 0
    assert non_pad == [x for x in ids_0[start_idx:] if x != tok.pad_token_id]


def test_chat_template_alignment() -> None:
    tok = _MockQwenTokenizer()
    src = "综上所述，本方法具备较高的准确性。"
    ctx = "前文讨论了基线模型缺陷。"
    tgt = "该方法准确率较高。"

    sft_text = tok.apply_chat_template(build_messages(src, tgt, ctx), tokenize=False, add_generation_prompt=False)
    dpo_prompt = format_dpo_prompt(tok, src, ctx)

    assert dpo_prompt.endswith("<|im_start|>assistant\n")
    assert sft_text.startswith(dpo_prompt)
    assert sft_text[len(dpo_prompt) :].startswith(tgt)


def test_copy_ratio_13gram_and_heuristics() -> None:
    src = "在 420 ℃ 的固定床反应条件下，经柠檬酸改性后的催化剂将二苯并噻吩转化率提升至 91.8 %。"
    verbatim = src
    paraphrase = "固定床反应器升温至 420 ℃ 时，经柠檬酸修饰的催化材料把二苯并噻吩转化率推高到 91.8 %。"

    assert compute_copy_ratio(verbatim, [src]) == 1.0
    assert compute_copy_ratio(paraphrase, [src]) < 0.15

    c_stat = compute_cliche_stats("综上所述，值得注意的是，该方案具有重要意义。")
    assert c_stat["cliche_hits"] >= 3
    b_stat = compute_burstiness("第一句很短。第二句稍微长一些包含更多修饰词和实验参数描述。第三句再简短收尾。")
    assert b_stat["burstiness_cv"] > 0.25


def test_vip_report_parser_and_sliding_windows() -> None:
    report = """
    [重度] 综上所述，随着温度不断升高，催化剂转化率呈现先升后降趋势。
    [轻度] 本文采用对比实验进一步验证了算法在不同负载条件下的稳定性。
    """
    paras = [
        "综上所述，随着温度不断升高，催化剂转化率呈现先升后降趋势，且在 450 ℃ 达到峰值。",
        "另一段完全正常的人类实验记录，描述样品洗涤、真空干燥与称量流程。",
        "本文采用对比实验进一步验证了算法在不同负载条件下的稳定性及收敛速度。",
    ]
    anns = parse_vip_annotations(report)
    aligned = align_paragraphs_with_vip_annotations(paras, anns)

    assert aligned[0]["label"] == 1 and aligned[0]["soft_label"] == 1.0
    assert aligned[1]["label"] == 0 and aligned[1]["soft_label"] == 0.0
    assert aligned[2]["severity"] == "轻度" and aligned[2]["weight"] == 0.50

    tok = _MockQwenTokenizer()
    long_text = "实验数据记录显示温度升高导致转化率变化。" * 80  # > 1000 chars -> > 512 tokens
    windows = sliding_window_chunks(long_text, tok, max_length=128, stride=64)
    assert len(windows) >= 10
    assert windows[0]["input_ids"].shape == (1, 128)


def test_align_placeholders_pair() -> None:
    cfg = load_config()
    assert "CoMo/Al2O3" in cfg["protected_terms"]

    src = "综上所述，在 450 ℃ 下 CoMo/Al2O3 使转化率升至 87.4 % [12]，重复测试 450 ℃ 维持稳定。"
    tgt_ok = "在 450 °C 条件下，CoMo/Al2O3 催化剂取得 87.4% 的转化率[12]。"
    m_src, m_tgt, mapping, ok = align_placeholders_pair(src, tgt_ok, terms=cfg["protected_terms"])

    assert ok
    assert "⟦" in m_src and "⟦" in m_tgt
    # Same value 450 ℃ and 450 °C map to identical placeholder ID
    assert m_src.count("⟦NUM_") >= 2
    for ph in mapping:
        assert ph in m_tgt

    # Restoring target restores clean rigid tokens (unique set passes, while strict multiset catches dropped duplicate 450℃)
    restored, intact = restore_placeholders(m_tgt, mapping)
    assert intact
    assert check_rigid_tokens(src, restored, terms=cfg["protected_terms"], strict_multiset=False).passed
    assert not check_rigid_tokens(src, restored, terms=cfg["protected_terms"], strict_multiset=True).passed

    # Tampered target with extra hallucinated percentage must fail alignment
    tgt_bad = tgt_ok + " 副产物控制在 2.1%。"
    _, _, _, ok_bad = align_placeholders_pair(src, tgt_bad, terms=cfg["protected_terms"])
    assert not ok_bad


def test_fast_detect_curvature_math() -> None:
    class _DummyTokenizer:
        def __call__(self, text: str, truncation: bool = True, max_length: int = 768, return_tensors: str = "pt"):
            n = 12 if "high_prob" in text else 12
            ids = torch.arange(1, n + 1, dtype=torch.long).unsqueeze(0)
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class _DummyLM:
        def __init__(self, sharp_target: bool) -> None:
            self.sharp = sharp_target

        def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
            bsz, seq = input_ids.shape
            vocab = 20
            logits = torch.zeros((bsz, seq, vocab), dtype=torch.float32)
            for t in range(seq - 1):
                target_tok = int(input_ids[0, t + 1].item())
                if self.sharp:
                    # Model assigns high probability to the exact actual next token (AI-like peaked choice)
                    logits[0, t, target_tok] = 3.5
                    logits[0, t, (target_tok + 1) % vocab] = 1.5
                else:
                    # Model prefers another token while actual token is less probable (human-like surprise)
                    logits[0, t, (target_tok + 1) % vocab] = 3.5
                    logits[0, t, target_tok] = 0.2
            return SimpleNamespace(logits=logits)

    scorer = FluencyPerplexityScorer.__new__(FluencyPerplexityScorer)
    scorer.device = "cpu"
    scorer.tokenizer = _DummyTokenizer()

    scorer.model = _DummyLM(sharp_target=True)
    ppls_ai, curvs_ai = scorer.score_ppl_and_curvature(["high_prob_text"])

    scorer.model = _DummyLM(sharp_target=False)
    ppls_hm, curvs_hm = scorer.score_ppl_and_curvature(["human_surprise_text"])

    assert not torch.isnan(torch.tensor(curvs_ai[0]))
    assert curvs_ai[0] > curvs_hm[0]
    assert ppls_ai[0] < ppls_hm[0]
    assert compute_composite_ai_risk(0.8, 0.5, 0.2, curvature_d=curvs_ai[0]) > compute_composite_ai_risk(
        0.2, 0.0, 0.5, curvature_d=curvs_hm[0]
    )


def test_rewrite_docx_preserves_structure_and_omml(tmp_path: Path) -> None:
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls, qn
    from scripts.rewrite_docx import process_docx

    src_docx = tmp_path / "sample_thesis.docx"
    doc = Document()
    doc.add_heading("基于纳米催化剂的加氢脱硫实验研究", level=0)
    doc.add_heading("1. 实验结果与讨论", level=1)

    p_body1 = doc.add_paragraph()
    r1 = p_body1.add_run(
        "综上所述，值得注意的是，在 420 ℃ 的固定床反应器中，改性催化剂将转化率从 76.4 % 提高到了 91.8 % [12]。实验重复三次后结果保持稳定。"
    )
    r1.font.name = "Times New Roman"
    r1._r.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "宋体")

    # Paragraph with OMML inline math formula -> must be skipped untouched
    p_math = doc.add_paragraph("由公式计算可得系统表观活化能表达式如下所示：")
    omml = parse_xml(
        f'<m:oMathPara {nsdecls("m")}><m:oMath><m:r><m:t>E=mc^2</m:t></m:r></m:oMath></m:oMathPara>'
    )
    p_math._p.append(omml)

    doc.add_paragraph("图 1 催化剂转化率随温度变化曲线图")

    tbl = doc.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "温度"
    tbl.cell(0, 1).text = "转化率"
    tbl.cell(1, 0).text = "420 ℃"
    tbl.cell(1, 1).text = "91.8 %"

    doc.add_heading("参考文献", level=1)
    ref_text = "[12] 张三, 李四. 固定床加氢脱硫催化动力学研究[J]. 化工学报, 2021, 72(4): 101-108."
    doc.add_paragraph(ref_text)
    doc.save(str(src_docx))

    rewritten_body = "固定床反应器在 420 ℃ 下运行时，改性催化剂把转化率由 76.4 % 推升至 91.8 % [12]，且三次重复实验结论一致。"

    def _mock_rewriter(paras: list[str], contexts: list[str]) -> list[dict]:
        assert len(paras) == 1
        assert "420 ℃" in paras[0]
        return [{"source": paras[0], "rewritten": rewritten_body, "fallback": False, "valid_count": 3, "bge_sim": 0.96, "nli_entail": 0.92, "nli_contra": 0.01}]

    polished, diff_doc, stats = process_docx(src_docx, output_dir=tmp_path, rewriter_fn=_mock_rewriter)
    assert polished.exists() and diff_doc.exists()
    assert stats["eligible"] == 1 and stats["rewritten"] == 1

    out_doc = Document(str(polished))
    texts = [p.text.strip() for p in out_doc.paragraphs if p.text.strip()]
    assert "基于纳米催化剂的加氢脱硫实验研究" in texts
    assert "1. 实验结果与讨论" in texts
    assert rewritten_body in texts
    assert "图 1 催化剂转化率随温度变化曲线图" in texts
    assert ref_text in texts
    # Verify OMML math XML survived intact and table survived intact
    assert any("oMath" in el.tag for p in out_doc.paragraphs for el in p._p.iter())
    assert out_doc.tables[0].cell(1, 1).text == "91.8 %"
    # Verify eastAsia font preserved on rewritten body paragraph
    rewritten_para = next(p for p in out_doc.paragraphs if p.text.strip() == rewritten_body)
    rf = rewritten_para.runs[0]._r.find(qn("w:rPr")).find(qn("w:rFonts"))
    assert rf.get(qn("w:eastAsia")) == "宋体"


def test_sanitize_qwen_instruct_tokenizer() -> None:
    from jinja2 import Template

    class _BuggyUnslothTok:
        chat_template = (
            "{%- if messages[0].role == 'system' %}{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}{%- endif %}"
            "{%- for message in messages %}"
            "{%- if message.role == 'user' %}{{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' }}"
            "{%- elif message.role == 'assistant' %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' + message.content + '<|im_end|>\\n' }}"
            "{%- endif %}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
        )
        pad_token = "<|vision_pad|>"
        eos_token = "<|im_end|>"

        def get_vocab(self) -> dict[str, int]:
            return {"<|endoftext|>": 151643, "<|im_end|>": 151645, "<|vision_pad|>": 151654}

    tok = sanitize_qwen_instruct_tokenizer(_BuggyUnslothTok(), "unsloth/Qwen3-4B-Instruct-2507-bnb-4bit")
    assert "<think>" not in tok.chat_template
    assert tok.pad_token == "<|endoftext|>"

    msgs = build_messages("输入段落", "改写输出", "前文", use_placeholders=True)
    rendered = Template(tok.chat_template).render(messages=msgs, add_generation_prompt=False, tools=None)
    assert "<think>" not in rendered
    assert "<|im_start|>assistant\n改写输出<|im_end|>" in rendered


def test_chunked_causal_lm_loss_equivalence() -> None:
    import torch.nn.functional as F

    torch.manual_seed(7)
    logits_ref = torch.randn(1, 300, 128, dtype=torch.bfloat16, requires_grad=True)
    logits_chk = logits_ref.detach().clone().requires_grad_(True)
    labels = torch.full((1, 300), -100, dtype=torch.long)
    labels[0, 180:] = torch.randint(0, 128, (120,))

    ref_loss = (
        F.cross_entropy(
            logits_ref[:, :-1, :].reshape(-1, 128).float(),
            labels[:, 1:].reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        / 120.0
    )
    ref_loss.backward()

    chk_loss = chunked_causal_lm_loss({"logits": logits_chk}, labels, num_items_in_batch=120, chunk_size=64)
    chk_loss.backward()

    assert float((ref_loss.detach() - chk_loss.detach()).abs()) < 1e-6
    assert float((logits_ref.grad - logits_chk.grad).abs().max()) < 1e-5


def test_acronym_word_boundary_and_zhuque_cache(tmp_path: Path) -> None:
    from src.zhuque_client import ZhuqueBudgetExceededError, ZhuqueClient, _cache_key

    # TEM must NOT match inside TEMPO or SYSTEM, yet must match standalone TEM / 经TEM表征
    text = "使用 TEMPO-IL 作为催化剂并通过 TEM 观察其微观形貌，同时记录经TEM表征后的结果。"
    toks = [t.raw for t in extract_rigid_tokens(text, terms=["TEM"])]
    assert toks == ["TEM", "TEM"]

    # ZhuqueClient disk cache hit + hard budget enforcement (offline, 0 network calls)
    cache_file = tmp_path / "zq_cache.jsonl"
    client = ZhuqueClient(api_key="dummy-key", cache_path=cache_file, max_tokens_budget=10)
    k = _cache_key("测试段落", False)
    client._save_cache_entry(
        k,
        {
            "status": "success",
            "softmax_confidence": 0.1234,
            "ratio_confidence": 0.0,
            "labels_ratio": {"0": 1.0, "1": 0.0, "2": 0.0},
            "segment_labels": [{"text": "测试段落", "label": 0, "conf": 0.1234}],
            "makers_models_usage": {"total_tokens": 15},
        },
    )
    res = client.classify("测试段落", is_merge=False)
    assert res["softmax_confidence"] == 0.1234
    assert client.session_cache_hits == 1
    assert client.session_billed_tokens == 0

    client.session_billed_tokens = 10
    with pytest.raises(ZhuqueBudgetExceededError):
        client.classify("未缓存的新段落", is_merge=False)


def test_deepseek_client_cache_budget_and_qwen_sliding_window(tmp_path: Path) -> None:
    from src.auto_deaigc_engine import compute_hybrid_risk
    from src.deepseek_client import DeepSeekBudgetExceededError, DeepSeekClient, _cache_key as ds_cache_key

    # DeepSeekClient disk cache hit + hard budget guard (offline, 0 network calls)
    cache_file = tmp_path / "ds_cache.jsonl"
    ds = DeepSeekClient(api_key="dummy-key", cache_path=cache_file, max_tokens_budget=50)
    msgs = [{"role": "user", "content": "测试改写"}]
    k = ds_cache_key("deepseek-chat", msgs, 0.7, 0.92, 400)
    ds._save_cache_entry(k, "缓存改写结果", {"total_tokens": 20}, "deepseek-chat")
    assert ds.chat(msgs, temperature=0.7, top_p=0.92, max_tokens=400) == "缓存改写结果"
    assert ds.session_cache_hits == 1

    ds.session_total_tokens = 50
    with pytest.raises(DeepSeekBudgetExceededError):
        ds.chat([{"role": "user", "content": "新的未缓存请求"}])

    # Hybrid risk monotonicity: lower v35_prob + higher burstiness + higher PPL => lower risk
    r_ai = compute_hybrid_risk(v35_prob=0.85, cliche_per_100chars=1.0, burstiness_cv=0.20, ppl=25.0)
    r_hu = compute_hybrid_risk(v35_prob=0.10, cliche_per_100chars=0.0, burstiness_cv=0.55, ppl=75.0)
    assert r_hu < 0.15 and r_ai > 0.75

    # Qwen-style tokenizer without CLS/SEP must not inject None into sliding_window_chunks
    class _QwenNoClsTok(_MockQwenTokenizer):
        cls_token_id = None
        sep_token_id = None
        pad_token_id = None
        eos_token_id = 151643

    wins = sliding_window_chunks("实验数据记录与分析说明。" * 80, _QwenNoClsTok(), max_length=64, stride=32)
    assert len(wins) >= 5
    assert wins[0]["input_ids"].shape == (1, 64)


def test_parse_vip_html_r729_report(tmp_path: Path) -> None:
    from src.vip_report_parser import parse_vip_html_r729_report

    sample_html = """<!doctype html><html><body>
    <span class="span-text span-ai" data-span-id="aaa111">第一段示例文本，包含机制推导。</span>
    <span class="span-text span-ai" data-span-id="aaa111">第二段示例文本。</span>
    <span class="span-text span-human" data-span-id="bbb222">这是一段自然手写的学术分析。</span>
    <script>
    var R729_SPANS={"aaa111":{"ai_prob":0.9123,"calibrated_ai_prob":0.9123,"final_risk":0.73,"category":"ai","rhetorical_role_label":"方法/程序","ai_intervention_label":"解释性生成","section_title":"3 方法","reason_items":["显著AI特征"]},"bbb222":{"ai_prob":0.1200,"calibrated_ai_prob":0.1200,"final_risk":0.08,"category":"human","rhetorical_role_label":"方法/程序","ai_intervention_label":"无AI参与","section_title":"3 方法","reason_items":[]}};
    </script>
    <script>{"operations":[{"html":"60.84%"}]}</script>
    </body></html>"""
    p = tmp_path / "vip_sample.html"
    p.write_text(sample_html, encoding="utf-8")

    parsed = parse_vip_html_r729_report(p)
    assert parsed["overall_risk_pct"] == 60.84
    assert len(parsed["spans"]) == 2
    assert parsed["spans"][0]["label"] == 1 and len(parsed["spans"][0]["fragments"]) == 2
    assert parsed["spans"][1]["label"] == 0 and parsed["spans"][1]["ai_prob"] == 0.12


def test_normalize_cjk_punctuation_prevents_reward_hack() -> None:
    from src.auto_deaigc_engine import has_cjk_typography_leak, normalize_cjk_punctuation

    dirty = (
        '摘要：<摘要> <一>、产业总产值26.98亿元,定制占比4.82%.冷链补的是时间:不是数量;'
        '把"当季的果"变成"全年可卖的货",结果可信(见<脑电>2025年年,p<0.001,EEGNet-8,2,32个run,持续5s秒)?<br><system>< 测试 >'
    )
    clean = normalize_cjk_punctuation(dirty)
    assert "<摘要>" not in clean and "<br>" not in clean and "<system>" not in clean
    assert "26.98亿元，定制占比4.82%。" in clean
    assert "时间：不是数量；" in clean
    assert "“当季的果”" in clean and "“全年可卖的货”，" in clean
    assert "《脑电》" not in clean and "脑电" in clean
    assert "p<0.001" in clean and "EEGNet-8,2" in clean
    assert "run，持续5s" in clean and "5s秒" not in clean
    assert "2025年年" not in clean
    assert not has_cjk_typography_leak(clean)
    assert has_cjk_typography_leak('测试"引号",漏洞')
    assert has_cjk_typography_leak("<冷链标题> 正文")
    assert has_cjk_typography_leak("< 人类手部 >")
    assert has_cjk_typography_leak("<system>测试<br>文本")
    assert has_cjk_typography_leak("32个run,每个run")


def test_v5_joint_risk_and_html_diff() -> None:
    import importlib.util

    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("rel_v5", root / "scripts" / "release_deaigc.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # Single-sentence paragraph (sent_count=1, cv=0.0) must NOT suffer false burstiness penalty
    r_single = mod.compute_v5_joint_risk(0.10, 0.10, 0.0, 0.0, sent_count=1, ppl=70.0)
    r_multi_flat = mod.compute_v5_joint_risk(0.10, 0.10, 0.0, 0.10, sent_count=4, ppl=70.0)
    assert r_single < r_multi_flat

    diff_html = mod.render_inline_diff_html("原句有套话。", "改写更自然。")
    assert "d-del" in diff_html and "d-ins" in diff_html


def test_v11_non_rebound_fact_and_unit_guards() -> None:
    from src.auto_deaigc_engine import has_cjk_typography_leak, normalize_cjk_punctuation
    from src.fact_guard import (
        check_acronym_integrity,
        check_polarity_preservation,
        compute_colloquial_penalty,
        run_deterministic_fact_guards,
    )

    # 1. Chinese economic magnitude units protected atomically ("80多万元" cannot degrade to "80多元")
    src_eco = "全村荔枝定制增收80多万元，亩均产值达4497元/亩，产业总产值26.98亿元。"
    bad_eco = "全村荔枝定制增收80多元，亩均产值达4497元/亩，产业总产值26.98亿元。"
    good_eco = "该村通过荔枝定制增收80多万元，亩均产值实现4497元/亩，总产值达到26.98亿元。"
    assert not check_rigid_tokens(src_eco, bad_eco).passed
    assert check_rigid_tokens(src_eco, good_eco).passed

    # 2. Partial-negation polarity flip caught (BCI #19), while valid paraphrase passes (BCI #15)
    ok19, r19 = check_polarity_preservation(
        "解码并不完全依赖对侧感觉运动区。部分被试报告会注视目标手指。",
        "解码不依赖于对侧感觉运动区。部分被试报告会注视目标手指。",
    )
    assert not ok19 and "polarity_partial_neg_flip" in r19

    ok19_good, _ = check_polarity_preservation(
        "解码并不完全依赖对侧感觉运动区。部分被试报告会注视目标手指。",
        "解码并非只依靠对侧感觉运动区。部分被试报告会注视目标手指。",
    )
    assert ok19_good

    ok15, _ = check_polarity_preservation(
        "平滑前后的准确率没有显著差异；但输出标签的跳变次数显著减少。",
        "平滑前后准确率没有明显变化，但输出标签的跳变次数减少了。",
    )
    assert ok15

    # 3. Hallucinated 1-edit acronym typo caught (BCI #21: BISI vs BSI), clean glosses & CJK-adjacent ERD pass
    ok21_bad, r21 = check_acronym_integrity(
        "脑电源成像可以估计皮层电流密度，并与fMRI结合。",
        "脑电源成像（Brain source imaging, BSI）估计皮层电流密度，已有研究结合BISI和fMRI。",
    )
    assert not ok21_bad and any("BISI~BSI" in x for x in r21)

    ok21_good, _ = check_acronym_integrity(
        "运动想象期间左侧感觉运动区出现明显的alpha 频段ERD，与FBCSP-LDA一致。",
        "运动想象期间左侧感觉运动区出现明显的 alpha 频段 ERD，与 FBCSP-LDA 一致。",
    )
    assert ok21_good

    # 4. Broken braces, double caret, and English-to-Chinese comma leaks caught (Transformer #3/#9/#13)
    assert has_cjk_typography_leak("硬件平衡点在 156 FLOP/Byte}. 1 FLOP/Byte}", source="硬件平衡点在 156 FLOP/Byte。")
    assert has_cjk_typography_leak("计算复杂度达到 O(N^2d), 如果说序列拉长到 40K, 那么算力受限。")
    assert has_cjk_typography_leak("通过 QK^^T 得到得分矩阵。", source="通过 QK^T 得到得分矩阵。")
    fixed_t = normalize_cjk_punctuation("通过 QK^^T 计算，复杂度为 O(N^2d), 如果序列到 40K, 那么FlashAttention, 分组注意力生效。")
    assert "QK^T" in fixed_t and "O(N^2d)，如果" in fixed_t and "40K，那么" in fixed_t and "FlashAttention，分组" in fixed_t
    assert not has_cjk_typography_leak(fixed_t)

    # 5. Soft colloquial penalty breaks ties without hard-failing factual gate
    pen_bad, hits_bad = compute_colloquial_penalty("本文研究高州荔枝产业。", "重新看了一下高州荔枝产业，为什么呢？")
    pen_clean, _ = compute_colloquial_penalty("本文研究高州荔枝产业。", "本文考察了高州荔枝产业的发展路径。")
    assert pen_bad > 0.08 and "重新看了一下" in hits_bad and pen_clean == 0.0
    det_ok, _, _, _ = run_deterministic_fact_guards("本文研究高州荔枝产业。", "重新看了一下高州荔枝产业。")
    assert det_ok  # Never hard-rejects for colloquialism alone (prevents de-AIGC rebound!)


def test_v12_zero_escape_and_strict_data_guard() -> None:
    import importlib.util

    from src.fact_guard import STRICT_HIGH_RISK_FACT_PROMPT, audit_candidate_fidelity

    # 1. Atomic model/version identifier protection (GPT-3 must NOT split into NUM:-3; o1/R1 must NOT split into NUM:1)
    src_llm = "2020 年的 GPT-3 有 1750 亿参数[1]，2024 年 9 月的 o1 与 DeepSeek-R1 相比 EEGNet-8,2 和 Qwen3-4B 更注重强化学习。"
    toks = extract_rigid_tokens(src_llm)
    norms = [t.norm for t in toks]
    assert "ID:GPT-3" in norms and "NUM:-3" not in norms
    assert "ID:o1" in norms and "ID:DeepSeek-R1" in norms and "NUM:1" not in norms
    assert "ID:EEGNet-8,2" in norms and "ID:Qwen3-4B" in norms
    assert "YEAR:2020年" in norms and "YEAR:2024年9月" in norms and "NUM:1750亿" in norms and "CITE:[1]" in norms

    # Hallucinated leading Chinese section prefix caught when source has none
    from src.auto_deaigc_engine import has_cjk_typography_leak

    assert has_cjk_typography_leak("（四） 模型检验。若满足条件则结论失效。", source="证伪条件写在这里。")
    assert not has_cjk_typography_leak("（四） 模型检验。若满足条件则结论失效。", source="（四）证伪条件写在这里。")

    # Non-digit hyphenated English phrases remain freely paraphrasable (NOT rigid-tokenized)
    non_digit_toks = extract_rigid_tokens("通过 fine-tuning 与 end-to-end 的 FBCSP-LDA 基线对比，学习率 1e-5 且 p < 0.01。")
    nd_norms = [t.norm for t in non_digit_toks]
    assert not any("fine-tuning" in x or "FBCSP-LDA" in x or "end-to-end" in x for x in nd_norms)
    assert "NUM:1e-5" in nd_norms and "STAT:p<0.01" in nd_norms

    # Placeholder round-trip keeps GPT-3 and o1 completely intact
    masked, mp = protect_with_placeholders(src_llm)
    assert "GPT⟦" not in masked and "o⟦" not in masked
    restored, intact = restore_placeholders(masked, mp)
    assert intact and restored == src_llm

    # 2. Pure-formula filter & V5-washed strategy matcher in release_deaigc.py
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("rel_v12", root / "scripts" / "release_deaigc.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    assert mod._is_formula_dominant(r"softmax}≤ft(\frac{(PQ)(PK)^^T}{√d_h})(PV) = P · softmax}≤ft(\fracQK^^T{√d_h})V")
    assert mod._is_formula_dominant(r"\big(R(mθ)q\big)^^T \big(R(nθ)k\big) = q^^T R\big((n-m)θ\big) k")
    assert not mod._is_formula_dominant(src_llm)

    assert mod._is_v5_washed_strategy("rescue_v5_ds_1")
    assert mod._is_v5_washed_strategy("wash_r2_v5_t70_2")
    assert mod._is_v5_washed_strategy("fact_repair_v5_src_1")
    assert not mod._is_v5_washed_strategy("r2_diag_clean")
    assert not mod._is_v5_washed_strategy("ds_block_restructure")

    # 3. Strict High-Risk DeepSeek Data Alignment Critic (fail-closed on distortion_detected=True)
    captured_prompts: list[str] = []

    class _MockStrictClient:
        def __init__(self, payload: str) -> None:
            self.payload = payload

        def chat(self, messages, **_kwargs) -> str:
            captured_prompts.append(messages[0]["content"])
            return self.payload

    bad_client = _MockStrictClient(
        '{"number_binding_ok":false,"polarity_logic_ok":true,"term_accuracy_ok":true,'
        '"severe_colloquial_or_broken":false,"distortion_detected":true,"issue":"59个小站与10169亩对应关系颠倒"}'
    )
    res_bad = audit_candidate_fidelity(
        "全市59个田头智慧小站，站均覆盖10169亩。",
        "全市10169个田头智慧小站，站均覆盖59亩。",
        bad_client,  # type: ignore[arg-type]
        strict_high_risk=True,
    )
    assert captured_prompts[-1] == STRICT_HIGH_RISK_FACT_PROMPT
    assert res_bad.strict_mode and res_bad.distortion_detected and not res_bad.factual_ok

    ok_client = _MockStrictClient(
        '{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,'
        '"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
    )
    res_ok = audit_candidate_fidelity(
        "全市59个田头智慧小站，站均覆盖10169亩。",
        "目前全市布设了59处田头智慧小站，平均每座覆盖10169亩。",
        ok_client,  # type: ignore[arg-type]
        strict_high_risk=True,
    )
    assert res_ok.strict_mode and res_ok.factual_ok and res_ok.fully_clean


def test_v13_p0_p1_hardening_and_pdf_docx_guards(tmp_path: Path) -> None:
    import importlib.util

    import pymupdf
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    from src.fact_guard import audit_candidate_fidelity

    cfg = load_config()
    terms = cfg["protected_terms"]

    # P0-1: protected_terms containing "GPT"/"ResNet"/"Qwen" must NOT slice GPT-3/GPT-4o/ResNet-50/Qwen-7B
    src_models = "2020 年的 GPT-3、GPT-4o、ResNet-50、Qwen-7B 与 CoMo/Al2O3 及独立 GPT 模型对比[1]。"
    toks = extract_rigid_tokens(src_models, terms=terms)
    norms = [t.norm for t in toks]
    assert "ID:GPT-3" in norms and "ID:GPT-4o" in norms and "ID:ResNet-50" in norms and "ID:Qwen-7B" in norms
    assert "TERM:CoMo/Al2O3" in norms and "TERM:GPT" in norms
    masked, mp = protect_with_placeholders(src_models, terms=terms)
    assert "-3" not in masked and "-4o" not in masked and "-50" not in masked and "-7B" not in masked
    restored, intact = restore_placeholders(masked, mp)
    assert intact and restored == src_models

    # Corrupted model version (GPT-3 -> GPT-4 or ResNet-50 -> ResNet-101) MUST FAIL check_rigid_tokens!
    assert not check_rigid_tokens(src_models, src_models.replace("GPT-3", "GPT-4"), terms=terms).passed
    assert not check_rigid_tokens(src_models, src_models.replace("ResNet-50", "ResNet-101"), terms=terms).passed

    # P0-2: strict_high_risk=True fails CLOSED on malformed JSON and transient API errors
    class _BadJsonClient:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages, **_kwargs) -> str:
            self.calls += 1
            return "not valid json output"

    bj = _BadJsonClient()
    r_bad_json = audit_candidate_fidelity("原文59个小站。", "改写59处小站。", bj, strict_high_risk=True)  # type: ignore[arg-type]
    assert bj.calls == 2  # Retried once before failing closed
    assert not r_bad_json.audited and r_bad_json.distortion_detected and not r_bad_json.factual_ok

    class _BoomClient:
        def chat(self, messages, **_kwargs) -> str:
            raise RuntimeError("network timeout")

    r_boom = audit_candidate_fidelity("原文59个小站。", "改写59处小站。", _BoomClient(), strict_high_risk=True)  # type: ignore[arg-type]
    assert not r_boom.audited and r_boom.distortion_detected and not r_boom.factual_ok

    # P0-3: Word references, captions, bold lead-in preservation, and hyperlink cleanup in release_deaigc.py
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("rel_v13", root / "scripts" / "release_deaigc.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    doc = Document()
    p_abs = doc.add_paragraph()
    r_lead = p_abs.add_run("摘要：")
    r_lead.bold = True
    r_body = p_abs.add_run("这是一段足够长的正文内容用于测试段首加粗导语不会污染整段非加粗正文的格式保护逻辑。")
    r_body.bold = False
    mod._replace_para_preserving_style(p_abs, "摘要：这是改写后的正文内容，用以验证段首粗体与后续常规字体保持清晰分离。")
    assert len(p_abs.runs) == 2 and p_abs.runs[0].text == "摘要：" and p_abs.runs[0].bold is True
    assert p_abs.runs[1].bold is False

    p_link = doc.add_paragraph("正文前缀")
    hl = parse_xml(f'<w:hyperlink {nsdecls("w")}><w:r><w:t>STALE_LINK</w:t></w:r></w:hyperlink>')
    p_link._p.append(hl)
    mod._replace_para_preserving_style(p_link, "清理后的全新正文。")
    assert "STALE_LINK" not in "".join(p_link._p.itertext()) and p_link.text == "清理后的全新正文。"

    p_cap = doc.add_paragraph("图 1 不同模型在四个测试集上的准确率、召回率以及置信区间分布对比情况详细说明文字超过五十五个字符")
    assert not mod._is_editable_body(p_cap, in_references=False)
    p_prose_tbl = doc.add_paragraph("表 1 的核对日期均为 2026 年 12 月 13 日；由已知数推算的数值（如 2800 除以 700 等于 4）在表内明确注明推导，不冒充原文结论。")
    assert mod._is_editable_body(p_prose_tbl, in_references=False)
    p_prose_enum = doc.add_paragraph("第二条，不同论文的评测设置并不统一。同样是 MMLU 评测基准，提示方式、样本数与 few-shot 设置都可能不同，因此本文只在同文献内对比差值。")
    assert mod._is_editable_body(p_prose_enum, in_references=False)
    p_apa = doc.add_paragraph("Zhang, Y., & Li, X. (2024). Large language model alignment and empirical evaluation in academic writing.")
    assert not mod._is_editable_body(p_apa, in_references=True)
    assert mod._is_ref_section_header("参考文献") and mod._is_ref_section_header("References")

    # P1-1: PDF converter handles 3.17cm (90pt) margin, merges wrapped lines, exits in_refs on 致谢, and closes handle
    from scripts.pdf_to_clean_docx import convert_pdf_to_docx

    pdf_p = tmp_path / "margin_90pt_test.pdf"
    out_docx = tmp_path / "margin_90pt_out.docx"
    pdf_doc = pymupdf.open()
    pg = pdf_doc.new_page(width=595, height=842)
    pg.insert_text((90, 80), "1 Introduction", fontsize=14)
    pg.insert_text((114, 110), "Indented first line of body paragraph with 3.17cm left margin.", fontsize=11)
    pg.insert_text((90, 128), "Continuation second line wrapped at 90pt left margin must merge cleanly.", fontsize=11)
    pg.insert_text((90, 165), "References", fontsize=14)
    pg.insert_text((90, 190), "[1] Author A. Sample paper reference entry.", fontsize=10.5)
    pg.insert_text((90, 225), "Acknowledgements", fontsize=14)
    pg.insert_text((114, 250), "We thank all reviewers for their constructive comments.", fontsize=11)
    pdf_doc.save(str(pdf_p))
    pdf_doc.close()

    stats = convert_pdf_to_docx(pdf_p, out_docx)
    pdf_p.unlink()  # Must succeed on Windows (proves PyMuPDF handle was properly closed!)
    conv_doc = Document(str(out_docx))
    conv_texts = [p.text.strip() for p in conv_doc.paragraphs if p.text.strip()]
    assert any("Indented first line" in t and "Continuation second line" in t for t in conv_texts)
    assert stats["body_paras"] == 2  # Body para + Acknowledgements body para (exited in_refs cleanly!)

    # P1-4 / v1.6.1 (HOLD_DEFAULT_V5): resolve_best_adapter keeps V5 clean LoRA as default when weights are present
    from scripts.infer_rewrite import resolve_best_adapter

    if (root / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora").exists():
        best_adapter = resolve_best_adapter(cfg, "auto")
        assert best_adapter is not None and "v5_clean" in str(best_adapter)


def test_zhuque_eval_keys_and_before_after(tmp_path: Path, monkeypatch) -> None:
    """Verify `.env` API key masking/persistence and Zhuque merge/full/quota-error handling."""
    import src.zhuque_eval as zq_eval

    env_file = tmp_path / ".env"
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MAKERS_MODELS_KEY", raising=False)

    st0 = zq_eval.get_api_key_status(env_path=env_file)
    assert not st0["deepseek_configured"] and not st0["zhuque_configured"]

    fake_ds = "demo-ds-key-1234567890"
    fake_zq = "demo-zq-key-abcdef9876"
    st1 = zq_eval.save_api_keys_to_env(deepseek_key=fake_ds, zhuque_key=fake_zq, env_path=env_file)
    assert st1["deepseek_configured"] and st1["zhuque_configured"]
    assert fake_ds not in st1["deepseek_masked"] and st1["deepseek_masked"].endswith("7890")
    assert fake_zq not in st1["zhuque_masked"] and st1["zhuque_masked"].endswith("9876")

    # Partial update preserves untouched key; empty string clears key
    st2 = zq_eval.save_api_keys_to_env(deepseek_key=None, zhuque_key="", env_path=env_file)
    assert st2["deepseek_configured"] and not st2["zhuque_configured"]

    # Missing key degrades gracefully without raising
    res_missing = zq_eval.evaluate_paper_with_zhuque(["原稿一段"], ["改写一段"], api_key="", mode="merge")
    assert res_missing["status"] == "missing_key" and not res_missing["enabled"]

    # Mock ZhuqueClient for merge + full evaluation
    class _MockZhuqueClient:
        def __init__(self, api_key: str, max_tokens_budget: int = 60_000, min_interval_sec: float = 0.1) -> None:
            self.calls = 0

        def classify(self, text: str, is_merge: bool = False) -> dict:
            self.calls += 1
            if "原稿" in text:
                return {"softmax_confidence": 0.84, "labels_ratio": {"0": 0.18, "1": 0.62, "2": 0.20}}
            return {"softmax_confidence": 0.06, "labels_ratio": {"0": 1.0, "1": 0.0, "2": 0.0}}

        def usage_summary(self) -> dict:
            return {"used_tokens": 1280, "budget_tokens": 60_000}

    monkeypatch.setattr(zq_eval, "ZhuqueClient", _MockZhuqueClient)
    res_full = zq_eval.evaluate_paper_with_zhuque(
        ["这是原稿第一段学术正文。", "这是原稿第二段学术正文。"],
        ["这是降重第一段自然正文。", "这是降重第二段自然正文。"],
        api_key=fake_zq,
        mode="full",
    )
    assert res_full["status"] == "ok"
    assert res_full["whole_doc"]["orig"]["ai_pct"] == 82.0
    assert res_full["whole_doc"]["final"]["ai_pct"] == 0.0
    assert res_full["whole_doc"]["final"]["human_pct"] == 100.0
    assert res_full["per_paragraph_summary"]["final_pass_rate"] == 1.0

    # HTTP 402 quota exhaustion degrades gracefully
    class _QuotaFailClient:
        def __init__(self, **kwargs) -> None:
            pass

        def classify(self, text: str, is_merge: bool = False) -> dict:
            raise RuntimeError("HTTP 402 insufficient_remaining_quota")

        def usage_summary(self) -> dict:
            return {"used_tokens": 0}

    monkeypatch.setattr(zq_eval, "ZhuqueClient", _QuotaFailClient)
    res_402 = zq_eval.evaluate_paper_with_zhuque(["原稿"], ["改写"], api_key=fake_zq, mode="merge")
    assert res_402["status"] == "quota_exceeded" and "402" in res_402["error"]


def test_sinphony_web_server_api_endpoints(tmp_path: Path, monkeypatch) -> None:
    """End-to-end HTTP API test for Sinphony Paper minimalist pink server in isolated temp dir."""
    import json
    import threading
    import urllib.error
    import urllib.parse
    import urllib.request

    from app.sinphony_server import SinphonyApp, create_server

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MAKERS_MODELS_KEY", raising=False)

    env_file = tmp_path / ".env"
    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "reports"
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Seed isolated dummy cache files to prove /api/cache/clear only cleans tmp_path, NEVER real repo reports/
    (cache_dir / "deepseek_cache.jsonl").write_text('{"k":"v"}\n', encoding="utf-8")
    (cache_dir / "zhuque_cache.jsonl").write_text('{"k":"v"}\n', encoding="utf-8")
    real_static_dir = PROJECT_ROOT / "app" / "static"
    app = SinphonyApp(
        project_root=tmp_path,
        runs_dir=runs_dir,
        env_path=env_file,
        static_dir=real_static_dir,
        cache_dir=cache_dir,
    )
    server = create_server(host="127.0.0.1", port=0, app=app)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET / serves minimalist pink Sinphony Paper SPA
        with urllib.request.urlopen(f"{base}/") as r:
            html = r.read().decode("utf-8")
            assert r.status == 200 and "Sinphony Paper" in html and "#e3658e" in html

        # 2. GET /api/status reports unconfigured keys cleanly
        with urllib.request.urlopen(f"{base}/api/status") as r:
            st = json.loads(r.read().decode("utf-8"))
            assert st["app_name"] == "Sinphony Paper"
            assert not st["keys"]["deepseek_configured"]

        # 3. POST /api/settings saves keys locally and NEVER leaks plaintext secret in response
        secret_ds = "local-secret-ds-99887766"
        req = urllib.request.Request(
            f"{base}/api/settings",
            data=json.dumps({"deepseek_key": secret_ds, "zhuque_key": "local-secret-zq-11223344"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as r:
            raw_resp = r.read().decode("utf-8")
            assert secret_ds not in raw_resp
            saved = json.loads(raw_resp)
            assert saved["ok"] and saved["keys"]["deepseek_configured"] and saved["keys"]["zhuque_configured"]

        # 4. POST /api/upload accepts valid .docx, rejects disallowed extension & spoofed/corrupt .docx (P1-6)
        import io
        from docx import Document

        bad_req = urllib.request.Request(
            f"{base}/api/upload",
            data=b"evil",
            headers={"Content-Type": "application/octet-stream", "X-Filename": "malware.exe"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            assert False, "Expected HTTP 400 for .exe upload"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        fake_docx_req = urllib.request.Request(
            f"{base}/api/upload",
            data=b"PK\x03\x04dummy-corrupt-docx-bytes",
            headers={"Content-Type": "application/octet-stream", "X-Filename": "fake.docx"},
            method="POST",
        )
        try:
            urllib.request.urlopen(fake_docx_req)
            assert False, "Expected HTTP 400 for corrupt fake .docx"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400

        # P1-6: Reject cross-origin and text/plain CSRF writes to /api/settings
        csrf_req = urllib.request.Request(
            f"{base}/api/settings",
            data=b'{"deepseek_key":"hijacked"}',
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        try:
            urllib.request.urlopen(csrf_req)
            assert False, "Expected HTTP 415 for text/plain CSRF write"
        except urllib.error.HTTPError as exc:
            assert exc.code == 415

        bad_origin_req = urllib.request.Request(
            f"{base}/api/settings",
            data=b'{"deepseek_key":"hijacked"}',
            headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            method="POST",
        )
        try:
            urllib.request.urlopen(bad_origin_req)
            assert False, "Expected HTTP 403 for cross-origin POST"
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        # P1-6: Refuse non-loopback binding without explicit --allow-remote + --auth-token
        try:
            create_server(host="0.0.0.0", port=0, app=app)
            assert False, "Expected ValueError on unauthenticated 0.0.0.0 bind"
        except ValueError:
            pass

        buf = io.BytesIO()
        d_tmp = Document()
        d_tmp.add_paragraph("测试学术正文段落内容用于验证上传接口与有效 OOXML 文档结构解析正常。")
        d_tmp.save(buf)

        ok_req = urllib.request.Request(
            f"{base}/api/upload",
            data=buf.getvalue(),
            headers={"Content-Type": "application/octet-stream", "X-Filename": urllib.parse.quote("测试论文.docx")},
            method="POST",
        )
        with urllib.request.urlopen(ok_req) as r:
            up = json.loads(r.read().decode("utf-8"))
            assert r.status == 201 and up["filename"] == "测试论文.docx"
            run_id = up["run_id"]

        # P1-10 / R-02: POST /api/cache/clear cleans ONLY isolated cache_dir and returns ok
        clr_req = urllib.request.Request(
            f"{base}/api/cache/clear",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(clr_req) as r:
            clr_res = json.loads(r.read().decode("utf-8"))
            assert clr_res["ok"]
            assert set(clr_res["removed"]) == {"deepseek_cache.jsonl", "zhuque_cache.jsonl"}
        assert not (cache_dir / "deepseek_cache.jsonl").exists()
        assert not (cache_dir / "zhuque_cache.jsonl").exists()

        # 5. GET /api/runs & GET /api/runs/<id> & DELETE /api/runs/<id>
        with urllib.request.urlopen(f"{base}/api/runs") as r:
            runs = json.loads(r.read().decode("utf-8"))["runs"]
            assert any(item["run_id"] == run_id for item in runs)

        del_req = urllib.request.Request(f"{base}/api/runs/{run_id}", method="DELETE")
        with urllib.request.urlopen(del_req) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"]
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_release_packager_privacy_gate_and_model_installer(tmp_path: Path) -> None:
    """Verify privacy audit catches secrets/paths and model installer enforces SHA-256 & Zip Slip safety."""
    import zipfile

    from scripts.install_models import MODEL_ASSETS, compute_sha256, install_from_dir, safe_extract_zip
    from scripts.pack_github_release import audit_source_files

    # 1. Privacy audit gate catches leaked API keys & personal paths
    dirty_proj = tmp_path / "dirty_proj"
    dirty_proj.mkdir()
    bad_f1 = dirty_proj / "leak_key.py"
    bad_f1.write_text('KEY = "' + "sk-" + "AbCdEf1234567890XyZ999" + '"\n', encoding="utf-8")
    bad_f2 = dirty_proj / "leak_path.py"
    bad_f2.write_text('P = r"C:\\Users\\' + '20135\\secret.docx"\n', encoding="utf-8")
    violations = audit_source_files([bad_f1, bad_f2], dirty_proj)
    assert any("live_api_key" in v for v in violations)
    assert any("personal_windows_path" in v for v in violations)

    # 2. Zip Slip path traversal must be blocked
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escape.txt", "boom")
    try:
        safe_extract_zip(evil_zip, tmp_path / "target")
        assert False, "Expected ValueError on Zip Slip archive"
    except ValueError:
        pass

    # 3. Round-trip SHA-256 verified install into isolated repo root
    dl_dir = tmp_path / "downloads"
    dl_dir.mkdir()
    dest_root = tmp_path / "clean_repo"
    dest_root.mkdir()

    lora_zip = dl_dir / MODEL_ASSETS[0]["filename"]
    with zipfile.ZipFile(lora_zip, "w") as zf:
        zf.writestr(MODEL_ASSETS[0]["target_marker"].as_posix(), b"fake-safetensors")
    digest = compute_sha256(lora_zip)
    (dl_dir / "SHA256SUMS.txt").write_text(f"{digest}  {lora_zip.name}\n", encoding="utf-8")

    installed = install_from_dir(dl_dir, dest_root=dest_root, verify_sha256=True)
    assert "lora" in installed and (dest_root / MODEL_ASSETS[0]["target_marker"]).exists()

    # Corrupted SHA-256 must raise ValueError
    (dl_dir / "SHA256SUMS.txt").write_text(f"{'0' * 64}  {lora_zip.name}\n", encoding="utf-8")
    try:
        install_from_dir(dl_dir, dest_root=dest_root, verify_sha256=True)
        assert False, "Expected SHA-256 mismatch ValueError"
    except ValueError as exc:
        assert "SHA-256" in str(exc)


def test_zhuque_segment_mapper_and_closed_loop_monotone() -> None:
    """Verify exact segment_labels->paragraph mapping and Phase 5b monotone acceptance & rollback."""
    import app.sinphony_server as srv
    from scripts.release_deaigc import _group_flagged_blocks, run_zhuque_closed_loop_refinement
    from src.zhuque_client import ZHUQUE_ENDPOINT
    from src.zhuque_eval import extract_flagged_windows_and_paragraphs

    # 0. Verify web server uses the exact official Zhuque endpoint
    assert srv.ZHUQUE_ENDPOINT == ZHUQUE_ENDPOINT and "edgeone.link" in ZHUQUE_ENDPOINT

    # 1. Exact character-span mapping (`position: [start, length]`) must NOT leak across newline boundaries
    paras = [
        "第一段绿色人工段落，内容自然流畅且无模板痕迹，用于验证不会误伤绿灯段。",
        "第二段同样属于人工低风险段落，保持原样不被任何闭环精修触碰。",
        "第三段在整篇检测中被腾讯朱雀判定为疑似生成窗口的首段，存在明显机械并列结构。",
        "第四段与第三段共同落在同一个朱雀标红窗口内，需要打包做跨段节奏错位重构。",
    ]
    joined = "\n".join(paras)
    p2_start = joined.index(paras[2])
    win_green_len = p2_start  # includes trailing "\n" right up to p2_start
    win_red_len = len(joined) - p2_start

    whole_resp = {
        "segment_labels": [
            {"order": 1, "label": 0, "conf": 0.16, "position": [0, win_green_len], "text": joined[:win_green_len]},
            {"order": 2, "label": 2, "conf": 0.82, "position": [p2_start, win_red_len], "text": joined[p2_start:]},
        ]
    }
    mapped = extract_flagged_windows_and_paragraphs(paras, whole_resp)
    assert mapped["flagged_para_indices"] == [2, 3]
    assert len(mapped["flagged_windows"]) == 1 and mapped["flagged_windows"][0]["para_indices"] == [2, 3]

    # Text-overlap fallback when `position` is omitted
    fallback_resp = {"segment_labels": [{"order": 1, "label": 1, "conf": 0.91, "text": paras[2] + "\n" + paras[3]}]}
    mapped_fb = extract_flagged_windows_and_paragraphs(paras, fallback_resp)
    assert mapped_fb["flagged_para_indices"] == [2, 3]

    # Contiguous block grouping
    blocks = _group_flagged_blocks([2, 3, 5], [{"para_indices": [2, 3]}, {"para_indices": [5]}])
    assert blocks == [[2, 3], [5]]

    # 2. Phase 5b Case A: Initial 46% > 30% -> targets ONLY [2, 3] -> drops to 14.5% -> accepted & early-stopped
    def _make_results() -> list[dict]:
        return [
            {"body_idx": i, "source": p, "output": p, "final_v5_prob": 0.15, "fact_audit_status": "pass"}
            for i, p in enumerate(paras)
        ]

    res_a = _make_results()
    init_wd_a = {
        "orig": {"ai_pct": 80.0, "human_pct": 20.0, "confidence": 0.85},
        "final": {"ai_pct": 46.0, "human_pct": 54.0, "confidence": 0.62},
        "flagged_windows": mapped["flagged_windows"],
        "flagged_para_indices": mapped["flagged_para_indices"],
    }
    seen_targets: list[list[int]] = []

    def _gen_a(round_idx: int, target_indices: list[int], flagged_windows: list[dict], cur_res: list[dict]) -> dict:
        seen_targets.append(list(target_indices))
        return {
            idx: {"output": cur_res[idx]["output"] + f"（第{round_idx}轮朱雀精修）", "fact_audit_status": "zhuque_refined_v5"}
            for idx in target_indices
        }

    def _score_a(trial_paras: list[str]) -> dict:
        assert trial_paras[0] == paras[0] and trial_paras[1] == paras[1]  # Green paragraphs untouched!
        return {
            "ok": True,
            "status": "ok",
            "metrics": {"ai_pct": 14.5, "definite_ai_pct": 0.0, "suspected_ai_pct": 14.5, "human_pct": 85.5, "confidence": 0.21},
            "flagged": {"flagged_windows": [], "flagged_para_indices": [], "para_window_conf": {}, "total_windows": 2},
        }

    out_a = run_zhuque_closed_loop_refinement(
        results=res_a,
        initial_whole_doc=init_wd_a,
        target_ai_pct=30.0,
        max_rounds=2,
        generate_updates_fn=_gen_a,
        zhuque_score_fn=_score_a,
    )
    assert out_a["triggered"] and out_a["any_accepted"] and out_a["accepted_rounds"] == 1
    assert out_a["stop_reason"] == "target_reached"
    assert out_a["final_ai_pct"] == 14.5
    assert seen_targets == [[2, 3]]
    assert res_a[0]["output"] == paras[0] and res_a[1]["output"] == paras[1]
    assert res_a[2]["fact_audit_status"] == "zhuque_refined_v5" and res_a[3]["fact_audit_status"] == "zhuque_refined_v5"

    # 3. Phase 5b Case B: Trial worsens (42% -> 48%) -> strict monotonic rollback preserves original outputs!
    res_b = _make_results()
    init_wd_b = {
        "orig": {"ai_pct": 80.0, "human_pct": 20.0, "confidence": 0.85},
        "final": {"ai_pct": 42.0, "human_pct": 58.0, "confidence": 0.58},
        "flagged_windows": mapped["flagged_windows"],
        "flagged_para_indices": mapped["flagged_para_indices"],
    }
    out_b = run_zhuque_closed_loop_refinement(
        results=res_b,
        initial_whole_doc=init_wd_b,
        target_ai_pct=30.0,
        max_rounds=2,
        generate_updates_fn=_gen_a,
        zhuque_score_fn=lambda _: {
            "ok": True,
            "status": "ok",
            "metrics": {"ai_pct": 48.0, "definite_ai_pct": 20.0, "suspected_ai_pct": 28.0, "human_pct": 52.0, "confidence": 0.68},
            "flagged": mapped,
        },
    )
    assert out_b["triggered"] and not out_b["any_accepted"]
    assert out_b["stop_reason"] == "monotonic_rollback"
    assert out_b["final_ai_pct"] == 42.0
    assert all(res_b[i]["output"] == paras[i] for i in range(len(paras)))  # Rolled back completely!

    # 4. Phase 5b Case C: Already <= 30% -> skipped without extra calls
    res_c = _make_results()
    init_wd_c = {
        "orig": {"ai_pct": 80.0, "human_pct": 20.0, "confidence": 0.85},
        "final": {"ai_pct": 18.0, "human_pct": 82.0, "confidence": 0.20},
        "flagged_windows": [],
        "flagged_para_indices": [],
    }
    out_c = run_zhuque_closed_loop_refinement(
        results=res_c,
        initial_whole_doc=init_wd_c,
        target_ai_pct=30.0,
        max_rounds=2,
        generate_updates_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not trigger")),
        zhuque_score_fn=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Should not score")),
    )
    assert not out_c["triggered"] and out_c["stop_reason"] == "already_below_target" and out_c["rounds_executed"] == 0
    assert out_c["last_error"] == ""


def test_v15_p0_1_real_zhuque_closed_loop_helper_chain(monkeypatch, tmp_path: Path) -> None:
    """Exercise REAL Phase 5b helper chain (_generate_zhuque_targeted_ds_seeds -> _select_safe_zhuque_updates -> closed loop)."""
    import scripts.release_deaigc as rel
    from src.auto_deaigc_engine import CandidateEval

    # 1. Verify _parse_block_slots handles both 1-based and 0-based slots & _restore_abstract_prefix is module-level
    parsed1 = rel._parse_block_slots("<<<P1>>>\n第一段改写内容足够长超过二十五个字符。\n\n<<<P2>>>\n第二段改写内容同样足够长超过二十五个字符。", 2)
    assert len(parsed1) == 2 and "第一段" in parsed1[1] and "第二段" in parsed1[2]
    parsed0 = rel._parse_block_slots("<<<P0>>>\n零基首段内容超过二十五个字符。\n\n<<<P1>>>\n零基次段内容超过二十五个字符。", 2)
    assert len(parsed0) == 2 and "零基首段" in parsed0[1]
    assert rel._restore_abstract_prefix("摘要：本文研究模型。", "本文探讨了相关模型。") == "摘要：本文探讨了相关模型。"

    # 2. Fake DeepSeekClient with ONLY .chat() (no rewrite_paragraph!), proving P0-1 is genuinely fixed
    class _FakeDSChatOnly:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages, **_kwargs) -> str:
            self.calls += 1
            sys_p = messages[0]["content"]
            usr_p = messages[1]["content"]
            if "number_binding_ok" in sys_p:
                return (
                    '{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,'
                    '"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
                )
            if "<<<P1>>>" in usr_p and "<<<P2>>>" in usr_p:
                # Preserve scoped placeholders verbatim!
                p1_body = usr_p.split("<<<P1>>>", 1)[1].split("<<<P2>>>", 1)[0].strip()
                p2_body = usr_p.split("<<<P2>>>", 1)[1].strip()
                return f"<<<P1>>>\n从临床实证视角看，{p1_body}\n\n<<<P2>>>\n结合长期随访记录，{p2_body}"
            body = usr_p.split("【待精修段落】", 1)[-1].strip()
            return f"就现有研究证据而言，{body}"

    fake_ds = _FakeDSChatOnly()
    results = [
        {
            "body_idx": 0,
            "source": "摘要：特医食品在临床营养干预中可使营养不良发生率下降 35% [1]，并减少再入院风险[1]。",
            "output": "摘要：特医食品在临床营养干预中可使营养不良发生率下降 35% [1]，并减少再入院风险[1]。",
            "orig_v5_prob": 0.88,
            "final_v5_prob": 0.88,
            "final_win_prob": 0.86,
        },
        {
            "body_idx": 1,
            "source": "多中心队列纳入 240 例患者并采用 AI 模型优化配比，干预 12 周后血清白蛋白显著提升[3]。",
            "output": "多中心队列纳入 240 例患者并采用 AI 模型优化配比，干预 12 周后血清白蛋白显著提升[3]。",
            "orig_v5_prob": 0.85,
            "final_v5_prob": 0.85,
            "final_win_prob": 0.84,
        },
    ]
    flagged_windows = [{"order": 1, "label": 1, "conf": 0.86, "para_indices": [0, 1], "char_len": 120}]

    ds_seeds = rel._generate_zhuque_targeted_ds_seeds(
        flagged_indices=[0, 1],
        flagged_windows=flagged_windows,
        results=results,
        ds_client=fake_ds,  # type: ignore[arg-type]
        terms=["AI"],
        round_idx=1,
        use_fact_critic=True,
    )
    assert len(ds_seeds[0]) >= 1 and len(ds_seeds[1]) >= 1
    assert ds_seeds[0][0][1].startswith("摘要：")

    # 3. Exercise REAL _select_safe_zhuque_updates (with fake LocalAuxiliaryVerifier verifying protected_terms kwarg!)
    init_kwargs: dict = {}

    class _FakeVerifier:
        def __init__(self, proxy_dir, protected_terms=None, bge_min=0.84, **_kw) -> None:
            init_kwargs["proxy_dir"] = proxy_dir
            init_kwargs["protected_terms"] = protected_terms
            init_kwargs["bge_min"] = bge_min

        def evaluate_candidates(self, src, cands):
            out = []
            for st, rnd, txt in cands:
                out.append(
                    CandidateEval(
                        strategy=st,
                        round_idx=rnd,
                        text=txt,
                        v35_prob=0.12,
                        composite_risk=0.14,
                        bge_sim=0.93,
                        nli_entail=0.88,
                        nli_contra=0.02,
                        copy_src=0.20,
                        burstiness_cv=0.52,
                        cliche_hits=0,
                        ppl=62.0,
                        curvature_d=0.1,
                        rigid_ok=check_rigid_tokens(src, txt, terms=["AI"]).passed,
                        gate_passed=True,
                        gate_reasons=[],
                    )
                )
            return out

        def score_proxy(self, texts):
            return [0.11 for _ in texts]

    monkeypatch.setattr(rel, "LocalAuxiliaryVerifier", _FakeVerifier)
    monkeypatch.setattr(rel, "free_gpu_memory", lambda: None)
    cand_map = {
        0: [("zhuque_r1_ds_zq_r1_block_v5_1", ds_seeds[0][0][1])],
        1: [("zhuque_r1_ds_zq_r1_block_v5_1", ds_seeds[1][0][1])],
    }
    updates = rel._select_safe_zhuque_updates(
        flagged_indices=[0, 1],
        results=results,
        cand_map=cand_map,
        proxy_path=tmp_path,
        ds_client=fake_ds,  # type: ignore[arg-type]
        terms=["AI"],
        preset=rel.MODE_PRESETS["deep"],
        use_fact_critic=True,
        engine_mode="cascade",
        round_idx=1,
    )
    assert init_kwargs["protected_terms"] == ["AI"]
    assert set(updates.keys()) == {0, 1}
    assert updates[0]["output"].startswith("摘要：")

    # 4. P2-9: Verify API failure in Phase 5b marks api_failed=True, rolled_back=False, and surfaces last_error
    init_wd = {
        "orig": {"ai_pct": 80.0, "human_pct": 20.0, "confidence": 0.85},
        "final": {"ai_pct": 45.0, "human_pct": 55.0, "confidence": 0.60},
        "flagged_windows": flagged_windows,
        "flagged_para_indices": [0, 1],
    }
    err_out = rel.run_zhuque_closed_loop_refinement(
        results=[dict(r) for r in results],
        initial_whole_doc=init_wd,
        target_ai_pct=30.0,
        max_rounds=2,
        generate_updates_fn=lambda *a, **kw: updates,
        zhuque_score_fn=lambda _t: {"ok": False, "status": "quota_exceeded", "error": "HTTP 402 额度耗尽"},
    )
    assert err_out["stop_reason"] == "quota_exceeded"
    assert "402" in err_out["last_error"]
    assert err_out["history"][-1]["api_failed"] is True
    assert err_out["history"][-1]["rolled_back"] is False


def test_v15_p0_2_p0_3_p1_4_p1_7_p2_5_p2_7_regression(tmp_path: Path) -> None:
    """Comprehensive regression suite covering P0-2, P0-3, P1-4, P1-7, P2-5, P2-6, P2-7, and AST undefined-name scan."""
    import ast
    import zipfile

    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    from scripts.install_models import MODEL_ASSETS, install_from_dir
    from scripts.release_deaigc import _is_editable_body
    from src.auto_deaigc_engine import has_cjk_typography_leak, has_runon_comma_splice
    from src.deepseek_client import DeepSeekBudgetExceededError, DeepSeekClient
    from src.fact_guard import audit_candidate_fidelity, check_acronym_integrity, check_polarity_preservation
    from src.zhuque_client import ZhuqueClient
    from src.zhuque_eval import _extract_whole_metrics, evaluate_paper_with_zhuque, extract_flagged_windows_and_paragraphs

    # --- P0-2: Non-strict & strict fact guard fail CLOSED on bad JSON, string "false", missing keys, exceptions ---
    class _StrBoolClient:
        def chat(self, **_kw) -> str:
            return '{"number_binding_ok":"false","polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"issue":"OK"}'

    class _BadTextClient:
        def chat(self, **_kw) -> str:
            return "not json at all"

    class _ErrClient:
        def chat(self, **_kw) -> str:
            raise RuntimeError("socket timeout")

    for client in (_StrBoolClient(), _BadTextClient(), _ErrClient()):
        a_norm = audit_candidate_fidelity("实验组提升50%。", "实验组提高50%。", ds_client=client, strict_high_risk=False)  # type: ignore[arg-type]
        assert not a_norm.audited and not a_norm.factual_ok and not a_norm.fully_clean

    # P2-6: Partial negation dropped ("并不完全依赖" -> "完全依赖") & clause-level stat neg & self-declared 1-edit acronym
    ok_pn, r_pn = check_polarity_preservation("该方法并不完全依赖人工标注。", "该方法完全依赖人工标注。")
    assert not ok_pn and "polarity_partial_neg_dropped_neg" in r_pn
    ok_sn, _ = check_polarity_preservation("两组均值无显著差异。", "两组均值存在显著差异，尽管样本量不大。")
    assert not ok_sn
    ok_ac, _ = check_acronym_integrity("实验使用 BSI 指标评估。", "实验使用新型指标（Brain Index, BISI）评估。")
    assert not ok_ac

    # --- P0-3 + 特医食品 duplicate citation tolerance + CN quote/bracket + run-on comma-splice ---
    assert not check_rigid_tokens("甲组50%，乙组50%。", "甲组50%，乙组较高。").passed  # Duplicate number drop caught!
    assert check_rigid_tokens(
        "已有研究表明[1]，该配方可改善营养状况[1]，并需结合监测[3]。",
        "既有证据显示该配方能改善营养状况[1]，同时仍需配合监测[3]。",
    ).passed  # Repeated [1] consolidated cleanly while keeping [3]!
    assert not check_rigid_tokens(
        "已有研究表明[1]，该配方可改善营养状况[1]，并需结合监测[3]。",
        "既有证据显示该配方能改善营养状况[1]，同时仍需配合监测。",
    ).passed  # Missing unique [3] rejected!
    assert has_cjk_typography_leak("其中显示“192条记录、核对率67%“且记成了”江西镇江。", source="其中显示“192条记录”，记作“江苏镇江”。")
    assert has_cjk_typography_leak("该方法（如图1所示效果较好。", source="该方法（如图1）效果较好。")
    assert has_cjk_typography_leak("<AI+3D打印结合患者吞咽能力优化配方。", source="AI与3D打印技术结合优化配方。")
    assert has_cjk_typography_leak("人工智能技术在特医食品智能开发中的应用 [2]人工智能技术在特医食品智能开发中的应用。", source="人工智能正融入特医食品开发[2]。")
    runon = "本研究依托多中心样本开展了持续随访，在基线期记录了人口学特征，在干预阶段调整了蛋白配比，在中期完成了血清白蛋白复查，在后期统计了再入院率，在收尾阶段核验了不良反应记录，并进一步结合模型输出完成了全面汇总分析。"
    assert has_runon_comma_splice(runon, source="本研究开展了多中心随访。各阶段指标均完成了系统核验与分析。")

    # --- P1-4: DOCX footnote/comment/field/tracked-change protection + live REF citation preservation ---
    from scripts.release_deaigc import _replace_para_preserving_style

    d = Document()
    p_fn = d.add_paragraph("这是一段包含脚注引用的完整中文学术正文段落，长度超过五十五个字符，绝对不应该被粗暴清空重建。")
    p_fn._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:footnoteReference w:id="1"/></w:r>'))
    assert not _is_editable_body(p_fn)

    p_fld = d.add_paragraph("这是一段包含交叉引用域代码的完整中文学术正文段落，长度超过五十五个字符，必须跳过以保护域代码。")
    p_fld._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin"/></w:r>'))
    assert not _is_editable_body(p_fld)

    # Non-citation figure REF field ("图 1") must STILL be protected & skipped!
    p_fig_ref = d.add_paragraph("这是一段包含图表交叉引用域代码的完整中文学术正文段落，展示结果参见")
    for frag in [
        f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin"/></w:r>',
        f'<w:r {nsdecls("w")}><w:instrText xml:space="preserve"> REF _Ref999 \\h </w:instrText></w:r>',
        f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="separate"/></w:r>',
        f'<w:r {nsdecls("w")}><w:t>图 1</w:t></w:r>',
        f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="end"/></w:r>',
        f'<w:r {nsdecls("w")}><w:t>，此处必须保留原始域代码不被改写覆盖。</w:t></w:r>',
    ]:
        p_fig_ref._p.append(parse_xml(frag))
    assert not _is_editable_body(p_fig_ref)

    # Well-formed Word citation cross-ref (`REF _Ref218986008` -> `[1]`) IS editable AND preserves live XML field!
    p_cite_ref = d.add_paragraph("特殊医学用途配方食品是为满足特定疾病人群营养需求而专门加工配制的配方食品")
    for frag in [
        f'<w:r {nsdecls("w")}><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r>',
        f'<w:r {nsdecls("w")}><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:instrText xml:space="preserve"> REF _Ref218986008 \\r \\h </w:instrText></w:r>',
        f'<w:r {nsdecls("w")}><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r>',
        f'<w:r {nsdecls("w")}><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:t>[1]</w:t></w:r>',
        f'<w:r {nsdecls("w")}><w:rPr><w:vertAlign w:val="superscript"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r>',
        f'<w:r {nsdecls("w")}><w:t>，并在临床营养支持领域得到广泛应用与验证。</w:t></w:r>',
    ]:
        p_cite_ref._p.append(parse_xml(frag))
    assert _is_editable_body(p_cite_ref)
    _replace_para_preserving_style(p_cite_ref, "特医食品面向特定疾病患者专门配制[1]，在临床实践中应用广泛。")
    preserved_instr = "".join(el.text or "" for el in p_cite_ref._p.iter() if el.tag.endswith("}instrText"))
    assert "REF _Ref218986008" in preserved_instr and p_cite_ref.text == "特医食品面向特定疾病患者专门配制[1]，在临床实践中应用广泛。"

    # --- P1-7 & P2-5: Zhuque label=0 never false-flagged, missing labels_ratio honest, local_budget_exceeded ---
    mapped = extract_flagged_windows_and_paragraphs(
        ["第一段人工写作的正常学术段落内容足够长。"],
        {"segment_labels": [{"text": "第一段人工写作的正常学术段落内容足够长。", "label": 0, "conf": 0.99, "position": [0, 20]}]},
    )
    assert mapped["flagged_para_indices"] == []

    m_no_ratio = _extract_whole_metrics({"softmax_confidence": 0.42})
    assert m_no_ratio["definite_ai_pct"] == 0.0 and m_no_ratio.get("labels_ratio_missing") is True

    zq_low = ZhuqueClient(api_key="dummy-key", cache_path=tmp_path / "zq.jsonl", max_tokens_budget=5)
    zq_low.session_billed_tokens = 5
    ev_cap = evaluate_paper_with_zhuque(["原稿一段足够长的正文。"], ["改写一段足够长的正文。"], zq_client=zq_low, mode="merge")
    assert ev_cap["status"] == "local_budget_exceeded"

    ds_low = DeepSeekClient(api_key="dummy-key", cache_path=tmp_path / "ds.jsonl", max_tokens_budget=10)
    ds_low.session_total_tokens = 10
    try:
        ds_low.chat([{"role": "user", "content": "test"}])
        assert False, "Expected DeepSeekBudgetExceededError"
    except DeepSeekBudgetExceededError:
        pass

    # --- P2-7: Model installer fails closed when SHA256SUMS.txt is missing ---
    dl_dir = tmp_path / "dl"
    dl_dir.mkdir()
    with zipfile.ZipFile(dl_dir / MODEL_ASSETS[0]["filename"], "w") as zf:
        zf.writestr(MODEL_ASSETS[0]["target_marker"].as_posix(), b"x" * 2048)
    try:
        install_from_dir(dl_dir, dest_root=tmp_path / "out", verify_sha256=True)
        assert False, "Expected ValueError when SHA256SUMS.txt is missing"
    except ValueError:
        pass

    # --- R-23 / P0-1 prevention: real ruff F821/E9 undefined-name & syntax scan across core production files ---
    import subprocess
    import sys

    root = Path(__file__).resolve().parent.parent
    core_files = [
        "scripts/release_deaigc.py",
        "scripts/export_v5_gguf.py",
        "scripts/install_models.py",
        "scripts/pack_github_release.py",
        "scripts/pdf_to_clean_docx.py",
        "app/sinphony_server.py",
        "src/fact_guard.py",
        "src/placeholder_guard.py",
        "src/zhuque_eval.py",
        "src/zhuque_client.py",
        "src/deepseek_client.py",
        "src/metrics.py",
        "src/auto_deaigc_engine.py",
        "src/local_llm_backend.py",
        "tests/test_pipeline.py",
    ]
    for rel_fp in core_files:
        src_code = (root / rel_fp).read_text(encoding="utf-8")
        ast.parse(src_code, filename=rel_fp)
    ruff_proc = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "--select", "F821,E9", *[str(root / fp) for fp in core_files]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert ruff_proc.returncode == 0, f"ruff F821/E9 failed:\n{ruff_proc.stdout}\n{ruff_proc.stderr}"


def test_local_llm_backend_chatml_and_mock_llama_server(tmp_path: Path) -> None:
    """Verify Qwen3 ChatML exact formatting, backend resolution, overlong skip, and llama.cpp HTTP sampling parity."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import threading

    from src.local_llm_backend import LocalV5Generator, format_qwen3_chatml_prompt, resolve_local_backend

    msgs = [
        {"role": "system", "content": "你是学术润色专家。"},
        {"role": "user", "content": "请改写这段文字。"},
    ]
    rendered = format_qwen3_chatml_prompt(msgs)
    assert rendered == (
        "<|im_start|>system\n你是学术润色专家。<|im_end|>\n"
        "<|im_start|>user\n请改写这段文字。<|im_end|>\n"
        "<|im_start|>assistant\n"
    )
    assert "<think>" not in rendered

    # Exact parity against real Qwen3 tokenizer chat_template when LoRA checkpoint is present locally
    lora_dir = Path(__file__).resolve().parent.parent / "checkpoints" / "dpo_qwen3_4b_v64_ckpt50" / "final_lora"
    if not (lora_dir / "tokenizer_config.json").exists():
        lora_dir = Path(__file__).resolve().parent.parent / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora"
    if (lora_dir / "tokenizer_config.json").exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(lora_dir))
        hf_rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        assert hf_rendered == rendered

    # Explicit transformers resolves cleanly even without GGUF
    bk, g_p, s_b = resolve_local_backend("transformers")
    assert bk == "transformers" and g_p is None and s_b is None

    # Mock llama-server verifying /tokenize overlong rejection & exact sampling parity on /completion
    seen_payloads: list[dict] = []

    class _MockLlamaHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path == "/tokenize":
                # Simulate overlong prompt when marker is present
                toks = [1] * (2000 if "OVERLONG_MARKER" in body.get("content", "") else 80)
                resp = json.dumps({"tokens": toks}).encode("utf-8")
            elif self.path == "/completion":
                seen_payloads.append(body)
                resp = json.dumps(
                    {
                        "content": "结合临床随访证据，该营养方案有助于降低患者营养不良发生风险。",
                        "tokens_predicted": 24,
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _MockLlamaHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        gen = LocalV5Generator(backend="llama_cpp", parallel_slots=2, max_prompt_tokens=1536)
        gen._base_url = f"http://127.0.0.1:{port}"
        outs = gen.generate_raw_batch(
            [
                {"masked_src": "测试正常段落内容。", "n_seq": 2, "temp": 0.78, "top_p": 0.92, "rep_pen": 1.08},
                {"masked_src": "OVERLONG_MARKER " * 5, "n_seq": 2, "temp": 0.80},
            ]
        )
        assert len(outs[0]) == 2
        assert outs[1] == []  # Overlong prompt cleanly skipped!
        assert len(seen_payloads) == 2
        assert seen_payloads[0]["top_k"] == 20
        assert seen_payloads[0]["min_p"] == 0.0
        assert seen_payloads[0]["repeat_last_n"] == 2048
        assert seen_payloads[0]["cache_prompt"] is True
        assert "<|im_end|>" in seen_payloads[0]["stop"]
        assert gen.total_gen_tokens == 48
    finally:
        srv.shutdown()
        srv.server_close()


def test_r01_r02_r04_r05_r06_r19_r22_web_lifecycle_no_deadlock_async_zq_and_purge(
    tmp_path: Path, monkeypatch
) -> None:
    """Real HTTP integration test for R-01/R-02/R-04/R-05/R-06/R-19/R-22:
    - POST /api/runs does NOT deadlock and returns 202 promptly
    - Immediate GET /api/runs/:id stays running (launching guard prevents false failure)
    - Duplicate POST /api/runs is rejected (HTTP 409)
    - Cancel terminates process cleanly; worker checks --resume & cancelled state
    - Async POST /api/runs/:id/zhuque returns 202 without holding global lock (concurrent /api/status succeeds fast)
    - POST /api/cache/clear with purge flags only cleans tmp_path (NEVER touches real repo reports/)
    - Closed-loop Zhuque failure surfaces in HTML top banner & server completion state (R-22)
    """
    import io
    import json
    import threading
    import time
    import urllib.error
    import urllib.request

    from docx import Document

    import app.sinphony_server as srv_mod
    from app.sinphony_server import SinphonyApp, create_server
    from scripts.release_deaigc import write_html_diff_report

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("MAKERS_MODELS_KEY", raising=False)

    env_file = tmp_path / ".env"
    runs_dir = tmp_path / "runs"
    cache_dir = tmp_path / "reports"
    cache_dir.mkdir(parents=True, exist_ok=True)
    (cache_dir / "deepseek_cache.jsonl").write_text('{"k":"ds"}\n', encoding="utf-8")
    (cache_dir / "zhuque_cache.jsonl").write_text('{"k":"zq"}\n', encoding="utf-8")

    # Seed fake ready model markers inside tmp_path so start_run passes model check without touching real repo
    for rel in (
        "checkpoints/vip_proxy_qwen05b_v5_clean/best/model.safetensors",
        "checkpoints/dpo_qwen3_4b_v5_clean/final_lora/adapter_model.safetensors",
    ):
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"0" * 4096)

    spawned_cmds: list[list[str]] = []
    release_popen = threading.Event()
    fake_terminated = threading.Event()

    class _FakeProc:
        def __init__(self, cmd: list[str], **_kwargs) -> None:
            spawned_cmds.append(list(cmd))
            self.pid = 999999
            self._rc: int | None = None
            self.stdout = self._gen_stdout()

        def _gen_stdout(self):
            yield "[Phase 1/4] Scoring paragraphs...\n"
            while not fake_terminated.is_set():
                time.sleep(0.02)
            self._rc = -15
            return

        def poll(self):
            return self._rc

        def terminate(self) -> None:
            fake_terminated.set()
            self._rc = -15

        def kill(self) -> None:
            fake_terminated.set()
            self._rc = -9

        def wait(self, timeout: float | None = None) -> int:
            fake_terminated.wait(timeout=timeout or 2.0)
            return self._rc if self._rc is not None else 0

    def _delayed_popen(cmd, **kwargs):
        # Hold briefly to expose the R-04 launching window before Popen registers!
        release_popen.wait(timeout=2.0)
        return _FakeProc(cmd, **kwargs)

    monkeypatch.setattr(srv_mod.subprocess, "Popen", _delayed_popen)
    monkeypatch.setattr(srv_mod, "_attach_windows_kill_on_close_job", lambda _proc: None)

    app = SinphonyApp(
        project_root=tmp_path,
        runs_dir=runs_dir,
        env_path=env_file,
        static_dir=PROJECT_ROOT / "app" / "static",
        cache_dir=cache_dir,
    )
    server = create_server(host="127.0.0.1", port=0, app=app)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # Upload valid docx
        buf = io.BytesIO()
        d = Document()
        d.add_paragraph("本段用于验证 Web 服务生命周期、并发安全与异步朱雀复检，字数足够满足学术正文抽取要求。")
        d.save(buf)
        up_req = urllib.request.Request(
            f"{base}/api/upload",
            data=buf.getvalue(),
            headers={"Content-Type": "application/octet-stream", "X-Filename": "lifecycle.docx"},
            method="POST",
        )
        with urllib.request.urlopen(up_req, timeout=5) as r:
            up_meta = json.loads(r.read().decode("utf-8"))
        run_id = up_meta["run_id"]

        # R-01: POST /api/runs MUST return HTTP 202 without deadlocking (use local engine so no DS key needed)
        start_req = urllib.request.Request(
            f"{base}/api/runs",
            data=json.dumps({"run_id": run_id, "mode": "balanced", "engine": "local", "zhuque_eval": "off"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(start_req, timeout=5) as r:
            assert r.status == 202
            started = json.loads(r.read().decode("utf-8"))
        assert (time.perf_counter() - t0) < 3.0
        assert started["status"] == "running"

        # R-04: Immediate GET during launching window MUST remain "running" (never flipped to failed!)
        with urllib.request.urlopen(f"{base}/api/runs/{run_id}", timeout=5) as r:
            detail_launching = json.loads(r.read().decode("utf-8"))
        assert detail_launching["status"] == "running"

        # Duplicate POST /api/runs while launching/running MUST be rejected (409)
        dup_req = urllib.request.Request(
            f"{base}/api/runs",
            data=json.dumps({"run_id": run_id, "mode": "balanced", "engine": "local", "zhuque_eval": "off"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(dup_req, timeout=5)
            assert False, "Duplicate POST /api/runs must fail with 409"
        except urllib.error.HTTPError as exc:
            assert exc.code in (400, 409)

        # Let Popen proceed, verify --resume is passed (R-06), then cancel cleanly
        release_popen.set()
        deadline = time.time() + 3.0
        while not spawned_cmds and time.time() < deadline:
            time.sleep(0.02)
        assert spawned_cmds and "--resume" in spawned_cmds[0]

        cancel_req = urllib.request.Request(
            f"{base}/api/runs/{run_id}/cancel",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(cancel_req, timeout=5) as r:
            canceled = json.loads(r.read().decode("utf-8"))
        assert canceled["status"] == "cancelled"
        assert fake_terminated.wait(timeout=3.0)

        # Wait for worker cleanup so _active_run_id clears
        deadline = time.time() + 3.0
        while app._active_run_id is not None and time.time() < deadline:
            time.sleep(0.02)
        assert app._active_run_id is None

        # R-05: Async Zhuque check returns 202 immediately and does NOT block /api/status or list_runs
        zq_started = threading.Event()
        zq_release = threading.Event()

        def _slow_eval(**_kw):
            zq_started.set()
            zq_release.wait(timeout=3.0)
            return {
                "enabled": True,
                "status": "ok",
                "mode": "merge",
                "whole_doc": {
                    "orig": {"ai_pct": 80.0, "human_pct": 20.0, "confidence": 0.8},
                    "final": {"ai_pct": 10.0, "human_pct": 90.0, "confidence": 0.1},
                    "delta_ai_pct": -70.0,
                },
                "per_paragraph": [],
                "error": "",
            }

        monkeypatch.setattr(srv_mod, "evaluate_paper_with_zhuque", _slow_eval)
        zq_req = urllib.request.Request(
            f"{base}/api/runs/{run_id}/zhuque",
            data=json.dumps({"mode": "merge", "async": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(zq_req, timeout=5) as r:
            assert r.status == 202
            job_info = json.loads(r.read().decode("utf-8"))
        task_id = job_info["task_id"]
        assert zq_started.wait(timeout=2.0)

        # Concurrent /api/status and /api/runs MUST respond immediately while Zhuque network call is blocked!
        t_st = time.perf_counter()
        with urllib.request.urlopen(f"{base}/api/status", timeout=5) as r:
            assert r.status == 200
        with urllib.request.urlopen(f"{base}/api/runs?offset=0&limit=10", timeout=5) as r:
            page = json.loads(r.read().decode("utf-8"))
            assert page["total"] >= 1 and len(page["runs"]) >= 1
        assert (time.perf_counter() - t_st) < 1.0

        zq_release.set()
        final_job = None
        deadline = time.time() + 3.0
        while time.time() < deadline:
            with urllib.request.urlopen(f"{base}/api/zhuque-jobs/{task_id}", timeout=5) as r:
                final_job = json.loads(r.read().decode("utf-8"))
            if final_job["status"] in ("completed", "failed"):
                break
            time.sleep(0.03)
        assert final_job is not None and final_job["status"] == "completed"

        # R-19 / R-02: Cache clear with purge_runs removes isolated caches & finished run ONLY inside tmp_path
        stage_file = runs_dir / run_id / "report_stage_cache.json"
        stage_file.write_text("{}", encoding="utf-8")
        clr_req = urllib.request.Request(
            f"{base}/api/cache/clear",
            data=json.dumps({"purge_stage_caches": True, "purge_runs": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(clr_req, timeout=5) as r:
            clr_res = json.loads(r.read().decode("utf-8"))
        assert clr_res["ok"] and clr_res["removed_runs"] == 1
        assert not (cache_dir / "deepseek_cache.jsonl").exists()
        assert not (runs_dir / run_id).exists()

        # R-22: Static HTML top zq_banner MUST display closed-loop failure even when whole_doc is present
        html_out = tmp_path / "r22_report.html"
        r22_summary = {
            "release_version": "v1.5-V5-zhuque-closed-loop",
            "mode": "deep",
            "engine": "cascade",
            "n_paras": 1,
            "rewritten_count": 1,
            "orig_v5_mean": 0.9,
            "final_v5_mean": 0.2,
            "orig_2para_win_mean": 0.9,
            "final_2para_win_mean": 0.2,
            "rigid_ok_rate": 1.0,
            "rewritten_rigid_ok_rate": 1.0,
            "mean_bge_sim": 0.95,
            "rewritten_mean_bge_sim": 0.95,
            "fact_audited_count": 1,
            "fact_verified_clean_rate": 1.0,
            "fact_verified_pass_rate": 1.0,
            "ascii_cjk_punc_leaks": 0,
            "zhuque_eval": {
                "enabled": True,
                "status": "ok",
                "mode": "merge",
                "whole_doc": {
                    "orig": {"ai_pct": 90.0, "human_pct": 10.0, "confidence": 0.95},
                    "final": {"ai_pct": 45.0, "human_pct": 55.0, "confidence": 0.55},
                    "delta_ai_pct": -45.0,
                },
                "refinement": {
                    "enabled": True,
                    "triggered": True,
                    "stop_reason": "quota_exceeded",
                    "last_error": "HTTP 402 闭环复检额度不足",
                    "rounds_executed": 1,
                    "accepted_rounds": 0,
                    "history": [],
                },
                "error": "HTTP 402 闭环复检额度不足",
            },
        }
        write_html_diff_report(
            html_out,
            "r22_test.docx",
            r22_summary,
            [
                {
                    "body_idx": 0,
                    "section": "正文",
                    "source": "原始学术段落文本内容。",
                    "output": "改写后的学术段落内容。",
                    "orig_v5_prob": 0.9,
                    "final_v5_prob": 0.2,
                    "final_win_prob": 0.18,
                    "selected_strategy": "local_v5_direct_1",
                    "bge_sim": 0.95,
                    "nli_contra": 0.01,
                    "rigid_ok": True,
                    "fact_audit_status": "pass",
                    "fact_audit_issue": "OK",
                    "strict_data_verified": True,
                }
            ],
        )
        html_txt = html_out.read_text(encoding="utf-8")
        assert "HTTP 402 闭环复检额度不足" in html_txt and "闭环" in html_txt
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)


def test_r07_r18_remote_auth_0000_host_origin_and_frontend_contract(tmp_path: Path) -> None:
    """Verify R-07 & R-18:
    - Non-loopback without allow_remote/auth_token is rejected
    - Remote mode requires Bearer/X-Sinphony-Token for /api/* while serving / HTML
    - 0.0.0.0 bind MUST NOT bypass Host or Origin validation for attacker hosts
    - Download ticket flow authorizes GET /api/runs/:id/download/docx?ticket=...
    - Frontend HTML contains remote token auth, Blob download, polling guard, and accessibility attributes
    """
    import http.client
    import json
    import threading
    import urllib.error
    import urllib.request

    from app.sinphony_server import SinphonyApp, create_server

    app = SinphonyApp(
        project_root=tmp_path,
        runs_dir=tmp_path / "runs",
        env_path=tmp_path / ".env",
        static_dir=PROJECT_ROOT / "app" / "static",
        cache_dir=tmp_path / "reports",
    )

    # Non-loopback without explicit --allow-remote + --auth-token MUST fail closed
    with pytest.raises(ValueError):
        create_server(host="0.0.0.0", port=0, app=app, allow_remote=False, auth_token=None)
    with pytest.raises(ValueError):
        create_server(host="0.0.0.0", port=0, app=app, allow_remote=True, auth_token=None)

    token = "sinphony-remote-secret-987654"
    # Bind 0.0.0.0 with allow_remote + auth_token to prove 0.0.0.0 does NOT short-circuit Host/Origin checks!
    server = create_server(host="0.0.0.0", port=0, app=app, allow_remote=True, auth_token=token)
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"

    try:
        # 1. GET / serves SPA HTML without token so browser user can enter token
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200

        # 2. GET /api/status without token -> 401
        try:
            urllib.request.urlopen(f"{base}/api/status", timeout=5)
            assert False, "Expected 401 without token"
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # 3. GET /api/status with valid Bearer token -> 200 & auth_enabled=True
        auth_req = urllib.request.Request(
            f"{base}/api/status",
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        )
        with urllib.request.urlopen(auth_req, timeout=5) as r:
            st = json.loads(r.read().decode("utf-8"))
            assert r.status == 200 and st["auth_enabled"] is True

        # 4. R-07: Malicious Host header MUST be blocked (403) even when server binds 0.0.0.0 + valid token!
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request(
            "GET",
            "/api/status",
            headers={
                "Host": f"attacker.example:{port}",
                "Authorization": f"Bearer {token}",
            },
        )
        resp_evil_host = conn.getresponse()
        resp_evil_host.read()
        conn.close()
        assert resp_evil_host.status == 403

        # 5. Cross-origin POST MUST be blocked (403) even with valid token when Origin != Host
        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn2.request(
            "POST",
            "/api/settings",
            body=b"{}",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": "http://attacker.example",
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        resp_evil_origin = conn2.getresponse()
        resp_evil_origin.read()
        conn2.close()
        assert resp_evil_origin.status == 403

        # 6. Download ticket authorizes artifact GET without Bearer header, and is single-use
        run_id = "20261216_010101_abcd12"
        out_dir = tmp_path / "runs" / run_id / "output"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_docx = out_dir / "paper_Sinphony.docx"
        out_docx.write_bytes(b"PK\x03\x04fake-docx-payload")
        (tmp_path / "runs" / run_id / "meta.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "filename": "paper.docx",
                    "output_path": str(out_docx),
                    "output_filename": "paper_Sinphony.docx",
                    "report_prefix": str(tmp_path / "runs" / run_id / "report"),
                    "status": "done",
                }
            ),
            encoding="utf-8",
        )
        tk_req = urllib.request.Request(
            f"{base}/api/runs/{run_id}/download-ticket",
            data=json.dumps({"path": f"/api/runs/{run_id}/download/docx"}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        with urllib.request.urlopen(tk_req, timeout=5) as r:
            ticket = json.loads(r.read().decode("utf-8"))["ticket"]
        with urllib.request.urlopen(f"{base}/api/runs/{run_id}/download/docx?ticket={ticket}", timeout=5) as r:
            assert r.status == 200 and r.read() == b"PK\x03\x04fake-docx-payload"
        # Path-scoped ticket must be rejected for a different artifact path (401)
        try:
            urllib.request.urlopen(f"{base}/api/runs/{run_id}/download/json?ticket={ticket}", timeout=5)
            assert False, "Download ticket scoped to docx must not authorize json"
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
        # Expired ticket must be rejected (401)
        with app._registry_lock:
            app._download_tickets[ticket]["expires_at"] = 0.0
        try:
            urllib.request.urlopen(f"{base}/api/runs/{run_id}/download/docx?ticket={ticket}", timeout=5)
            assert False, "Expired download ticket must be rejected"
        except urllib.error.HTTPError as exc:
            assert exc.code == 401
    finally:
        server.shutdown()
        server.server_close()
        t.join(timeout=3)

    # 7. R-18 Frontend contract checks (remote auth, scoped download ticket, a11y attributes, polling session guard)
    html = (PROJECT_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "Authorization" in html and "download-ticket" in html
    assert 'role="progressbar"' in html and "aria-pressed" in html and "<label for=" in html
    assert "pollSessionId" in html


def test_r08_r20_fake_http_hard_concurrent_budgets_strict_schema_and_precheck(tmp_path: Path) -> None:
    """Real local fake HTTP contract tests for DeepSeekClient, ZhuqueClient, and zhuque_eval (R-08, R-20, R-23)."""
    import concurrent.futures
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import threading
    import time

    from src.deepseek_client import DeepSeekBudgetExceededError, DeepSeekClient
    from src.zhuque_client import ZhuqueBudgetExceededError, ZhuqueClient
    from src.zhuque_eval import evaluate_paper_with_zhuque

    state = {"ds_calls": 0, "zq_calls": 0, "ds_mode": "ok", "zq_mode": "ok"}
    lock = threading.Lock()

    class _FakeAPIHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            if self.path == "/ds":
                with lock:
                    state["ds_calls"] += 1
                    mode = state["ds_mode"]
                time.sleep(0.05)
                if mode == "ok":
                    body = json.dumps(
                        {
                            "choices": [{"message": {"content": "改写完成。"}}],
                            "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    code = 200
                elif mode == "empty_content":
                    body = json.dumps({"choices": [{"message": {"content": ""}}]}).encode("utf-8")
                    code = 200
                elif mode == "bad_json":
                    body = b"<html>bad gateway</html>"
                    code = 200
                else:
                    body = b'{"error":"unauthorized"}'
                    code = 401
            elif self.path == "/zq":
                with lock:
                    state["zq_calls"] += 1
                    mode = state["zq_mode"]
                time.sleep(0.05)
                if mode == "ok":
                    body = json.dumps(
                        {
                            "status": "success",
                            "softmax_confidence": 0.42,
                            "segment_labels": [],
                        }
                    ).encode("utf-8")
                    code = 200
                elif mode == "bad_conf_type":
                    body = json.dumps({"status": "success", "softmax_confidence": "0.9"}).encode("utf-8")
                    code = 200
                elif mode == "bad_conf_range":
                    body = json.dumps({"status": "success", "softmax_confidence": 1.8}).encode("utf-8")
                    code = 200
                elif mode == "bad_seg_label":
                    body = json.dumps(
                        {"status": "success", "softmax_confidence": 0.5, "segment_labels": [{"label": 9}]}
                    ).encode("utf-8")
                    code = 200
                elif mode == "fail_second":
                    if state["zq_calls"] == 1:
                        body = json.dumps(
                            {
                                "status": "success",
                                "softmax_confidence": 0.91,
                                "labels_ratio": {"0": 0.1, "1": 0.3, "2": 0.6},
                            }
                        ).encode("utf-8")
                        code = 200
                    else:
                        body = b'{"error":"server error"}'
                        code = 500
                else:
                    body = json.dumps({"status": "success"}).encode("utf-8")
                    code = 200
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeAPIHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1. DeepSeek hard concurrent budget (R-08): sum of worst-case inflight reservations NEVER exceeds budget!
        ds = DeepSeekClient(
            api_key="dummy-key",
            endpoint=f"http://127.0.0.1:{port}/ds",
            cache_path=tmp_path / "ds_cache.jsonl",
            max_tokens_budget=180,
        )

        def _ds_call(i: int) -> str:
            # Prompt ~90 tokens + max_tokens=150 -> only 1 concurrent caller can reserve within budget=180!
            long_msg = f"请学术化润色段落编号{i}，保持核心实验指标与术语严格准确。" * 4
            return ds.chat([{"role": "user", "content": long_msg}], max_tokens=150, max_retries=1)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_ds_call, i) for i in range(3)]
            ok_cnt, budget_err_cnt = 0, 0
            for f in futs:
                try:
                    if f.result():
                        ok_cnt += 1
                except DeepSeekBudgetExceededError:
                    budget_err_cnt += 1
        assert ok_cnt == 1 and budget_err_cnt == 2 and state["ds_calls"] == 1
        assert ds.session_total_tokens <= 180

        # DeepSeek schema/error handling: HTTP 200 broken payloads MUST still account conservative tokens (no 0-token leak!)
        ds_err = DeepSeekClient(
            api_key="dummy-key",
            endpoint=f"http://127.0.0.1:{port}/ds",
            cache_path=tmp_path / "ds_err.jsonl",
            max_tokens_budget=5000,
        )
        for bad_ds_mode in ("empty_content", "bad_json"):
            state["ds_mode"] = bad_ds_mode
            tok_before = ds_err.session_total_tokens
            calls_before_b = ds_err.session_api_calls
            with pytest.raises(RuntimeError):
                ds_err.chat([{"role": "user", "content": f"err test {bad_ds_mode}"}], max_tokens=64, max_retries=1)
            assert ds_err.session_api_calls == calls_before_b + 1
            assert ds_err.session_total_tokens >= tok_before + 64  # Conservative reserved bound accounted!
        state["ds_mode"] = "http_401"
        calls_before = state["ds_calls"]
        with pytest.raises(RuntimeError):
            ds_err.chat([{"role": "user", "content": "401 test"}], max_tokens=64, max_retries=3)
        assert state["ds_calls"] == calls_before + 1  # Non-retriable 401 must NOT retry!

        # 2. Zhuque hard concurrent budget (R-08)
        zq = ZhuqueClient(
            api_key="dummy-key",
            endpoint=f"http://127.0.0.1:{port}/zq",
            cache_path=tmp_path / "zq_cache.jsonl",
            max_tokens_budget=100,
        )
        state["zq_mode"] = "ok"
        state["zq_calls"] = 0

        def _zq_call(i: int) -> dict:
            return zq.classify(f"第{i}段中文学术测试正文" * 5, is_merge=True, max_retries=1)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futs = [pool.submit(_zq_call, i) for i in range(3)]
            z_ok, z_err = 0, 0
            for f in futs:
                try:
                    f.result()
                    z_ok += 1
                except ZhuqueBudgetExceededError:
                    z_err += 1
        assert z_ok == 1 and z_err == 2 and state["zq_calls"] == 1

        # 3. Zhuque strict schema validation (R-08): bad types, out-of-range, invalid segment label all fail fast
        zq_schema = ZhuqueClient(
            api_key="dummy-key",
            endpoint=f"http://127.0.0.1:{port}/zq",
            cache_path=tmp_path / "zq_schema.jsonl",
            max_tokens_budget=10_000,
        )
        for bad_mode in ("bad_conf_type", "bad_conf_range", "bad_seg_label", "missing_all"):
            state["zq_mode"] = bad_mode
            before = state["zq_calls"]
            billed_before = zq_schema.session_billed_tokens
            with pytest.raises(RuntimeError):
                zq_schema.classify(f"schema test {bad_mode}", is_merge=True, max_retries=3)
            assert state["zq_calls"] == before + 1  # Fail-fast without wasting retries!
            assert zq_schema.session_billed_tokens > billed_before  # HTTP 200 schema errors still billed conservatively!

        # 4. R-20: full mode length mismatch MUST fail BEFORE any paid API call!
        state["zq_mode"] = "ok"
        before_mismatch = state["zq_calls"]
        ev_mis = evaluate_paper_with_zhuque(
            source_paras=["段落一。", "段落二。"],
            rewritten_paras=["仅剩一段。"],
            zq_client=zq_schema,
            mode="full",
        )
        assert ev_mis["status"] == "invalid_input"
        assert state["zq_calls"] == before_mismatch  # Zero paid API calls wasted!

        # 5. R-20: partial_orig_whole preserved when second whole_doc call fails
        state["zq_calls"] = 0
        state["zq_mode"] = "fail_second"
        zq_partial = ZhuqueClient(
            api_key="dummy-key",
            endpoint=f"http://127.0.0.1:{port}/zq",
            cache_path=tmp_path / "zq_partial.jsonl",
            max_tokens_budget=10_000,
        )
        ev_part = evaluate_paper_with_zhuque(
            source_paras=["原稿整篇测试段落内容。"],
            rewritten_paras=["终稿整篇测试段落内容。"],
            zq_client=zq_partial,
            mode="merge",
        )
        assert ev_part["status"] == "api_error"
        assert ev_part.get("partial_orig_whole") is not None
        assert ev_part["partial_orig_whole"]["ai_pct"] == 90.0
    finally:
        srv.shutdown()
        srv.server_close()


def test_r03_r11_r12_r13_r17_r21_r24_guards_docx_metrics_and_packaging(tmp_path: Path) -> None:
    """Verify entity-number binding (R-03), fact_guard strict edges (R-11), DOCX inline/multi-field/cross-para (R-12),
    metrics PPL-min & sentence-aligned BGE/NLI windowing + fail-closed /tokenize (R-13),
    pack_source_zip +x bits (R-17), install_models safetensors check (R-21), and GGUF export fingerprint (R-24)."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import struct
    import threading
    import zipfile

    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls

    from scripts.export_v5_gguf import _compute_export_fingerprint, _manifest_matches
    from scripts.install_models import MODEL_ASSETS, check_models, compute_sha256, validate_safetensors_file
    from scripts.pack_github_release import pack_source_zip
    from scripts.release_deaigc import (
        _count_fldchar_depth_delta,
        _is_editable_body,
        _replace_para_preserving_style,
    )
    from src.fact_guard import audit_candidate_fidelity, check_acronym_integrity, check_polarity_preservation
    from src.local_llm_backend import LocalV5Generator
    from src.metrics import BgeSimilarityScorer, FluencyPerplexityScorer, _align_chunks_by_overlap, _split_sentence_chunks

    # --- R-03: Entity-number binding catches swapped numbers between groups! ---
    swap_chk = check_rigid_tokens("甲组有效率为82.5%，乙组有效率为61.3%。", "甲组有效率为61.3%，乙组有效率为82.5%。")
    assert not swap_chk.passed
    ok_chk = check_rigid_tokens("甲组有效率为82.5%，乙组有效率为61.3%。", "实验测得甲组有效率达82.5%，乙组则为61.3%。")
    assert ok_chk.passed

    # --- R-11: unchanged is NOT audited/factual_ok; missing issue & conflict fail closed; benign "OK。" passes ---
    class _StaticClient:
        def __init__(self, payload: str) -> None:
            self.payload = payload

        def chat(self, **_kw) -> str:
            return self.payload

    unch = audit_candidate_fidelity("原句一致。", "原句一致。", ds_client=_StaticClient("{}"), strict_high_risk=True)  # type: ignore[arg-type]
    assert unch.unchanged and not unch.audited and not unch.factual_ok and not unch.fully_clean

    no_issue = audit_candidate_fidelity(
        "实验组提高15%。",
        "实验组提升了15%。",
        ds_client=_StaticClient(
            '{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":false}'
        ),  # type: ignore[arg-type]
        strict_high_risk=True,
    )
    assert not no_issue.audited and not no_issue.factual_ok and not no_issue.fully_clean

    for conflict_issue in ("数字配对错误", "限定词缺失", "主语更换为对照组"):
        conflict = audit_candidate_fidelity(
            "实验组提高15%。",
            "实验组提升了15%。",
            ds_client=_StaticClient(
                json.dumps(
                    {
                        "number_binding_ok": True,
                        "polarity_logic_ok": True,
                        "term_accuracy_ok": True,
                        "severe_colloquial_or_broken": False,
                        "distortion_detected": False,
                        "issue": conflict_issue,
                    },
                    ensure_ascii=False,
                )
            ),  # type: ignore[arg-type]
            strict_high_risk=True,
        )
        assert not conflict.factual_ok and not conflict.fully_clean, f"Expected fail-closed for {conflict_issue!r}"

    for clean_issue in ("OK。", "术语无误", "术语无误，数据一致。"):
        benign_ok = audit_candidate_fidelity(
            "实验组提高15%。",
            "实验组提升了15%。",
            ds_client=_StaticClient(
                json.dumps(
                    {
                        "number_binding_ok": True,
                        "polarity_logic_ok": True,
                        "term_accuracy_ok": True,
                        "severe_colloquial_or_broken": False,
                        "distortion_detected": False,
                        "issue": clean_issue,
                    },
                    ensure_ascii=False,
                )
            ),  # type: ignore[arg-type]
            strict_high_risk=True,
        )
        assert benign_ok.audited and benign_ok.factual_ok and benign_ok.fully_clean, f"False reject on {clean_issue!r}"

    tone_only = audit_candidate_fidelity(
        "实验组提高15%。",
        "实验组提升了15%。",
        ds_client=_StaticClient(
            '{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":true,"distortion_detected":false,"issue":"表达略显口语化"}'
        ),  # type: ignore[arg-type]
        strict_high_risk=True,
    )
    assert tone_only.audited and tone_only.factual_ok and not tone_only.fully_clean

    assert not check_polarity_preservation("该方法并不完全依赖人工标注。", "该方法依赖人工标注。")[0]
    assert not check_polarity_preservation("两组无显著差异。", "两组存在显著差异，差异幅度有限。")[0]
    assert not check_acronym_integrity("实验采用 BSI 指标评估效果。", "实验采用综合指标评估效果。")[0]

    # --- R-12: DOCX inline formatting (italic/color/highlight/size) skipped; ambiguous same-display multi-field skipped; distinct [1]/[2] swap-safe ---
    doc = Document()
    p_inline = doc.add_paragraph()
    p_inline.add_run("普通正文说明该临床试验纳入了多中心队列样本并记录了基线营养指标与随访结局，其中")
    r_ital = p_inline.add_run("特异性生物标志物")
    r_ital.italic = True
    p_inline.add_run("在干预组呈现持续改善趋势且无不良事件发生。")
    assert not _is_editable_body(p_inline)  # Inline italic run MUST NOT be flattened!

    # Inline color, highlight, shading, and font size MUST also be protected!
    for rpr_xml in (
        '<w:color w:val="FF0000"/>',
        '<w:highlight w:val="yellow"/>',
        '<w:shd w:val="clear" w:fill="FFFF00"/>',
        '<w:sz w:val="28"/>',
    ):
        p_styled = doc.add_paragraph()
        p_styled._p.append(
            parse_xml(f'<w:r {nsdecls("w")}><w:t>普通学术正文说明该多中心临床随访观察了营养干预效果与患者耐受性，其中</w:t></w:r>')
        )
        p_styled._p.append(
            parse_xml(f'<w:r {nsdecls("w")}><w:rPr>{rpr_xml}</w:rPr><w:t>重点标注词项</w:t></w:r>')
        )
        p_styled._p.append(
            parse_xml(f'<w:r {nsdecls("w")}><w:t>需要在回写时保持原始样式绝不可压平。</w:t></w:r>')
        )
        assert not _is_editable_body(p_styled), f"Expected non-editable for inline {rpr_xml}"

    # Two DISTINCT REF fields both displaying "[1]" are ambiguous under clause reordering -> conservatively skipped!
    p_ambig_ref = doc.add_paragraph()
    p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t>前期研究报道该配方可显著改善吸收率</w:t></w:r>'))
    for ref_id in ("_RefAAA111", "_RefBBB222"):
        p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin"/></w:r>'))
        p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:instrText xml:space="preserve"> REF {ref_id} \\h </w:instrText></w:r>'))
        p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="separate"/></w:r>'))
        p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t>[1]</w:t></w:r>'))
        p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="end"/></w:r>'))
        p_ambig_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t>且后续随访数据同样验证了这一趋势和临床可行性说明。</w:t></w:r>'))
    assert not _is_editable_body(p_ambig_ref)

    # Non-ambiguous distinct REF fields ([1] -> _RefAAA111, [2] -> _RefBBB222) survive clause reordering cleanly!
    p_distinct_ref = doc.add_paragraph()
    p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t>前期研究报道该配方可显著改善吸收率</w:t></w:r>'))
    for ref_id, disp in (("_RefAAA111", "[1]"), ("_RefBBB222", "[2]")):
        p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin"/></w:r>'))
        p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:instrText xml:space="preserve"> REF {ref_id} \\h </w:instrText></w:r>'))
        p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="separate"/></w:r>'))
        p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t>{disp}</w:t></w:r>'))
        p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="end"/></w:r>'))
        p_distinct_ref._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:t>且后续随访数据同样验证了这一趋势和临床可行性说明。</w:t></w:r>'))
    assert _is_editable_body(p_distinct_ref)
    swapped_txt = "后续随访数据印证了该临床趋势[2]，同时既有研究证实该营养配方有助于提升吸收率[1]。"
    assert _replace_para_preserving_style(p_distinct_ref, swapped_txt) is True
    xml_after = p_distinct_ref._p.xml
    assert "_RefAAA111" in xml_after and "_RefBBB222" in xml_after
    assert xml_after.index("_RefBBB222") < xml_after.index("_RefAAA111")  # Bound to [2] before [1]!

    # Cross-paragraph field tracking
    p_f1 = doc.add_paragraph()
    p_f1._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="begin"/></w:r>'))
    p_f2 = doc.add_paragraph("本段处于跨段域内部，长度足够超过五十五个字符，绝对不能当作普通学术正文改写否则会破坏文档域结构。")
    p_f3 = doc.add_paragraph()
    p_f3._p.append(parse_xml(f'<w:r {nsdecls("w")}><w:fldChar w:fldCharType="end"/></w:r>'))
    d1 = _count_fldchar_depth_delta(p_f1)
    assert d1 == 1
    assert not _is_editable_body(p_f2, in_cross_para_field=(d1 > 0))
    assert d1 + _count_fldchar_depth_delta(p_f3) == 0

    # --- R-13: PPL sliding-window uses min (most AI-like worst window), NOT max! ---
    class _TwoWindowLM:
        def __call__(self, input_ids, attention_mask=None):
            # Window 1 starts with token 10 -> higher loss (higher PPL ~ 54.6); Window 2 starts with token 20 -> low loss (PPL ~ 1.0)
            seq_len = input_ids.shape[1]
            vocab = 32
            logits = torch.full((1, seq_len, vocab), -4.0, dtype=torch.float32)
            first_tok = int(input_ids[0, 0].item())
            if first_tok == 20:
                # Nearly certain next token -> low PPL (~1.01)
                for pos in range(seq_len - 1):
                    logits[0, pos, int(input_ids[0, pos + 1].item())] = 10.0
            else:
                # Uniform logits -> high PPL (~32.0)
                logits.fill_(0.0)
            return SimpleNamespace(logits=logits)

    class _TwoWindowTok:
        def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
            return [10] * 16 + [20] * 16

    scorer = FluencyPerplexityScorer.__new__(FluencyPerplexityScorer)
    scorer.device = "cpu"
    scorer.tokenizer = _TwoWindowTok()
    scorer.model = _TwoWindowLM()
    ppls, _ = scorer.score_ppl_and_curvature(["long text"], max_length=16)
    assert ppls[0] < 3.0, f"Expected min-window PPL (<3.0), got {ppls[0]}"

    # Sentence-aligned BGE/NLI chunking is order-invariant for reordered faithful chunks!
    s1 = "第一句详细描述临床基线人口学特征、入组排除标准、随机分组流程与多中心随访设计方案。" * 4
    s2 = "第二句系统汇报干预十二周后血清白蛋白变化、营养风险评分改善与不良反应监测结果。" * 4
    chunks_src = _split_sentence_chunks(s1 + s2, max_chars=220)
    chunks_reordered = _split_sentence_chunks(s2 + s1, max_chars=220)
    aligned = _align_chunks_by_overlap(chunks_src, chunks_reordered)
    assert len(aligned) >= 2
    assert any("白蛋白" in a and "白蛋白" in b for a, b in aligned)

    # Order-invariant BGE similarity on >440 char reordered paragraph stays 1.0 (not falsely rejected!)
    import numpy as np

    class _FakeBgeModel:
        def encode(self, texts, **_kw):
            vecs = []
            for tx in texts:
                v = np.array([1.0 if "人口学" in tx else 0.0, 1.0 if "白蛋白" in tx else 0.0, 0.1], dtype=np.float32)
                vecs.append(v / np.linalg.norm(v))
            return np.stack(vecs, axis=0)

    bge = BgeSimilarityScorer.__new__(BgeSimilarityScorer)
    bge.model = _FakeBgeModel()
    sim_reordered = bge.similarity_batch([s1 + s2], [s2 + s1])[0]
    assert sim_reordered > 0.99

    # R-13: llama.cpp /tokenize HTTP 500 MUST fail closed (never silently pass to /completion!)
    comp_called = {"n": 0}

    class _FailTokHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            if self.path == "/tokenize":
                self.send_response(500)
                self.end_headers()
                return
            comp_called["n"] += 1
            self.send_response(200)
            self.end_headers()

    tok_srv = ThreadingHTTPServer(("127.0.0.1", 0), _FailTokHandler)
    tok_port = tok_srv.server_address[1]
    tok_t = threading.Thread(target=tok_srv.serve_forever, daemon=True)
    tok_t.start()
    try:
        gen = LocalV5Generator(backend="llama_cpp", parallel_slots=1, max_prompt_tokens=1536)
        gen._base_url = f"http://127.0.0.1:{tok_port}"
        outs = gen.generate_raw_batch([{"masked_src": "测试段落内容。", "n_seq": 1}])
        assert outs == [[]]
        assert gen.tokenize_error_skips == 1
        assert comp_called["n"] == 0
    finally:
        tok_srv.shutdown()
        tok_srv.server_close()

    # --- R-17: pack_source_zip preserves POSIX +x bits on .sh files even on Windows ---
    mini_repo = tmp_path / "mini_repo"
    (mini_repo / "src").mkdir(parents=True)
    sh_file = mini_repo / "launch_sinphony.sh"
    sh_file.write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    py_file = mini_repo / "src" / "hello.py"
    py_file.write_text("print('hi')\n", encoding="utf-8")
    out_zip = tmp_path / "src.zip"
    pack_source_zip(mini_repo, out_zip)
    with zipfile.ZipFile(out_zip, "r") as zf:
        sh_mode = (zf.getinfo("launch_sinphony.sh").external_attr >> 16) & 0o777
        py_mode = (zf.getinfo("src/hello.py").external_attr >> 16) & 0o777
        assert sh_mode == 0o755 and py_mode == 0o644

    # --- R-21: install_models.check_models() catches 2KB junk safetensors & verifies real header + manifest ---
    repo_chk = tmp_path / "repo_chk"
    for asset in MODEL_ASSETS:
        tdir = repo_chk / asset["target_dir"]
        tdir.mkdir(parents=True, exist_ok=True)
        for req in asset["required_files"]:
            if req.endswith(".safetensors"):
                (tdir / req).write_bytes(b"JUNK_NOT_SAFETENSORS" * 120)  # >2KB junk!
            else:
                (tdir / req).write_text('{"ok": true}', encoding="utf-8")
    assert check_models(repo_chk) is False  # 2KB junk MUST be caught as CORRUPT!

    # Write minimal valid safetensors binary header + tensor bytes WITHOUT integrity manifest first
    hdr_bytes = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
    valid_st = struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"\x00\x00\x80\x3f"
    for asset in MODEL_ASSETS:
        tdir = repo_chk / asset["target_dir"]
        for req in asset["required_files"]:
            fp = tdir / req
            if req.endswith(".safetensors"):
                fp.write_bytes(valid_st)
                ok_st, _ = validate_safetensors_file(fp)
                assert ok_st
    # R-21: Missing manifest MUST fail strict default check_models(), pass only with require_manifest=False!
    assert check_models(repo_chk) is False
    assert check_models(repo_chk, require_manifest=False) is True

    # Write matching integrity manifest -> now strict check_models() passes!
    for asset in MODEL_ASSETS:
        tdir = repo_chk / asset["target_dir"]
        hashes = {req: compute_sha256(tdir / req) for req in asset["required_files"]}
        (tdir / ".sinphony_integrity_sha256.json").write_text(
            json.dumps({"asset": asset["filename"], "files": hashes}),
            encoding="utf-8",
        )
    assert check_models(repo_chk) is True

    # Tampering a single byte must immediately fail check_models!
    tamper_fp = repo_chk / MODEL_ASSETS[0]["target_marker"]
    tamper_fp.write_bytes(valid_st[:-1] + b"\x00")
    assert check_models(repo_chk) is False

    # R-21: CLI install_models.py --from-dir MUST exit non-zero if extracted weights fail check_models()!
    import subprocess
    import sys

    bad_dl = tmp_path / "bad_dl"
    bad_dl.mkdir()
    bad_zip = bad_dl / MODEL_ASSETS[0]["filename"]
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr(MODEL_ASSETS[0]["target_marker"].as_posix(), b"JUNK" * 600)
        zf.writestr((MODEL_ASSETS[0]["target_dir"] / "adapter_config.json").as_posix(), '{"r":16}')
    (bad_dl / "SHA256SUMS.txt").write_text(f"{compute_sha256(bad_zip)}  {bad_zip.name}\n", encoding="utf-8")
    inst_code = (
        "import sys; from pathlib import Path; "
        "import scripts.install_models as im; "
        f"im.PROJECT_ROOT = Path({str(tmp_path / 'cli_dest')!r}); "
        f"sys.argv = ['install_models.py', '--from-dir', {str(bad_dl)!r}]; "
        "im.main()"
    )
    inst_proc = subprocess.run(
        [sys.executable, "-c", inst_code],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    assert inst_proc.returncode != 0

    # R-14: Version badges & sanitized benchmark evidence file consistency
    assert "v1.4" not in (PROJECT_ROOT / "README_RELEASE.md").read_text(encoding="utf-8")
    assert ">v1.4<" not in (PROJECT_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    san_bench = PROJECT_ROOT / "docs" / "benchmarks" / "v15_teyi_summary_sanitized.json"
    assert san_bench.is_file()
    san_obj = json.loads(san_bench.read_text(encoding="utf-8"))
    assert san_obj["armB_llama_q8_summary"]["zhuque_eval"]["whole_doc"]["final"]["ai_pct"] == 0.0
    assert san_obj["armA_transformers_summary"]["zhuque_eval"]["status"] == "api_error"

    # --- R-24: GGUF export fingerprint detects LoRA or base-model drift ---
    lora_d = tmp_path / "lora_d"
    lora_d.mkdir()
    (lora_d / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
    (lora_d / "adapter_model.safetensors").write_bytes(valid_st)
    fp1 = _compute_export_fingerprint("Qwen/Qwen3-4B-Instruct-2507", lora_d)
    man = tmp_path / ".sinphony_manifest.json"
    man.write_text(json.dumps({"fingerprint": fp1, "complete": True}), encoding="utf-8")
    assert _manifest_matches(man, fp1) is True
    (lora_d / "adapter_config.json").write_text('{"r": 32}', encoding="utf-8")
    fp2 = _compute_export_fingerprint("Qwen/Qwen3-4B-Instruct-2507", lora_d)
    assert fp2 != fp1 and _manifest_matches(man, fp2) is False


def test_r23_real_wash_flagged_with_local_v5_and_phase5b_strict_gate(tmp_path: Path, monkeypatch) -> None:
    """R-23 & R-09 & R-16: Exercise the REAL `_wash_flagged_with_local_v5` + `_select_safe_zhuque_updates`
    chain with a fake `LocalV5Generator` (no hand-crafted cand_map bypass!) and verify strict gate enforcement."""
    import scripts.release_deaigc as rel

    class _FakeLocalV5Gen:
        def __init__(self, backend: str, **_kw) -> None:
            self.backend = backend
            self.label = f"fake-{backend}"
            self.total_gen_tokens = 0
            self.total_gen_sec = 0.25
            self.skipped_overlong_count = 0
            self.tokenize_error_skips = 0

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return None

        def generate_raw_batch(self, tasks: list[dict], **_kw) -> list[list[str]]:
            outs: list[list[str]] = []
            for t in tasks:
                n_seq = int(t.get("n_seq", 1))
                self.total_gen_tokens += 20 * n_seq
                # Preserve exact placeholders from masked_src so restore_placeholders succeeds!
                ms = t["masked_src"]
                outs.append([f"结合临床对照证据，{ms}" for _ in range(n_seq)])
            return outs

    monkeypatch.setattr(rel, "LocalV5Generator", _FakeLocalV5Gen)
    monkeypatch.setattr(rel, "resolve_local_backend", lambda **_kw: ("llama_cpp", None, None))

    src = "临床随访观察显示该特医配方将营养改善率提高至85.4%，并在多中心队列中保持良好耐受性。"
    results = [
        {
            "body_idx": 0,
            "doc_para_idx": 0,
            "section": "正文",
            "source": src,
            "output": "原初改写版本同样提到营养改善率达到85.4%，但在多中心队列中保持良好耐受性。",
            "orig_v5_prob": 0.88,
            "final_v5_prob": 0.48,
            "final_win_prob": 0.45,
            "orig_joint_risk": 0.85,
            "final_joint_risk": 0.47,
            "bge_sim": 0.92,
            "nli_contra": 0.02,
            "rigid_ok": True,
            "gate_passed": True,
        }
    ]
    ds_seeds = {0: [("ds_zq_r1_single", "多中心队列临床随访证实该配方将营养改善率提升到85.4%，且整体耐受性稳定。")]}
    gen_stats: dict = {"phases": {}}

    cand_map = rel._wash_flagged_with_local_v5(
        flagged_indices=[0],
        results=results,
        ds_seeds=ds_seeds,
        lora_dir=tmp_path,
        cfg={},
        terms=[],
        round_idx=1,
        engine_mode="cascade",
        local_backend="llama_cpp",
        gen_stats=gen_stats,
    )
    assert 0 in cand_map and len(cand_map[0]) >= 2
    assert gen_stats["total_gen_tokens"] > 0 and "phase5b_r1" in gen_stats["phases"]

    # Verify `_select_safe_zhuque_updates` propagates custom cfg_thresholds AND enforces strict gate_passed (R-09 & R-16)
    seen_verifier_kwargs: dict = {}

    class _StrictGateVerifier:
        def __init__(self, **kw) -> None:
            seen_verifier_kwargs.update(kw)

        def score_proxy(self, texts: list[str]) -> list[float]:
            return [0.10 for _ in texts]

        def evaluate_candidates(self, source, cands, **_kw):
            from src.auto_deaigc_engine import CandidateEval

            return [
                CandidateEval(
                    text=txt,
                    strategy=st,
                    round_idx=rd,
                    v35_prob=0.12,
                    composite_risk=0.15,
                    bge_sim=0.95,
                    nli_entail=0.88,
                    nli_contra=0.01,
                    copy_src=0.10,
                    burstiness_cv=0.35,
                    cliche_hits=0,
                    ppl=28.0,
                    curvature_d=0.1,
                    rigid_ok=True,
                    gate_passed=False,  # Fails gate -> MUST be rejected under R-09!
                    gate_reasons=["bge_low"],
                )
                for st, rd, txt in cands
            ]

        def close(self):
            return None

    monkeypatch.setattr(rel, "LocalAuxiliaryVerifier", _StrictGateVerifier)
    updates_rejected = rel._select_safe_zhuque_updates(
        flagged_indices=[0],
        results=results,
        cand_map=cand_map,
        proxy_path=tmp_path,
        ds_client=None,
        terms=[],
        preset={"bge_min": 0.85},
        use_fact_critic=False,
        engine_mode="cascade",
        round_idx=1,
        cfg_thresholds={"nli_entailment_min": 0.52, "copy_13gram_ext_max": 0.14, "ppl_max": 155.0},
    )
    assert updates_rejected == {}  # R-09: gate_passed=False MUST NOT be accepted in Phase 5b!
    assert seen_verifier_kwargs["nli_entail_min"] == 0.52
    assert seen_verifier_kwargs["copy_ext_max"] == 0.14
    assert seen_verifier_kwargs["ppl_max"] == 155.0


def test_cancel_immediate_restart_generation_isolation(tmp_path: Path, monkeypatch) -> None:
    """Deterministically reproduce cancel -> immediate restart while Worker #1 is still winding down.

    Verifies that old Worker #1 (gen 1) NEVER:
    - overwrites gen 2's meta.json status to 'failed' in _finalize;
    - pops gen 2's _processes / _job_handles / _active_run_id in finally;
    - kills or closes gen 2's process / Windows Job Handle.
    """
    import io
    import threading
    import time

    from docx import Document

    import app.sinphony_server as srv_mod
    from app.sinphony_server import SinphonyApp

    for rel in (
        "checkpoints/vip_proxy_qwen05b_v5_clean/best/model.safetensors",
        "checkpoints/dpo_qwen3_4b_v5_clean/final_lora/adapter_model.safetensors",
    ):
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"0" * 4096)

    p1_started = threading.Event()
    p1_killed = threading.Event()
    release_p1_wait = threading.Event()
    p2_started = threading.Event()
    release_p2_finish = threading.Event()
    p1_worker_done = threading.Event()

    spawned: list = []

    class _StagedProc:
        def __init__(self, idx: int, out_path: str) -> None:
            self.idx = idx
            self.pid = 880000 + idx
            self.out_path = out_path
            self._rc: int | None = None
            self.terminated = False
            self.stdout = self._gen()

        def _gen(self):
            if self.idx == 1:
                p1_started.set()
                p1_killed.wait(timeout=3.0)
                return
            p2_started.set()
            yield "[Phase 1/4] Gen-2 running...\n"
            release_p2_finish.wait(timeout=3.0)
            Path(self.out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(self.out_path).write_bytes(b"PK\x03\x04gen2-docx")
            self._rc = 0

        def poll(self):
            return self._rc

        def terminate(self) -> None:
            self.terminated = True
            self._rc = -15
            if self.idx == 1:
                p1_killed.set()

        def kill(self) -> None:
            self.terminate()

        def wait(self, timeout: float | None = None) -> int:
            if self.idx == 1:
                if timeout is not None:
                    # _terminate_process_tree() inside cancel_run calls wait(timeout=...) -> returns immediately once killed
                    return -15
                # Worker #1 calls proc.wait() with timeout=None -> hold until AFTER gen 2 has started & registered!
                release_p1_wait.wait(timeout=3.0)
                return -15
            return self._rc if self._rc is not None else 0

    def _fake_popen(cmd, **_kw):
        out_path = cmd[cmd.index("--output") + 1]
        p = _StagedProc(len(spawned) + 1, out_path)
        spawned.append(p)
        return p

    monkeypatch.setattr(srv_mod.subprocess, "Popen", _fake_popen)
    monkeypatch.setattr(srv_mod, "_attach_windows_kill_on_close_job", lambda _proc: None)

    app = SinphonyApp(
        project_root=tmp_path,
        runs_dir=tmp_path / "runs",
        env_path=tmp_path / ".env",
        static_dir=PROJECT_ROOT / "app" / "static",
        cache_dir=tmp_path / "reports",
    )

    orig_worker = app._run_subprocess_worker

    def _tracked_worker(run_id: str, exec_gen: int) -> None:
        try:
            orig_worker(run_id, exec_gen)
        finally:
            if exec_gen == 1:
                p1_worker_done.set()

    monkeypatch.setattr(app, "_run_subprocess_worker", _tracked_worker)

    buf = io.BytesIO()
    d = Document()
    d.add_paragraph("本段用于复现取消后立即重启的代次竞态场景，验证旧工作线程收尾不会破坏新代次任务状态。")
    d.save(buf)
    meta = app.create_upload("gen_race.docx", buf.getvalue())
    run_id = meta["run_id"]

    # 1. Start gen 1 and wait until proc1 is live
    m1 = app.start_run(run_id, mode="balanced", engine="local", zhuque_eval="off")
    assert m1["exec_gen"] == 1
    assert p1_started.wait(timeout=3.0)

    # 2. Cancel gen 1: proc1 exits immediately (poll() == -15), freeing slot, while Worker #1 is STILL blocked in wait()!
    app.cancel_run(run_id)
    assert p1_killed.is_set()
    assert not p1_worker_done.is_set()

    # 3. IMMEDIATELY restart the exact same run_id -> gen 2 starts and registers proc2!
    m2 = app.start_run(run_id, mode="balanced", engine="local", zhuque_eval="off")
    assert m2["exec_gen"] == 2
    assert p2_started.wait(timeout=3.0)

    # 4. Now let stale Worker #1 finish wait(), _finalize, and finally:!
    release_p1_wait.set()
    assert p1_worker_done.wait(timeout=3.0)

    # 5. Gen 2 MUST remain completely intact: running, exec_gen=2, active slot owned by gen 2, proc2 untouched!
    cur = app._read_meta(run_id)
    assert cur is not None and cur["status"] == "running" and cur["exec_gen"] == 2
    assert app._active_run_id == run_id and app._active_run_gen == 2
    assert run_id in app._processes and app._processes[run_id][0] == 2
    assert not spawned[1].terminated

    # 6. Let gen 2 finish normally -> status becomes completed and active slot clears cleanly
    release_p2_finish.set()
    deadline = time.time() + 3.0
    while app._active_run_id is not None and time.time() < deadline:
        time.sleep(0.02)
    final_meta = app._read_meta(run_id)
    assert final_meta is not None and final_meta["status"] == "completed" and final_meta["exec_gen"] == 2
    assert app._active_run_id is None


def test_v6_plan_c_zero_leakage_manifest_and_gguf_prefix(tmp_path: Path) -> None:
    """Verify V6 Plan C R-15 zero-leakage split manifest invariants & --name-prefix GGUF export CLI."""
    import importlib.util
    import json
    import subprocess
    import sys

    # 1. Verify export_v5_gguf.py accepts --name-prefix cleanly
    help_out = subprocess.check_output(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "export_v5_gguf.py"), "--help"],
        text=True,
    )
    assert "--name-prefix" in help_out

    # 2. Verify verify_zero_blind_leakage catches injected leakage and passes on clean disjoint splits
    spec30 = importlib.util.spec_from_file_location("eval30", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"))
    assert spec30 is not None and spec30.loader is not None
    eval30 = importlib.util.module_from_spec(spec30)
    spec30.loader.exec_module(eval30)

    fake_v6 = tmp_path / "v6"
    fake_v6.mkdir()
    blind_docs = [{"doc_id": "blind_1", "full_body_paras": ["这是封印盲测集中的独立学术研究段落，用于防泄漏校验。"], "train_chunks": []}]
    (fake_v6 / "v6_sft_train.jsonl").write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "这是训练集中完全不重合的另一段学术正文内容。"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res_clean = eval30.verify_zero_blind_leakage(fake_v6, blind_docs)
    assert res_clean["overlaps"] == 0

    # Inject a leaked paragraph -> MUST raise AssertionError!
    (fake_v6 / "v6_proxy_stage_b.jsonl").write_text(
        json.dumps({"text": "这是封印盲测集中的独立学术研究段落，用于防泄漏校验。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        eval30.verify_zero_blind_leakage(fake_v6, blind_docs)

    # 3. If real local V6 manifest & training sets exist, verify 0 document & paragraph overlap end-to-end
    real_v6 = PROJECT_ROOT / "data" / "v6"
    manifest_p = real_v6 / "split_manifest.json"
    blind_p = real_v6 / "v6_blind_test_docs.jsonl"
    if manifest_p.exists() and blind_p.exists():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        by_split: dict[str, set[str]] = {"train": set(), "val": set(), "blind_test": set()}
        for d in manifest["documents"]:
            by_split[d["split"]].add(d["doc_sig"])
        assert not (by_split["train"] & by_split["val"])
        assert not (by_split["train"] & by_split["blind_test"])
        assert not (by_split["val"] & by_split["blind_test"])
        real_blind = [json.loads(l) for l in blind_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        audit = eval30.verify_zero_blind_leakage(real_v6, real_blind)
        assert audit["overlaps"] == 0


def test_v62_builder_prompts_chunker_gates_and_dpo_fixes() -> None:
    """Verify all audited V6.1->V6.2 fixes in scripts/31_build_v61_deep_sft_dpo.py."""
    import importlib.util
    import subprocess
    import sys
    from src.metrics import compute_burstiness
    from src.placeholder_guard import align_placeholders_pair

    spec31 = importlib.util.spec_from_file_location(
        "build31", str(PROJECT_ROOT / "scripts" / "31_build_v61_deep_sft_dpo.py")
    )
    assert spec31 is not None and spec31.loader is not None
    b31 = importlib.util.module_from_spec(spec31)
    spec31.loader.exec_module(b31)

    # 1. CLI defaults point to v62 so historical v61 archive is never overwritten
    help_out = subprocess.check_output(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "31_build_v61_deep_sft_dpo.py"), "--help"],
        text=True,
    )
    assert "--data-dir" in help_out and "--from-chunks" in help_out and "--non-cs-styles" in help_out

    # 2. Prompts removed 1.15~1.40x bloat & mandatory summary shortcut; punchy_ai is truly zero-cliche
    for st, prompt in b31.STYLE_PROMPTS.items():
        assert "1.15~1.40" not in prompt, f"{st} still contains length bloat rule"
        assert "0.92~1.12" in prompt, f"{st} missing equal-length rule"
    assert "严禁使用" in b31.STYLE_PROMPTS["deep_punchy_ai"]
    assert "综上所述" in b31.STYLE_PROMPTS["deep_punchy_ai"]  # inside forbidden list

    # 3. Chunker NEVER emits <3-sentence chunks (k=2 removed)
    long_para = (
        "实验数据表明该模型在多源异构图结构特征提取阶段表现出显著的收敛稳定性。"
        "进一步对比消融实验可以发现注意力权重的动态分配机制有效抑制了噪声节点的干扰。"
        "然而在极端稀疏图场景下邻域采样方差仍会放大梯度波动。"
        "为此研究团队引入了基于二阶矩估计的正则化约束项以平滑参数更新轨迹。"
        "在四个公开基准数据集上的验证结果均一致支持这一理论推导。"
        "同时显存占用较传统图卷积架构降低了近三成。"
    )
    chunks = b31._chunk_long_paragraph(long_para)
    assert chunks, "Expected at least one chunk from long paragraph"
    for ck in chunks:
        assert 140 <= len(ck) <= 360
        assert int(compute_burstiness(ck)["sent_count"]) >= 3

    # 4. CJK spacing cleanup strips spurious '。 ' before CJK/ASCII while preserving English citation spaces
    messy = "之前的研究结果存在差异。 前人已探讨过该问题（Green & Bavelier, 2003）。 LDA模型显示效率提升 。 "
    cleaned = b31._clean_cjk_spacing(messy)
    assert "。 " not in cleaned
    assert " 。" not in cleaned
    assert "(Green & Bavelier, 2003)" in cleaned or "（Green & Bavelier, 2003）" in cleaned
    assert "。前人已探讨过" in cleaned and "。LDA模型显示效率提升。" in cleaned

    # 5. SFT hard gates: fixed p_h_ai<=0.30, equal-length [0.85,1.18], nli_entail>=0.45, det_fact_guard
    hu_ok = "实验表明，采用注意力机制的图神经网络在推荐任务中提升了准确度。在稀疏交互场景下，该方法保持了较低的计算开销。同时，模型在冷启动样本上的泛化表现也更稳定。"
    ai_ok = "在推荐任务场景中，基于注意力机制的图神经网络呈现出更高的预测准确度。面对交互稀疏的数据分布，该架构维持了相对可控的计算代价，并在冷启动样本上展现了稳健的泛化能力。"
    ok, reason, extra = b31.evaluate_sft_pair_gates(
        hu=hu_ok,
        ai=ai_ok,
        bge_sim=0.92,
        nli_entail=0.68,
        nli_contra=0.02,
        p_h_ai=0.12,
        p_a_ai=0.82,
        terms=["AIGC", "LDA"],
        sealed_hashes=set(),
    )
    assert ok and reason is None and 0.85 <= extra["len_ratio_ai_to_human"] <= 1.18

    # Regression guard for V6.1 inverted HUMAN_P_HUMAN_MIN bug: p_h_ai=0.42 MUST be rejected!
    ok_inv, reason_inv, _ = b31.evaluate_sft_pair_gates(
        hu=hu_ok, ai=ai_ok, bge_sim=0.92, nli_entail=0.68, nli_contra=0.02,
        p_h_ai=0.42, p_a_ai=0.88, terms=[], sealed_hashes=set(),
    )
    assert (not ok_inv) and reason_inv == "human_too_ai_like"

    # Regression guard for V6.1 missing nli_entail gate: nli_entail=0.15 MUST be rejected!
    ok_ent, reason_ent, _ = b31.evaluate_sft_pair_gates(
        hu=hu_ok, ai=ai_ok, bge_sim=0.92, nli_entail=0.15, nli_contra=0.01,
        p_h_ai=0.08, p_a_ai=0.82, terms=[], sealed_hashes=set(),
    )
    assert (not ok_ent) and reason_ent == "nli_entail_low"

    # Regression guard for V6.1 1.55x bloat: oversized AI draft MUST be rejected!
    ok_len, reason_len, _ = b31.evaluate_sft_pair_gates(
        hu=hu_ok, ai=ai_ok + "综上所述，该研究为后续探索提供了重要的理论支撑与实践启示，具有深远的学术意义。",
        bge_sim=0.91, nli_entail=0.65, nli_contra=0.01,
        p_h_ai=0.08, p_a_ai=0.85, terms=[], sealed_hashes=set(),
    )
    assert (not ok_len) and reason_len == "len_ratio_out_of_range"

    # Regression guard for sealed leakage on AI side too
    ok_lk, reason_lk, _ = b31.evaluate_sft_pair_gates(
        hu=hu_ok, ai=ai_ok, bge_sim=0.92, nli_entail=0.68, nli_contra=0.02,
        p_h_ai=0.08, p_a_ai=0.82, terms=[], sealed_hashes={b31._sha1_text(ai_ok)},
    )
    assert (not ok_lk) and reason_lk == "leakage_blocked"

    # 6. Regression guard for conservative terms=terms alignment parity
    ai_term = "本研究基于Transformer与LoRA架构对推荐算法进行微调，显著提升了分类精度。"
    cons_term = "本项工作依托Transformer和LoRA框架对推荐模型开展微调，明显提高了分类准确度。"
    m_ai_a, _, _, ok_a = align_placeholders_pair(ai_term, ai_term, terms=["Transformer", "LoRA"])
    m_ai_b, _, _, ok_b = align_placeholders_pair(ai_term, cons_term, terms=["Transformer", "LoRA"])
    assert ok_a and ok_b and m_ai_a == m_ai_b

    # 7. V6 failure classifier: len_ratio vs masked_ai, ZERO low-AI false negatives!
    cls_clean = b31.classify_v6_failure_item(
        cleaned_masked="A" * 240,
        masked_ai="A" * 260,  # len_ratio_to_ai = 0.923 (normal!) even if masked_human were 170!
        restored=ai_ok,
        human_text=hu_ok,
        p_v6_out=0.04,
        p_chosen=0.08,
        nli_contra=0.01,
        nli_entail=0.72,
        placeholder_broken=False,
        runon=False,
        typo_leak=False,
        rigid_bad=False,
        copy_to_ai=0.35,  # high copy but clean low-AI -> MUST NOT be punished as negative!
    )
    assert cls_clean["eligible"] is False and abs(cls_clean["len_ratio_to_ai"] - (240 / 260)) < 1e-3

    # Genuine high-AI residual MUST be admitted as Tier 1 strict failure
    cls_hi = b31.classify_v6_failure_item(
        cleaned_masked="A" * 250,
        masked_ai="A" * 260,
        restored=ai_ok,
        human_text=hu_ok,
        p_v6_out=0.68,
        p_chosen=0.06,
        nli_contra=0.02,
        nli_entail=0.75,
        placeholder_broken=False,
        runon=False,
        typo_leak=False,
        rigid_bad=False,
        copy_to_ai=0.10,
    )
    assert cls_hi["eligible"] is True and cls_hi["strict_fail"] is True and "high_ai_residual" in cls_hi["failure_types"]

    # Genuine acronym drop MUST be caught by det_fact_guard_fail
    cls_acr = b31.classify_v6_failure_item(
        cleaned_masked="主题模型用于识别技术发展的热点问题。",
        masked_ai="主题模型用于识别AIGC技术发展的热点问题。",
        restored="主题模型用于识别技术发展的热点问题。",
        human_text="主题模型用于识别AIGC技术发展的热点问题。",
        p_v6_out=0.05,
        p_chosen=0.05,
        nli_contra=0.01,
        nli_entail=0.80,
        placeholder_broken=False,
        runon=False,
        typo_leak=False,
        rigid_bad=False,
        copy_to_ai=0.10,
    )
    assert cls_acr["eligible"] is True and cls_acr["strict_fail"] is True and "det_fact_guard_fail" in cls_acr["failure_types"]

    # Genuine severe compression vs masked_ai + collapsed nli_entail -> extended failure admitted
    cls_drift = b31.classify_v6_failure_item(
        cleaned_masked="A" * 140,
        masked_ai="A" * 260,  # ratio = 0.538 < 0.72
        restored=ai_ok,
        human_text=hu_ok,
        p_v6_out=0.10,
        p_chosen=0.05,
        nli_contra=0.02,
        nli_entail=0.12,  # entailment collapsed
        placeholder_broken=False,
        runon=False,
        typo_leak=False,
        rigid_bad=False,
        copy_to_ai=0.05,
    )
    assert cls_drift["eligible"] is True and "severe_length_drift" in cls_drift["failure_types"]

    # 8. DPO assembly backfill preserves extra metadata (fixes V6.1 B2 bug)
    fake_pairs = {
        f"t{i}": {
            "task_id": f"t{i}",
            "masked_ai": f"ai_{i}",
            "masked_human": f"hu_{i}",
            "p_ai_ai": 0.85,
            "p_ai_human": 0.05,
        }
        for i in range(6)
    }
    cons_pool = [{"task_id": f"t{i}", "masked_rej": f"cons_{i}", "p_rej": 0.75, "copy_to_ai": 0.65} for i in range(4)]
    v6_pool = [
        {
            "task_id": "t4",
            "masked_rej": "v6_4",
            "p_v6_out": 0.62,
            "placeholder_broken": False,
            "runon": False,
            "strict_fail": True,
            "failure_types": ["high_ai_residual"],
            "len_ratio_to_ai": 0.98,
            "nli_contra": 0.02,
            "nli_entail": 0.75,
        }
    ]
    raw_pool = [fake_pairs[f"t{i}"] for i in range(6)]

    def _fake_row_builder(pair, rej_m, nt, ex):
        row = {"task_id": pair["task_id"], "neg_type": nt, "chosen": pair["masked_human"], "rejected": rej_m}
        if ex:
            row.update(ex)
        return row, "ok"

    rows, counts, _ = b31.assemble_dpo_rows(
        by_task=fake_pairs,
        cons_eligible=cons_pool,
        v6_eligible=v6_pool,
        raw_eligible=raw_pool,
        row_builder=_fake_row_builder,
        target_total=6,
        cons_quota=2,
        v6_quota=2,  # short by 1 -> forces backfill!
        raw_quota=2,
    )
    assert len(rows) == 6
    assert counts["v6_real_failure"] == 1
    for r in rows:
        if r["neg_type"] == "conservative_mild":
            assert "p_rej" in r and "copy_to_ai" in r, "Backfilled conservative row lost metadata!"
        elif r["neg_type"] == "raw_strong_ai":
            assert "p_ai_ai" in r and "p_margin" in r, "Backfilled raw_strong_ai row lost metadata!"
        elif r["neg_type"] == "v6_real_failure":
            assert "p_v6_out" in r and "v6_strict_fail" in r

    # 9. Non-CS schedule coverage: non_cs_styles=3 covers all 3 styles per non-CS chunk
    demo_chunks = [
        {"id": "c_mgmt_1", "doc_id": "d1", "discipline": "mgmt_mkt_ecom", "text": hu_ok},
        {"id": "c_cs_1", "doc_id": "d2", "discipline": "ai_top_journal", "text": hu_ok},
    ]
    sched = b31.build_synthesis_schedule(demo_chunks, seed=42, non_cs_styles=3)
    mgmt_styles = {t["style"] for t in sched if t["discipline"] == "mgmt_mkt_ecom"}
    cs_styles = {t["style"] for t in sched if t["discipline"] == "ai_top_journal"}
    assert mgmt_styles == set(b31.STYLE_ORDER) and len(cs_styles) == 1


def test_v62_dpo_margin_early_stopping_and_cli() -> None:
    """Verify 06_train_dpo.py MarginEarlyStopTracker & reproducibility CLI arguments."""
    import importlib.util
    import subprocess
    import sys

    help_out = subprocess.check_output(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "06_train_dpo.py"), "--help"],
        text=True,
    )
    for flag in ("--beta", "--learning-rate", "--save-steps", "--save-total-limit", "--target-margin-stop", "--margin-patience"):
        assert flag in help_out

    spec06 = importlib.util.spec_from_file_location("dpo06", str(PROJECT_ROOT / "scripts" / "06_train_dpo.py"))
    assert spec06 is not None and spec06.loader is not None
    dpo06 = importlib.util.module_from_spec(spec06)
    spec06.loader.exec_module(dpo06)

    tracker = dpo06.MarginEarlyStopTracker(target_margin=3.0, min_steps=15, patience=2)
    # Before min_steps: even high margin must NOT stop
    assert tracker.update(10, {"rewards/margins": 4.2}) is False
    assert tracker.update(12, {"rewards/margins": 4.5}) is False
    assert tracker.triggered is False
    # After min_steps: single spike then dip resets patience counter
    assert tracker.update(16, {"rewards/margins": 3.1}) is False
    assert tracker.consecutive_hits == 1
    assert tracker.update(18, {"rewards/margins": 2.4}) is False
    assert tracker.consecutive_hits == 0
    # Two consecutive hits >= 3.0 triggers cleanly
    assert tracker.update(20, {"rewards/margins": 3.05}) is False
    assert tracker.update(22, {"rewards/margins": 3.25}) is True
    assert tracker.triggered is True
    assert tracker.stopped_step == 22 and tracker.stopped_margin == 3.25


def test_v62_benchmark_cache_validation_full_leakage_and_cli(tmp_path: Path) -> None:
    """Verify 30_eval_v6_blind_benchmark.py cache param validation, full-dir exact+30char leakage audit & --include-v62."""
    import importlib.util
    import json
    import subprocess
    import sys

    help_out = subprocess.check_output(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"), "--help"],
        text=True,
    )
    for flag in ("--include-v61", "--include-v62", "--phase4-json", "--v62-gguf"):
        assert flag in help_out

    spec30 = importlib.util.spec_from_file_location(
        "eval30_v62", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py")
    )
    assert spec30 is not None and spec30.loader is not None
    eval30 = importlib.util.module_from_spec(spec30)
    spec30.loader.exec_module(eval30)

    # 1. Cache QA parameter compatibility validation
    qa_path = tmp_path / "doc_v5_qa.json"
    qa_path.write_text(
        json.dumps(
            {
                "summary": {
                    "engine": "local",
                    "mode": "deep",
                    "fact_check_enabled": False,
                    "local_gguf": "sinphony_qwen3_4b_v5_clean_Q8_0.gguf",
                    "n_paras": 13,
                }
            }
        ),
        encoding="utf-8",
    )
    ok_m, r_m = eval30._validate_cached_arm_qa(
        qa_path,
        expected_engine="local",
        expected_mode="deep",
        expected_fact_check=False,
        expected_gguf="checkpoints/gguf_v5_clean/sinphony_qwen3_4b_v5_clean_Q8_0.gguf",
        expected_n_paras=13,
    )
    assert ok_m and r_m == "ok"

    # Mismatched fact_check or gguf MUST invalidate cache!
    ok_fc, r_fc = eval30._validate_cached_arm_qa(
        qa_path,
        expected_engine="local",
        expected_mode="deep",
        expected_fact_check=True,
        expected_gguf="checkpoints/gguf_v5_clean/sinphony_qwen3_4b_v5_clean_Q8_0.gguf",
        expected_n_paras=13,
    )
    assert (not ok_fc) and r_fc.startswith("fact_check_mismatch")

    ok_gg, r_gg = eval30._validate_cached_arm_qa(
        qa_path,
        expected_engine="local",
        expected_mode="deep",
        expected_fact_check=False,
        expected_gguf="checkpoints/gguf_v62/sinphony_qwen3_4b_v62_Q8_0.gguf",
        expected_n_paras=13,
    )
    assert (not ok_gg) and r_gg.startswith("gguf_mismatch")

    # 2. Full-directory zero-leakage audit catches BOTH exact & 30-char substring leaks in intermediate files
    blind_para = "这是封印盲测集中的独立跨学科实验段落，记录了不同采样策略下模型收敛速度与方差边界的实证观测结论。"
    blind_docs = [{"doc_id": "b1", "full_body_paras": [blind_para], "train_chunks": []}]
    cand_dir = tmp_path / "v62"
    cand_dir.mkdir()
    (cand_dir / "v62_sft_train.jsonl").write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "完全独立的训练语料段落，用于验证零重合场景下的正常通过。"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (cand_dir / "v62_conservative_raw.jsonl").write_text(
        json.dumps({"conservative_text": "另一段完全独立的保守改写负例，不与任何盲测文本共享子串。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    clean_res = eval30.verify_candidate_zero_blind_leakage(cand_dir, blind_docs)
    assert clean_res["overlaps"] == 0 and set(clean_res["checked_training_files"].keys()) == {
        "v62_sft_train.jsonl",
        "v62_conservative_raw.jsonl",
    }

    # Inject a 35-char substring leak into an intermediate file (previously missed by 3-file checker!)
    (cand_dir / "v62_synth_raw.jsonl").write_text(
        json.dumps({"ai_text": "前缀铺垫：" + blind_para[4:42] + "后缀总结。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        eval30.verify_candidate_zero_blind_leakage(cand_dir, blind_docs)

    # 3. Verify real local data/v61 archive passes full-dir exact + 30-char n-gram audit if present
    real_v61 = PROJECT_ROOT / "data" / "v61"
    real_blind_p = PROJECT_ROOT / "data" / "v6" / "v6_blind_test_docs.jsonl"
    if real_v61.is_dir() and real_blind_p.is_file():
        real_blind = [json.loads(l) for l in real_blind_p.read_text(encoding="utf-8").splitlines() if l.strip()]
        res_v61 = eval30.verify_candidate_zero_blind_leakage(real_v61, real_blind)
        assert res_v61["overlaps"] == 0 and len(res_v61["checked_training_files"]) >= 7


def test_v63_variant_differentiation_dedup_bge_jaccard_and_v6_subbuckets() -> None:
    """Verify V6.3 audit fixes (A1, A2, A4, A5, B3) in scripts/31_build_v61_deep_sft_dpo.py."""
    import importlib.util
    import json

    spec31 = importlib.util.spec_from_file_location(
        "build31_v63", str(PROJECT_ROOT / "scripts" / "31_build_v61_deep_sft_dpo.py")
    )
    assert spec31 is not None and spec31.loader is not None
    b31 = importlib.util.module_from_spec(spec31)
    spec31.loader.exec_module(b31)

    # 1. A1: distinct variant tasks MUST yield distinct messages AND temperatures (zero DeepSeek cache collision)
    seen_msgs: set[str] = set()
    seen_temps: set[float] = set()
    for v in (0, 1, 2, 3):
        msgs, temp, top_p = b31.build_synth_request_params(
            {"style": "deep_classic_ai", "variant": v},
            "这是用于验证不同变体提示词与采样温度差异的测试段落。",
            attempt=0,
        )
        seen_msgs.add(json.dumps(msgs, ensure_ascii=False, sort_keys=True))
        seen_temps.add(temp)
        assert 0.85 <= top_p <= 0.99
    assert len(seen_msgs) == 4 and len(seen_temps) == 4
    # Extended variants v=0..8 MUST all produce distinct messages (zero cache collision)
    seen_all_v = {
        json.dumps(
            b31.build_synth_request_params({"style": "deep_classic_ai", "variant": v}, "测试文本。", attempt=0)[0],
            ensure_ascii=False,
            sort_keys=True,
        )
        for v in range(9)
    }
    assert len(seen_all_v) == 9
    sched_cs = b31.build_synthesis_schedule(
        [
            {"id": "c_cs", "doc_id": "d1", "discipline": "ai_top_journal", "text": "测试一。测试二。测试三。"},
            {"id": "c_ncs", "doc_id": "d2", "discipline": "psychology", "text": "测试一。测试二。测试三。"},
        ],
        seed=42,
        non_cs_styles=3,
        non_cs_extra_variants=2,
        cs_extra_variants=2,
    )
    assert {t["variant"] for t in sched_cs if t["discipline"] == "ai_top_journal"} == {0, 1, 2}
    assert {t["variant"] for t in sched_cs if t["discipline"] == "psychology"} == {0, 1, 2}

    # 2. A1: assemble_dpo_rows MUST deduplicate identical (prompt, chosen, rejected) triples across different task_ids
    shared_pair_a = {
        "task_id": "chunk1__deep_classic_ai",
        "doc_id": "d1",
        "discipline": "mgmt_mkt_ecom",
        "style": "deep_classic_ai",
        "masked_ai": "相同的AI草稿内容用于测试三元组去重。",
        "masked_human": "相同的人类正文内容用于测试三元组去重。",
        "p_ai_ai": 0.85,
        "p_ai_human": 0.05,
    }
    shared_pair_b = dict(shared_pair_a, task_id="chunk1__deep_classic_ai__v1")
    dpo_rows, dpo_counts, fit_drop = b31.assemble_dpo_rows(
        by_task={shared_pair_a["task_id"]: shared_pair_a, shared_pair_b["task_id"]: shared_pair_b},
        cons_eligible=[],
        v6_eligible=[],
        raw_eligible=[shared_pair_a, shared_pair_b],
        row_builder=lambda pair, rej_m, nt, ex: (
            {
                "task_id": pair["task_id"],
                "doc_id": pair["doc_id"],
                "discipline": pair["discipline"],
                "style": pair["style"],
                "neg_type": nt,
                "prompt": pair["masked_ai"],
                "chosen": pair["masked_human"],
                "rejected": rej_m,
                **(ex or {}),
            },
            "ok",
        ),
        target_total=10,
    )
    assert len(dpo_rows) == 1 and dpo_counts["raw_strong_ai"] == 1
    assert fit_drop["raw_strong_ai:duplicate_triple"] == 1

    # 3. A2: BGE_MAX=0.980 + BIGRAM_JACCARD_MAX=0.55 block shallow tweaks while passing faithful rewrites
    assert b31.BGE_MAX == 0.980 and b31.BIGRAM_JACCARD_MAX == 0.55
    hu = "实验表明，采用注意力机制的图神经网络在推荐任务中提升了准确度。在稀疏交互场景下，该方法保持了较低的计算开销。同时，模型在冷启动样本上的泛化表现也更稳定。"
    ai_good = "在推荐任务场景中，基于注意力机制的图神经网络呈现出更高的预测准确度。面对交互稀疏的数据分布，该架构维持了相对可控的计算代价，并在冷启动样本上展现了稳健的泛化能力。"
    ai_shallow = "实验表明，采用注意力框架的图神经网络在推荐任务里提升了准确度。于稀疏交互场景下，该方法维持了较低的计算开销。此外，模型在冷启动样例上的泛化表现也更稳定。"
    ok_g, r_g, ex_g = b31.evaluate_sft_pair_gates(
        hu=hu, ai=ai_good, bge_sim=0.972, nli_entail=0.91, nli_contra=0.01,
        p_h_ai=0.06, p_a_ai=0.80, terms=[], sealed_hashes=set(),
    )
    assert ok_g and r_g is None and ex_g["bigram_jaccard"] <= 0.55

    ok_hi_bge, r_hi_bge, _ = b31.evaluate_sft_pair_gates(
        hu=hu, ai=ai_good, bge_sim=0.986, nli_entail=0.91, nli_contra=0.01,
        p_h_ai=0.06, p_a_ai=0.80, terms=[], sealed_hashes=set(),
    )
    assert (not ok_hi_bge) and r_hi_bge == "bge_too_high"

    ok_sh, r_sh, _ = b31.evaluate_sft_pair_gates(
        hu=hu, ai=ai_shallow, bge_sim=0.970, nli_entail=0.95, nli_contra=0.005,
        p_h_ai=0.06, p_a_ai=0.80, terms=[], sealed_hashes=set(),
    )
    assert (not ok_sh) and r_sh == "bigram_jaccard_high"

    # 4. A4: unseen English acronym/term hallucination blocked in SFT & classified as strict Tier-1 in DPO
    ai_en_halluc = ai_good.replace("图神经网络", "图神经网络(A-GCN)")
    ok_en, r_en, _ = b31.evaluate_sft_pair_gates(
        hu=hu, ai=ai_en_halluc, bge_sim=0.96, nli_entail=0.90, nli_contra=0.01,
        p_h_ai=0.06, p_a_ai=0.80, terms=[], sealed_hashes=set(),
    )
    assert (not ok_en) and r_en == "hallucinated_english_token"

    # 5. A5: dual sub-buckets + zero weak low-AI non-strict leakage
    cls_weak_len = b31.classify_v6_failure_item(
        cleaned_masked="甲" * 160,
        masked_ai="甲" * 240,  # len_ratio=0.667 (<0.72), but p_v6_out <= p_chosen & high entailment!
        restored=ai_good,
        human_text=hu,
        p_v6_out=0.22,
        p_chosen=0.25,
        nli_contra=0.01,
        nli_entail=0.78,
        placeholder_broken=False,
        runon=False,
        typo_leak=False,
        rigid_bad=False,
        copy_to_ai=0.10,
    )
    assert cls_weak_len["eligible"] is False and cls_weak_len["v6_subbucket"] == "clean"

    cls_halluc = b31.classify_v6_failure_item(
        cleaned_masked=ai_en_halluc,
        masked_ai=ai_good,
        restored=ai_en_halluc,
        human_text=hu,
        p_v6_out=0.08,
        p_chosen=0.05,
        nli_contra=0.01,
        nli_entail=0.85,
        placeholder_broken=False,
        runon=False,
        typo_leak=False,
        rigid_bad=False,
        copy_to_ai=0.10,
    )
    assert cls_halluc["eligible"] is True and cls_halluc["strict_fail"] is True
    assert cls_halluc["v6_subbucket"] == "v6_quality_defect"
    assert "hallucinated_english_token" in cls_halluc["failure_types"]

    # 6. B3: broad CJK punctuation space cleanup covers `。 (1)`, `： ①`, `、 ` while keeping English citation spacing
    messy_b3 = "优点如下： ① 下载速度快。 (1) 显著降低了误差、 噪声； 详见（Green & Bavelier, 2003）。"
    cleaned_b3 = b31._clean_cjk_spacing(messy_b3)
    assert "： ①" not in cleaned_b3 and "。 (1)" not in cleaned_b3 and "、 噪声" not in cleaned_b3 and "； 详见" not in cleaned_b3
    assert "Green & Bavelier, 2003" in cleaned_b3


def test_v63_hallucinated_en_gate_zhuque_cache_tokens_and_benchmark_qual_audit(tmp_path: Path) -> None:
    """Verify A4 unseen-EN hard gate, A6 Zhuque cached-token accounting, and B5 built-in benchmark qualitative audit."""
    import importlib.util
    import json
    import subprocess
    import sys
    from src.auto_deaigc_engine import (
        find_hallucinated_english_tokens,
        has_hallucinated_english_tokens,
        has_spurious_cjk_punc_space,
    )
    from src.zhuque_client import ZhuqueClient, _cache_key

    # 1. A4 unseen English token hard gate catches real blind hallucinations with zero false positives
    src_cs = "已有方法分别利用生成式对抗网络和自适应图卷积神经网络提取节点特征。"
    out_cs_bad = "已有方法分别利用生成式对抗网络(GAN)和自适应图卷积神经网络(A-GCN)提取节点特征。"
    assert find_hallucinated_english_tokens(src_cs, out_cs_bad) == ["A-GCN", "GAN"]
    assert has_hallucinated_english_tokens(out_cs_bad, source=src_cs)

    src_psy = "被试在任务切换过程中出现了明显的转换损耗。"
    out_psy_bad = "被试在任务切换过程中出现了明显的转换损耗（conversion loss）。"
    assert find_hallucinated_english_tokens(src_psy, out_psy_bad) == ["conversion", "loss"]

    # Safe positives: tokens already in source (exact, case-variant, subtoken of compound, or placeholder)
    src_safe = "基于Sim-to-Real迁移与ResNets骨架，在EEGNet-8,2数据集上实现了第三阶段(III)收敛。"
    out_safe = "采用Sim-to-Real策略和ResNet主干，在EEGNet-8,2基准上达到阶段III稳定表现，保留⟦TERM_1⟧。"
    assert find_hallucinated_english_tokens(src_safe, out_safe) == []
    assert not has_hallucinated_english_tokens(out_safe, source=src_safe)

    # 2. A6 ZhuqueClient tracks cached original tokens transparently on cache hit
    cache_fp = tmp_path / "zhuque_cache.jsonl"
    sample_text = "这是一段用于测试腾讯朱雀缓存计费透明统计的学术文本。"
    ck = _cache_key(sample_text, True)
    cache_fp.write_text(
        json.dumps(
            {
                "key": ck,
                "ts": 123456.0,
                "response": {
                    "labels_ratio": {"0": 1.0, "1": 0.0, "2": 0.0},
                    "softmax_confidence": 0.05,
                    "segment_labels": [{"label": 0, "conf": 0.05, "position": [0, 20]}],
                    "makers_models_usage": {"total_tokens": 4321},
                },
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    zq = ZhuqueClient(api_key="dummy", cache_path=cache_fp, max_tokens_budget=50_000)
    zq.classify(sample_text, is_merge=True)
    u = zq.usage_summary()
    assert u["session_api_calls"] == 0 and u["session_cache_hits"] == 1
    assert u["session_billed_tokens"] == 0
    assert u["session_cached_original_tokens"] == 4321
    assert u["session_total_evaluated_tokens"] == 4321

    # 3. B5 + --include-v63: benchmark CLI & reproducible audit_arm_qualitative
    help_out = subprocess.check_output(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"), "--help"],
        text=True,
    )
    assert "--include-v63" in help_out and "--v63-gguf" in help_out

    spec30 = importlib.util.spec_from_file_location(
        "eval30_v63", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py")
    )
    assert spec30 is not None and spec30.loader is not None
    eval30 = importlib.util.module_from_spec(spec30)
    spec30.loader.exec_module(eval30)

    arm_dir = tmp_path / "arm_v63"
    arm_dir.mkdir()
    (arm_dir / "doc1_v63_qa.json").write_text(
        json.dumps(
            {
                "paragraphs": [
                    {"body_idx": 0, "source": src_cs, "output": out_cs_bad, "nli_contra": 0.012},
                    {"body_idx": 1, "source": "第一句。第二句。", "output": "改写首句。 次句内容。", "nli_contra": 0.004},
                    {"body_idx": 2, "source": "未改写段落。", "output": "未改写段落。", "nli_contra": 0.0},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    assert has_spurious_cjk_punc_space("改写首句。 次句内容。")
    qual = eval30.audit_arm_qualitative(arm_dir)
    assert qual["rewritten_paras_scanned"] == 2
    assert qual["hallucinated_en_paras"] == 1
    assert qual["spurious_cjk_space_paras"] == 1
    assert qual["nli_contra_max"] == 0.012 and qual["nli_contra_median"] == 0.008

    # 4. B2: release_deaigc.infer_model_version parses v5/v6/v61/v62/v63/v6.3/api accurately
    spec_rel = importlib.util.spec_from_file_location(
        "rel_v63", str(PROJECT_ROOT / "scripts" / "release_deaigc.py")
    )
    assert spec_rel is not None and spec_rel.loader is not None
    rel_mod = importlib.util.module_from_spec(spec_rel)
    spec_rel.loader.exec_module(rel_mod)
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v5_clean_Q8_0.gguf"), "", "local") == "v5"
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v6_Q8_0.gguf"), "", "local") == "v6"
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v62_Q8_0.gguf"), "", "cascade") == "v6.2"
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v63_Q8_0.gguf"), "", "cascade") == "v6.3"
    assert rel_mod.infer_model_version(None, r"checkpoints\dpo_qwen3_4b_v6.3\final_lora", "local") == "v6.3"
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v63_Q8_0.gguf"), "", "api") == "api"

    # 5. Zero-leakage val audit: short bilingual gloss (<15 CJK chars) in raw synth cache is logged transparently,
    #    while active SFT files or >=15-CJK val overlaps or ANY blind overlap still raise CRITICAL LEAKAGE.
    val_rows = [{"text": "循环神经网络（recurrent neural network，简称RNN）在序列建模与长程依赖捕捉方面表现突出。"}]
    blind_docs = [{"doc_id": "b1", "full_body_paras": ["独立封印盲测段落，记录跨学科实验设计与多维稳健性检验。"], "train_chunks": []}]
    v63_tmp = tmp_path / "v63_val_audit"
    v63_tmp.mkdir()
    (v63_tmp / "v63_sft_train.jsonl").write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "完全独立的训练语料段落，不与任何验证或盲测重合。"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (v63_tmp / "v63_synth_raw.jsonl").write_text(
        json.dumps({"ai_text": "动态图方法引入了循环神经网络（recurrent neural network，RNN）处理时序节点演化。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res_gloss = eval30.verify_candidate_zero_blind_leakage(v63_tmp, blind_docs, val_rows=val_rows)
    assert res_gloss["overlaps"] == 0
    assert len(res_gloss["val_raw_terminology_gloss_notes"]) == 1
    assert res_gloss["val_raw_terminology_gloss_notes"][0]["cjk_chars"] < 15

    # Active SFT file sharing the same 30-char val substring MUST still raise CRITICAL LEAKAGE
    (v63_tmp / "v63_sft_train.jsonl").write_text(
        json.dumps({"messages": [{"role": "assistant", "content": "动态图方法引入了循环神经网络（recurrent neural network，RNN）处理时序节点演化。"}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        eval30.verify_candidate_zero_blind_leakage(v63_tmp, blind_docs, val_rows=val_rows)


def test_v63_audit_step1_hardening_and_negative_gates(tmp_path: Path) -> None:
    """Regression & negative tests covering V6.3 Audit Step 1 fixes (P1-1, P1-5 detector, P1-6, P1-7, P2-1, P3-1)."""
    import importlib.util
    import json
    import subprocess
    import sys

    from src.auto_deaigc_engine import (
        find_hallucinated_english_tokens,
        has_hallucinated_english_tokens,
        has_spurious_cjk_punc_space,
    )
    from src.zhuque_client import ZhuqueBudgetExceededError, ZhuqueClient, _cache_key

    # 1. P1-5 detector hardening: inflections, Unicode hyphens, 2-char uppercase acronyms, empty-source fail-close
    assert find_hallucinated_english_tokens("基于ResNet骨干提取特征。", "基于ResNets骨干提取特征。") == []
    assert find_hallucinated_english_tokens("该model显著收敛。", "这些models显著收敛。") == []
    assert find_hallucinated_english_tokens("引入Gated Recur\u2010rent单元。", "引入Gated Recur-rent单元。") == []
    assert find_hallucinated_english_tokens("引入Gated Recur\u2010rent单元。", "引入Gated Recurrent单元。") == []
    assert find_hallucinated_english_tokens("人工智能与强化学习框架。", "人工智能（AI）与机器学习（ML）及RL框架。") == ["AI", "ML", "RL"]
    assert find_hallucinated_english_tokens("本文采用AI方法分析。", "该研究依托AI方法展开。") == []
    assert find_hallucinated_english_tokens("", "采用GAN模型优化。") == ["GAN"]
    assert has_hallucinated_english_tokens("采用GAN模型优化。", source="") is True

    # 2. P3-1: has_spurious_cjk_punc_space catches BOTH after-punctuation and before-punctuation spaces
    assert has_spurious_cjk_punc_space("第一句。 第二句。") is True
    assert has_spurious_cjk_punc_space("结果⟦NUM⟧ ，详见下表。") is True
    assert has_spurious_cjk_punc_space("结果⟦NUM⟧，详见下表。") is False

    # 3. P2-1: infer_model_version returns 'unknown' (not 'v5') for unrecognized custom weights
    spec_rel = importlib.util.spec_from_file_location("rel_step1", str(PROJECT_ROOT / "scripts" / "release_deaigc.py"))
    assert spec_rel is not None and spec_rel.loader is not None
    rel_mod = importlib.util.module_from_spec(spec_rel)
    spec_rel.loader.exec_module(rel_mod)
    assert rel_mod.infer_model_version(Path("custom_experimental_Q8_0.gguf"), "checkpoints/custom/lora", "local") == "unknown"
    assert len(rel_mod.compute_pipeline_code_sha256()) == 64

    # 4. P1-1 & P2-1 in 30_eval: _safe_conf(0.0)==0.0 + strict cache invalidation
    spec30 = importlib.util.spec_from_file_location("eval30_step1", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"))
    assert spec30 is not None and spec30.loader is not None
    eval30 = importlib.util.module_from_spec(spec30)
    spec30.loader.exec_module(eval30)
    assert eval30._safe_conf(0.0) == 0.0
    assert eval30._safe_conf(None) == 1.0

    qa_legacy = tmp_path / "legacy_v5_qa.json"
    qa_legacy.write_text(
        json.dumps(
            {
                "summary": {
                    "engine": "local",
                    "mode": "deep",
                    "fact_check_enabled": False,
                    "local_gguf": "",
                    "n_paras": 10,
                }
            }
        ),
        encoding="utf-8",
    )
    ok_empty_gguf, r_empty = eval30._validate_cached_arm_qa(
        qa_legacy,
        expected_engine="local",
        expected_mode="deep",
        expected_fact_check=False,
        expected_gguf="checkpoints/gguf_v5_clean/sinphony_qwen3_4b_v5_clean_Q8_0.gguf",
        expected_n_paras=10,
    )
    assert (not ok_empty_gguf) and r_empty == "gguf_missing"

    qa_v63_old = tmp_path / "old_pipeline_qa.json"
    qa_v63_old.write_text(
        json.dumps(
            {
                "summary": {
                    "engine": "local",
                    "mode": "deep",
                    "fact_check_enabled": False,
                    "local_gguf": "sinphony_qwen3_4b_v63_Q8_0.gguf",
                    "n_paras": 10,
                    "proxy_dir": "checkpoints/vip_proxy_qwen05b_v6/best",
                    "local_lora": "checkpoints/dpo_qwen3_4b_v63/final_lora",
                }
            }
        ),
        encoding="utf-8",
    )
    ok_gv, r_gv = eval30._validate_cached_arm_qa(
        qa_v63_old,
        expected_engine="local",
        expected_mode="deep",
        expected_fact_check=False,
        expected_gguf="checkpoints/gguf_v63/sinphony_qwen3_4b_v63_Q8_0.gguf",
        expected_n_paras=10,
        expected_proxy_dir="checkpoints/vip_proxy_qwen05b_v6/best",
        expected_lora="checkpoints/dpo_qwen3_4b_v63/final_lora",
        expected_pipeline_gate_version=rel_mod.PIPELINE_GATE_VERSION,
        expected_pipeline_code_sha256=rel_mod.compute_pipeline_code_sha256(),
    )
    assert (not ok_gv) and r_gv == "pipeline_gate_version_missing"

    # 5. P1-6: val 443 manifest hash check + raw gloss active-file assertion + V6 intermediate n-gram check
    blind_para = "封印盲测独立段落，记录不同学科在长文本学术论证中的结构性差异与统计稳健性表现。"
    val_full_para = "验证集全文段落，不在chunk切片中，仅存在于split_manifest的443个封存哈希中。"
    val_full_hash = eval30._sha1_text(val_full_para)
    blind_docs = [{"doc_id": "b1", "full_body_paras": [blind_para], "train_chunks": []}]

    cand_val_leak = tmp_path / "cand_val_443"
    cand_val_leak.mkdir()
    (cand_val_leak / "v63_sft_train.jsonl").write_text(
        json.dumps({"messages": [{"role": "assistant", "content": val_full_para}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        eval30.verify_candidate_zero_blind_leakage(cand_val_leak, blind_docs, extra_val_hashes={val_full_hash})

    # V6 directory audit catches 30-char blind n-gram inside an intermediate file (e.g. v6_v5_train_outputs.jsonl)
    v6_tmp = tmp_path / "v6_dir_leak"
    v6_tmp.mkdir()
    (v6_tmp / "v6_v5_train_outputs.jsonl").write_text(
        json.dumps({"v5_output": "前置文本：" + blind_para[2:36] + "后置文本。"}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        eval30.verify_zero_blind_leakage(v6_tmp, blind_docs)

    # 6. P1-7 negative tests: (a) missing arm_dir -> fail-closed; (b) injected hallucinated EN -> fail-closed; (c) stale JSON -> Gate 7 blocked
    spec32 = importlib.util.spec_from_file_location("p4_step1", str(PROJECT_ROOT / "scripts" / "32_run_phase4_verify.py"))
    assert spec32 is not None and spec32.loader is not None
    p4_mod = importlib.util.module_from_spec(spec32)
    spec32.loader.exec_module(p4_mod)

    # (a) missing arm_dir via CLI subprocess MUST return non-zero exit code & all_phase4_gates_passed=False
    out_missing = tmp_path / "p4_missing.json"
    proc_missing = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "32_run_phase4_verify.py"),
            "--out",
            str(out_missing),
            "--cand-tag",
            "v63",
            "--arm-dir",
            str(tmp_path / "does_not_exist"),
            "--test-target",
            "tests/test_pipeline.py::test_v62_dpo_margin_guard_and_sft_anchor",
        ],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    assert proc_missing.returncode != 0
    p4_missing_json = json.loads(out_missing.read_text(encoding="utf-8"))
    assert p4_missing_json["all_phase4_gates_passed"] is False
    assert p4_missing_json["qualitative_audit_passed"] is False
    g7_missing, reasons_missing = eval30.verify_phase4_gate7(p4_missing_json, cand_tag="v63")
    assert not g7_missing and reasons_missing

    # (b) injected hallucinated English paragraph -> qualitative_audit_passed=False & Gate 7 blocked
    bad_arm = tmp_path / "bad_arm_en"
    bad_arm.mkdir()
    (bad_arm / "doc1_v63_qa.json").write_text(
        json.dumps(
            {
                "paragraphs": [
                    {"body_idx": 0, "source": "该方法有效提升检索精度。", "output": "该方法依托GAN有效提升检索精度。", "nli_contra": 0.002}
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    bad_audit = p4_mod.run_arm_qualitative_audit(bad_arm, "v63")
    assert bad_audit["qualitative_audit_passed"] is False
    assert bad_audit["v63_qualitative_hallucinated_en_paras"] == 1

    # (c) clean arm passes Gate 7, then mutating arm QA makes Phase 4 JSON STALE and blocks Gate 7!
    good_arm = tmp_path / "good_arm"
    good_arm.mkdir()
    qa_good_fp = good_arm / "doc1_v63_qa.json"
    qa_good_fp.write_text(
        json.dumps(
            {
                "paragraphs": [
                    {"body_idx": 0, "source": "该方法有效提升检索精度。", "output": "这一方案在检索精度上表现出明显提升。", "nli_contra": 0.002}
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    good_audit = p4_mod.run_arm_qualitative_audit(good_arm, "v63")
    cur_code_sha = rel_mod.compute_pipeline_code_sha256()
    valid_p4 = {
        "timestamp_utc": "2026-12-23T18:00:00+00:00",
        "all_phase4_gates_passed": True,
        "full_pytest_passed": True,
        "pytest_passed_count": 41,
        "pytest_failed_count": 0,
        "privacy_gate_violations": 0,
        "pipeline_code_sha256": cur_code_sha,
        **good_audit,
    }
    g7_ok, g7_ok_r = eval30.verify_phase4_gate7(
        valid_p4, expected_arm_dir=good_arm, expected_pipeline_code_sha256=cur_code_sha, cand_tag="v63"
    )
    assert g7_ok and g7_ok_r == []
    # Now mutate QA file -> stale arm_qa_sha256 MUST fail Gate 7!
    qa_good_fp.write_text(
        json.dumps({"paragraphs": [{"body_idx": 0, "source": "原句。", "output": "修改后句。", "nli_contra": 0.001}]}, ensure_ascii=False),
        encoding="utf-8",
    )
    g7_stale, stale_r = eval30.verify_phase4_gate7(
        valid_p4, expected_arm_dir=good_arm, expected_pipeline_code_sha256=cur_code_sha, cand_tag="v63"
    )
    assert (not g7_stale) and ("stale_arm_qa_sha256_mismatch" in stale_r)

    # 7. ZhuqueClient cache_only mode: cache hit succeeds with 0 API calls; cache miss raises without network/key
    zq_cache = tmp_path / "zq_cache.jsonl"
    hit_text = "缓存命中测试学术段落内容。"
    k = _cache_key(hit_text, is_merge=True)
    zq_cache.write_text(
        json.dumps({"key": k, "ts": 1.0, "response": {"label": 0, "makers_models_usage": {"total_tokens": 55}}}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    zq = ZhuqueClient(cache_path=zq_cache, max_tokens_budget=0, cache_only=True)
    resp = zq.classify(hit_text, is_merge=True)
    assert resp["label"] == 0 and zq.usage_summary()["session_billed_tokens"] == 0
    with pytest.raises(ZhuqueBudgetExceededError, match="cache_only"):
        zq.classify("未命中缓存的新文本段落。", is_merge=True)

    # 8. P2-2 & P1-1/P1-6 additions: NLI degradation warning, pre-gate stage cache audit, v6_synth_raw split guard
    w_warn = eval30.compute_nli_degradation_warning(0.0067, 0.0051, nli_gt_005_count=2, nli_contra_p95=0.0309)
    assert w_warn["crash_guard_passed"] is True
    assert w_warn["warning_threshold"] == 0.0065
    assert w_warn["within_warning_threshold"] is False
    assert w_warn["nli_gt_005_count"] == 2

    w_ok = eval30.compute_nli_degradation_warning(0.0062, 0.0095, nli_gt_005_count=2, nli_contra_p95=0.0151)
    assert w_ok["crash_guard_passed"] is True
    assert w_ok["warning_threshold"] == 0.0109
    assert w_ok["within_warning_threshold"] is True

    w_crash = eval30.compute_nli_degradation_warning(0.0098, 0.0095, nli_gt_005_count=4, nli_contra_p95=0.0312)
    assert w_crash["crash_guard_passed"] is False

    # Pre-gate stage cache catches raw hallucinated EN candidate even when post-gate QA output is clean
    pg_dir = tmp_path / "pre_gate_arm"
    pg_dir.mkdir()
    (pg_dir / "doc1_v63_qa.json").write_text(
        json.dumps(
            {"paragraphs": [{"body_idx": 0, "source": "该方法有效提升模型泛化能力。", "output": "这一方案提升了模型泛化能力。"}]},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (pg_dir / "doc1_v63_stage_cache.json").write_text(
        json.dumps(
            {
                "local_cands": {
                    "0": [
                        ["local_v5_direct_1", "该方法依托GAN提升了模型泛化能力。"],
                        ["local_v5_direct_2", "这一方案提升了模型泛化能力。"],
                    ]
                }
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    pg_res = eval30.audit_arm_pre_gate_stage_cache(pg_dir)
    assert pg_res["raw_candidates_scanned"] == 2
    assert pg_res["raw_hallucinated_en_cands"] == 1
    assert pg_res["raw_hallucinated_en_paras"] == 1
    assert pg_res["raw_hallucinated_en_rate"] == 0.5

    # v6_synth_raw.jsonl: split="val" allowed & counted, split="train" colliding with val_hashes MUST raise
    v6_split_ok = tmp_path / "v6_split_ok"
    v6_split_ok.mkdir()
    (v6_split_ok / "v6_synth_raw.jsonl").write_text(
        json.dumps({"split": "val", "human_text": val_full_para}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res_split_ok = eval30.verify_zero_blind_leakage(v6_split_ok, blind_docs, extra_val_hashes={val_full_hash})
    assert res_split_ok["val_exact_skipped_val_split_rows"] == 1

    v6_split_bad = tmp_path / "v6_split_bad"
    v6_split_bad.mkdir()
    (v6_split_bad / "v6_synth_raw.jsonl").write_text(
        json.dumps({"split": "train", "human_text": val_full_para}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(AssertionError, match="CRITICAL LEAKAGE"):
        eval30.verify_zero_blind_leakage(v6_split_bad, blind_docs, extra_val_hashes={val_full_hash})


def test_v64_covering_nli_p15_dpo_cap_and_p22_high_risk_residual() -> None:
    """V6.4 regression tests: covering-span NLI pairs, SFT reverse-EN gate, P1-5 DPO low-AI cap, P2-2 residual selector."""
    import importlib.util
    from src.metrics import _build_covering_nli_pairs

    # 1. Covering-span NLI pairs keep shifted long-paragraph sentence boundaries covered within budget
    s1 = "中国互联网络信息中心发布的第52次统计报告指出，截至2023年6月我国网民规模达到10.79亿人，网络普及率持续提升。"
    s2 = "随着网民数量增长，越来越多消费者开始依托电商平台选购生鲜与净菜，2022年净菜产量较2014年大幅扩张。"
    s3 = "与此同时，国家发改委与中央一号文件相继明确鼓励半成品净菜与中央厨房产业标准化发展。"
    s4 = "半成品净菜正好契合快节奏生活下的便捷饮食需求，帮助消费者节省烹饪时间与精力。"
    src_long = s1 + s2 + s3 + s4
    # Shifted rewrite merges s3 and s4 slightly shorter so chunk boundaries shift
    cand_long = (
        "据第52次网络发展统计报告，截至2023年6月我国网民达10.79亿人。"
        "网民增加带动电商农产品消费，2022年净菜产量显著高于2014年。"
        "国家发改委与中央文件均鼓励推进半成品净菜和中央厨房规范发展，而半成品净菜恰好契合快节奏生活下的便捷饮食需要，省时又省力。"
    )
    fwd_pairs, bwd_pairs = _build_covering_nli_pairs(src_long, cand_long, max_pair_chars=460, chunk_chars=150)
    assert fwd_pairs and bwd_pairs
    # Every covering pair stays within 512-token-safe budget and the tail hypothesis s4 is covered by cand tail
    assert all(len(p) + len(h) <= 460 for p, h in fwd_pairs)
    assert all(len(p) + len(h) <= 460 for p, h in bwd_pairs)
    assert any(("省时又省力" in p and "半成品净菜正好契合" in h) for p, h in bwd_pairs)

    # 2. P2-2 capped high-risk residual selector: selects top-K >=0.35, excludes keep_original & already_queued
    spec_rel = importlib.util.spec_from_file_location("rel_v64", str(PROJECT_ROOT / "scripts" / "release_deaigc.py"))
    assert spec_rel is not None and spec_rel.loader is not None
    rel_mod = importlib.util.module_from_spec(spec_rel)
    spec_rel.loader.exec_module(rel_mod)
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v64_Q8_0.gguf"), "checkpoints/dpo_qwen3_4b_v64/final_lora", "local") == "v6.4"
    assert rel_mod._is_v5_washed_strategy("rescue_v5_res_hop_t80_1") is True
    mock_results = [
        {"body_idx": 0, "high_risk_para": True, "selected_strategy": "keep_original", "status": "kept_original_safer", "final_v5_prob": 0.96},
        {"body_idx": 1, "high_risk_para": True, "selected_strategy": "local_v5_direct_1", "status": "gate_passed", "final_v5_prob": 0.82},
        {"body_idx": 2, "high_risk_para": True, "selected_strategy": "local_v5_direct_2", "status": "gate_passed", "final_v5_prob": 0.55},
        {"body_idx": 3, "high_risk_para": True, "selected_strategy": "local_v5_direct_1", "status": "gate_passed", "final_v5_prob": 0.20},
        {"body_idx": 4, "high_risk_para": False, "selected_strategy": "local_v5_direct_1", "status": "gate_passed", "final_v5_prob": 0.45},
        {"body_idx": 5, "high_risk_para": True, "selected_strategy": "local_v5_direct_1", "status": "gate_passed", "final_v5_prob": 0.71},
    ]
    picked_res = rel_mod.select_capped_high_risk_residual_indices(mock_results, already_queued={0}, prob_min=0.35, max_per_doc=2)
    assert picked_res == [1, 5], f"Expected top-2 high-risk residual [1, 5], got {picked_res}"

    # 3. P1-5 in 31_build: SFT rejects target introducing English missing from AI prompt; DPO drops low-AI runon-only & enforces 25% cap
    spec31 = importlib.util.spec_from_file_location("b31_v64", str(PROJECT_ROOT / "scripts" / "31_build_v61_deep_sft_dpo.py"))
    assert spec31 is not None and spec31.loader is not None
    b31 = importlib.util.module_from_spec(spec31)
    spec31.loader.exec_module(b31)

    hu_en = "本文提出基于自然语言处理（Natural Language Processing）的层次建模框架，用于提升跨领域文本分类的泛化性能。"
    ai_no_en = "本研究构建了一种面向跨领域文本分类的层次化语义建模方案，旨在显著改善模型在不同主题语料上的泛化表现。"
    ok_rev, r_rev, _ = b31.evaluate_sft_pair_gates(
        hu=hu_en, ai=ai_no_en, bge_sim=0.92, nli_entail=0.88, nli_contra=0.01,
        p_h_ai=0.05, p_a_ai=0.82, terms=[], sealed_hashes=set(),
    )
    assert (not ok_rev) and r_rev == "target_hallucinated_english_token"

    # runon_comma alone with p_v6_out <= p_chosen MUST NOT be eligible!
    cls_runon_low = b31.classify_v6_failure_item(
        cleaned_masked="本方法在多组公开数据集上完成实验验证，结果表明特征融合模块能够有效降低分类误差。",
        masked_ai="本研究基于多组基准数据集开展了系统实验，结果证明特征融合机制显著减少了预测误差。",
        restored="本方法在多组公开数据集上完成实验验证，结果表明特征融合模块能够有效降低分类误差。",
        human_text="本研究基于多组基准数据集开展了系统实验，结果证明特征融合机制显著减少了预测误差。",
        p_v6_out=0.04, p_chosen=0.08, nli_contra=0.01, nli_entail=0.90,
        placeholder_broken=False, runon=True, typo_leak=False, rigid_bad=False, copy_to_ai=0.05,
    )
    assert cls_runon_low["eligible"] is False and cls_runon_low["v6_subbucket"] == "clean"

    # runon_comma with p_v6_out > p_chosen IS eligible
    cls_runon_hi = b31.classify_v6_failure_item(
        cleaned_masked="本方法在多组公开数据集上完成实验验证，结果表明特征融合模块能够有效降低分类误差。",
        masked_ai="本研究基于多组基准数据集开展了系统实验，结果证明特征融合机制显著减少了预测误差。",
        restored="本方法在多组公开数据集上完成实验验证，结果表明特征融合模块能够有效降低分类误差。",
        human_text="本研究基于多组基准数据集开展了系统实验，结果证明特征融合机制显著减少了预测误差。",
        p_v6_out=0.20, p_chosen=0.08, nli_contra=0.01, nli_entail=0.90,
        placeholder_broken=False, runon=True, typo_leak=False, rigid_bad=False, copy_to_ai=0.05,
    )
    assert cls_runon_hi["eligible"] is True and "runon_comma" in cls_runon_hi["failure_types"]

    # assemble_dpo_rows hard cap: 3 gt items + 10 le items with cap=0.25 -> at most 1 le item (1/4 = 25.0%), backfill from cons/raw!
    by_t = {}
    cons_p = []
    v6_p = []
    raw_p = []
    for i in range(16):
        tid = f"t{i}"
        by_t[tid] = {
            "task_id": tid,
            "masked_ai": f"原文人工智能草稿段落编号{i}，用于测试偏好对齐数据构造逻辑。",
            "masked_human": f"人工撰写的学术正文段落编号{i}，保持客观准确与语义一致。",
            "p_ai_human": 0.10,
            "p_ai_ai": 0.85,
        }
        cons_p.append({"task_id": tid, "masked_rej": f"保守微调版本段落编号{i}，保留较多原句结构。", "p_rej": 0.65, "copy_to_ai": 0.60})
        raw_p.append(by_t[tid])
    for i in range(13):
        p_v = 0.55 if i < 3 else 0.03  # 3 items > p_chosen (0.10), 10 items <= p_chosen
        v6_p.append({
            "task_id": f"t{i}",
            "masked_rej": f"模型真实失败输出段落编号{i}，触发严格规则缺陷校验。",
            "p_v6_out": p_v,
            "placeholder_broken": True,
            "runon": False,
            "strict_fail": True,
            "v6_subbucket": "v6_high_ai_residual" if p_v >= 0.45 else "v6_quality_defect",
            "failure_types": ["placeholder_broken"],
        })

    def _rb(pair, rej_m, nt, ex):
        r = {"task_id": pair["task_id"], "neg_type": nt, "prompt": pair["masked_ai"], "chosen": pair["masked_human"], "rejected": rej_m}
        if ex:
            r.update(ex)
        return r, "ok"

    rows_cap, cnt_cap, drops_cap = b31.assemble_dpo_rows(
        by_task=by_t, cons_eligible=cons_p, v6_eligible=v6_p, raw_eligible=raw_p,
        row_builder=_rb, target_total=12, cons_quota=4, v6_quota=8, raw_quota=4,
        v6_le_chosen_max_ratio=0.25,
    )
    v6_sel = [r for r in rows_cap if r["neg_type"] == "v6_real_failure"]
    v6_le_sel = [r for r in v6_sel if r["p_v6_out"] <= by_t[r["task_id"]]["p_ai_human"]]
    assert len(rows_cap) == 12
    assert len(v6_sel) == 4  # 3 gt + 1 le (exact 25%)
    assert len(v6_le_sel) == 1 and (len(v6_le_sel) / len(v6_sel)) <= 0.25 + 1e-9
    assert drops_cap["v6_real_failure:le_chosen_cap"] > 0


def test_unified_fair_gate1_to_gate8_and_fact_audit_governance(tmp_path: Path):
    """Verify Gate 1–Gate 8 fail-closed evaluator, Gate 7 full code_sha256 check, and Gate 8 fact-audit provenance."""
    import hashlib
    import importlib.util
    import json

    def _load(name: str, rel: str):
        p = PROJECT_ROOT / rel
        spec = importlib.util.spec_from_file_location(name, str(p))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    eval30 = _load("eval30_gov_test", "scripts/30_eval_v6_blind_benchmark.py")

    # 1. Create a fake arm dir with 1 QA file so manifest SHA checks are tested live
    arm_dir = tmp_path / "arm_v62"
    arm_dir.mkdir()
    qa_fp = arm_dir / "doc1_v62_qa.json"
    qa_fp.write_text(json.dumps({"summary": {"n_paras": 1}, "paragraphs": []}, ensure_ascii=False), encoding="utf-8")
    qa_sha, qa_cnt = eval30._compute_arm_qa_manifest_sha256(arm_dir)
    assert qa_cnt == 1 and len(qa_sha) == 64

    # 2. Gate 7 must fail when full code_sha256 mismatches or timestamp_utc is missing
    good_p4 = {
        "timestamp_utc": "2026-12-23T18:00:00+00:00",
        "all_phase4_gates_passed": True,
        "full_pytest_passed": True,
        "pytest_passed_count": 40,
        "pytest_failed_count": 0,
        "privacy_gate_violations": 0,
        "qualitative_audit_passed": True,
        "qualitative_audit_status": "passed",
        "arm_qa_count": 1,
        "arm_qa_sha256": qa_sha,
        "pipeline_code_sha256": "pipe_sha_abc",
        "code_sha256": "full_code_sha_xyz",
        "v62_qualitative_hallucinated_en_paras": 0,
        "v62_qualitative_spurious_cjk_spaces": 0,
    }
    ok_g7, reasons_g7 = eval30.verify_phase4_gate7(
        good_p4,
        expected_arm_dir=arm_dir,
        expected_pipeline_code_sha256="pipe_sha_abc",
        expected_code_sha256="full_code_sha_xyz",
        cand_tag="v62",
    )
    assert ok_g7 is True and reasons_g7 == []

    bad_p4 = dict(good_p4, code_sha256="stale_code_sha", timestamp_utc="")
    ok_g7_bad, reasons_g7_bad = eval30.verify_phase4_gate7(
        bad_p4,
        expected_arm_dir=arm_dir,
        expected_pipeline_code_sha256="pipe_sha_abc",
        expected_code_sha256="full_code_sha_xyz",
        cand_tag="v62",
    )
    assert ok_g7_bad is False
    assert "stale_phase4_code_sha256_mismatch" in reasons_g7_bad
    assert "missing_timestamp_utc" in reasons_g7_bad

    # 3. Gate 8 fact fidelity check: pass on valid schema + matching QA hash + >=97% factual & >=95% clean
    good_fa = {
        "schema_version": "fact_audit_v1",
        "arms": {
            "v5": {"rewritten_total": 80, "audited": 80, "unaudited_count": 0, "factual_ok_count": 72, "factual_ok_rate": 0.90, "fully_clean_count": 68, "fully_clean_rate": 0.85},
            "v62": {"arm_qa_sha256": qa_sha, "rewritten_total": 92, "audited": 92, "unaudited_count": 0, "factual_ok_count": 91, "factual_ok_rate": 0.9891, "fully_clean_count": 91, "fully_clean_rate": 0.9891, "fact_fail_count": 1, "tone_only_count": 0, "severe_colloquial_count": 0, "severe_colloquial_in_fact_fail": 0, "severe_colloquial_in_tone_only": 0, "active_cache_tokens": 66000},
            "v64": {"arm_qa_sha256": qa_sha, "rewritten_total": 90, "audited": 90, "unaudited_count": 0, "factual_ok_count": 80, "factual_ok_rate": 0.8889, "fully_clean_count": 79, "fully_clean_rate": 0.8778, "fact_fail_count": 10, "tone_only_count": 1, "severe_colloquial_count": 4, "severe_colloquial_in_fact_fail": 3, "severe_colloquial_in_tone_only": 1, "active_cache_tokens": 65000},
        },
    }
    ok_g8, r_g8, _ = eval30.verify_fact_audit_gate8(good_fa, cand_tag="v62", expected_arm_dir=arm_dir)
    assert ok_g8 is True and r_g8 == []
    ok_g8_v64, r_g8_v64, _ = eval30.verify_fact_audit_gate8(good_fa, cand_tag="v64", expected_arm_dir=arm_dir)
    assert ok_g8_v64 is False and any("factual_ok_below_threshold" in x for x in r_g8_v64)

    # 4. Unified Gate 1–Gate 8 must FAIL Gate 4b if rewritten-para NLI > 0.009 even when all-para NLI <= 0.009
    arm_sum = {
        "v5": {"zhuque_scored_papers": 9, "zhuque_mean_pct": 3.52, "zhuque_zero_pct_papers": 8, "bge_mean": 0.958, "nli_contra_mean": 0.0081, "rigid_pass_rate": 1.0, "typo_leaks_total": 0, "qualitative_audit": {"hallucinated_en_paras": 0, "spurious_cjk_space_paras": 0}},
        "v62": {"zhuque_scored_papers": 9, "zhuque_mean_pct": 1.06, "zhuque_zero_pct_papers": 8, "bge_mean": 0.966, "nli_contra_mean": 0.0116, "all_para_nli_contra_mean": 0.0079, "nli_contra_rew_micro_mean": 0.0101, "rigid_pass_rate": 1.0, "typo_leaks_total": 0, "qualitative_audit": {"hallucinated_en_paras": 0, "spurious_cjk_space_paras": 0}},
    }
    pg_fail = eval30.evaluate_unified_promotion_gates(
        cand_tag="v62", arm_summary=arm_sum, leak_overlaps=0, g7_ok=True, g8_ok=True,
    )
    assert pg_fail["gate_4_nli_contra_le_0015"] is True
    assert pg_fail["gate_4b_nli_contra_le_0009"] is False
    assert pg_fail["all_passed"] is False
    assert pg_fail["verdict"] == "HOLD_DEFAULT_V5"

    # When rewritten-para NLI drops to <= 0.009 and all 8 gates pass -> PROMOTE_ELIGIBLE
    arm_sum["v62"]["nli_contra_mean"] = 0.0084
    pg_pass = eval30.evaluate_unified_promotion_gates(
        cand_tag="v62", arm_summary=arm_sum, leak_overlaps=0, g7_ok=True, g8_ok=True,
    )
    assert pg_pass["all_passed"] is True
    assert pg_pass["verdict"] == "PROMOTE_ELIGIBLE"


def test_v6_leakage_audit_val_ngram_gloss_vs_prose(tmp_path: Path):
    """Verify verify_zero_blind_leakage scans val 30-grams, logs short bilingual glosses transparently, and hard-fails prose."""
    import importlib.util
    import json

    p = PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"
    spec = importlib.util.spec_from_file_location("eval30_leak_test", str(p))
    assert spec is not None and spec.loader is not None
    eval30 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval30)

    v6_dir = tmp_path / "v6"
    v6_dir.mkdir()
    val_text = "在序列建模任务中，循环神经网络（recurrent neural network，简称RNN）能够捕获长程依赖特征并提升时序预测精度。"
    (v6_dir / "v6_val_human.jsonl").write_text(json.dumps({"text": val_text}, ensure_ascii=False) + "\n", encoding="utf-8")

    # Case A: only short bilingual terminology gloss (<15 CJK chars in matched 30-gram) -> disclosed, not crash
    gloss_train = "另一项医学影像研究也提及循环神经网络（recurrent neural network，简称RNN）在辅助诊断中的早期应用。"
    (v6_dir / "v6_sft_train.jsonl").write_text(
        json.dumps({"task_id": "t_gloss", "messages": [{"role": "user", "content": gloss_train}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    res = eval30.verify_zero_blind_leakage(v6_dir, blind_docs=[])
    assert res["val_ngram_non_gloss_overlaps"] == 0
    assert res["val_terminology_gloss_active_rows"] == 1
    assert res["val_terminology_gloss_active_files"] == ["v6_sft_train.jsonl"]

    # Case B: real Chinese prose 30-gram overlap (>=15 CJK chars) -> hard AssertionError
    prose_leak = "本段复制了验证集正文：能够捕获长程依赖特征并提升时序预测精度。这是真实的跨分割正文泄漏。"
    val_text2 = "前文介绍背景方法，能够捕获长程依赖特征并提升时序预测精度。这是真实的跨分割正文泄漏。后文分析结果。"
    (v6_dir / "v6_val_human.jsonl").write_text(json.dumps({"text": val_text2}, ensure_ascii=False) + "\n", encoding="utf-8")
    (v6_dir / "v6_sft_train.jsonl").write_text(
        json.dumps({"task_id": "t_prose", "messages": [{"role": "user", "content": prose_leak}]}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        eval30.verify_zero_blind_leakage(v6_dir, blind_docs=[])
        assert False, "Expected AssertionError for real val prose 30-gram overlap"
    except AssertionError as exc:
        assert "CRITICAL LEAKAGE" in str(exc)


def test_v641_tiered_nli_cap_and_penalty():
    """Verify v6.4.1 risk-stratified NLI ceilings block low-risk outliers while preserving high-risk headroom."""
    import importlib.util

    rel_p = PROJECT_ROOT / "scripts" / "release_deaigc.py"
    spec = importlib.util.spec_from_file_location("rel_v641_test", str(rel_p))
    assert spec is not None and spec.loader is not None
    rel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel_mod)

    assert (
        "v6.7.1" in rel_mod.PIPELINE_GATE_VERSION
        and "nlitier" in rel_mod.PIPELINE_GATE_VERSION
        and "stutter" in rel_mod.PIPELINE_GATE_VERSION
        and "cotfg" in rel_mod.PIPELINE_GATE_VERSION
        and "bilingualexp" in rel_mod.PIPELINE_GATE_VERSION
        and "statsig" in rel_mod.PIPELINE_GATE_VERSION
        and "2stagefg" in rel_mod.PIPELINE_GATE_VERSION
        and "syntaxrep" in rel_mod.PIPELINE_GATE_VERSION
    )
    # Low-risk (<0.35): strict 0.06 ceiling (blocks 0.15-0.25 outliers like psychology p#7)
    assert rel_mod.effective_nli_contra_max(0.10, 0.25, use_llm_fact_critic=False) == 0.06
    assert rel_mod.effective_nli_contra_max(0.34, 0.25, use_llm_fact_critic=True) == 0.06
    # Medium-risk (0.35..0.65): 0.10 ceiling
    assert rel_mod.effective_nli_contra_max(0.50, 0.25, use_llm_fact_critic=False) == 0.10
    # High-risk (>=0.65): 0.14 local / 0.20 with online LLM fact critic
    assert rel_mod.effective_nli_contra_max(0.85, 0.25, use_llm_fact_critic=False) == 0.14
    assert rel_mod.effective_nli_contra_max(0.85, 0.25, use_llm_fact_critic=True) == 0.20
    # Respects tighter cfg_nli_max
    assert rel_mod.effective_nli_contra_max(0.85, 0.05, use_llm_fact_critic=True) == 0.05

    # Smooth NLI ranking penalty: 0 for <=0.02, strictly increasing above 0.02
    assert rel_mod.compute_nli_risk_penalty(0.0) == 0.0
    assert rel_mod.compute_nli_risk_penalty(0.02) == 0.0
    p05 = rel_mod.compute_nli_risk_penalty(0.05)
    p10 = rel_mod.compute_nli_risk_penalty(0.10)
    assert 0.0 < p05 < p10 <= 0.25


def test_v16_v64_ckpt50_defaults_fallback_and_dual_gate8(tmp_path: Path, monkeypatch) -> None:
    """Verify v1.6.1 strict HOLD_DEFAULT_V5 production defaults, opt-in experimental V6.4-ckpt50 override, EQ_REF protection, and dual Gate 8 policies."""
    import importlib.util

    from app.sinphony_server import SinphonyApp
    import src.local_llm_backend as llb

    rel_p = PROJECT_ROOT / "scripts" / "release_deaigc.py"
    spec = importlib.util.spec_from_file_location("rel_v16_test", str(rel_p))
    assert spec is not None and spec.loader is not None
    rel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel_mod)

    # 1. infer_model_version parses v64_ckpt50 cleanly
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v64_ckpt50_Q8_0.gguf"), "", "local") == "v6.4-ckpt50"
    assert rel_mod.infer_model_version(None, "checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora", "cascade") == "v6.4-ckpt50"

    # 2. Strict HOLD_DEFAULT_V5: production defaults remain V5 Clean even if experimental V6.4-ckpt50 weights exist on disk!
    iso = tmp_path / "iso_repo"
    (iso / "checkpoints" / "vip_proxy_qwen05b_v5_clean" / "best").mkdir(parents=True)
    (iso / "checkpoints" / "vip_proxy_qwen05b_v5_clean" / "best" / "model.safetensors").write_bytes(b"0" * 64)
    (iso / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora").mkdir(parents=True)
    (iso / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora" / "adapter_model.safetensors").write_bytes(b"0" * 64)
    (iso / "checkpoints" / "vip_proxy_qwen05b_v6" / "best").mkdir(parents=True)
    (iso / "checkpoints" / "vip_proxy_qwen05b_v6" / "best" / "model.safetensors").write_bytes(b"0" * 64)
    (iso / "checkpoints" / "dpo_qwen3_4b_v64_ckpt50" / "final_lora").mkdir(parents=True)
    (iso / "checkpoints" / "dpo_qwen3_4b_v64_ckpt50" / "final_lora" / "adapter_model.safetensors").write_bytes(b"0" * 64)

    assert rel_mod.resolve_default_proxy_rel("", iso) == rel_mod.DEFAULT_PROXY_REL and "v5_clean" in rel_mod.DEFAULT_PROXY_REL
    assert rel_mod.resolve_default_lora_rel("", iso) == rel_mod.DEFAULT_LORA_REL and "v5_clean" in rel_mod.DEFAULT_LORA_REL

    app_v5 = SinphonyApp(project_root=iso)
    st_v5 = app_v5.get_model_status()
    assert st_v5["all_ready"] is True and st_v5["model_tier"] == "v5_clean"
    assert st_v5["experimental_v64_available"] is True
    assert "v5_clean" in st_v5["lora_path"] and "v5_clean" in st_v5["proxy_path"]

    # Explicit opt-in override for experimental V6.4-ckpt50 + V6 Proxy always works
    assert rel_mod.resolve_default_proxy_rel(rel_mod.EXPERIMENTAL_PROXY_REL, iso) == rel_mod.EXPERIMENTAL_PROXY_REL
    assert rel_mod.resolve_default_lora_rel(rel_mod.EXPERIMENTAL_LORA_REL, iso) == rel_mod.EXPERIMENTAL_LORA_REL

    # 3. find_v5_gguf_model default strictly uses V5 Clean unless explicitly overridden
    monkeypatch.delenv("SINPHONY_GGUF", raising=False)
    monkeypatch.delenv("SINPHONY_V5_GGUF", raising=False)
    assert "gguf_v5_clean" in str(llb.DEFAULT_GGUF_DIR)
    assert "gguf_v64_ckpt50" in str(llb.EXPERIMENTAL_GGUF_DIR)
    assert llb.PREFERRED_GGUF_NAMES[0] == "sinphony_qwen3_4b_v5_clean_Q8_0.gguf"

    # 4. v6.4.3 EQ_REF rigid protection: dropping 公式(4) or (2) in 公式(1)和(2) MUST fail check_rigid_tokens!
    assert not check_rigid_tokens(
        "用户与电影的完整初级特征表示如公式(4)所示。",
        "用户与电影的完整初级特征表示采用拼接融合。",
    ).passed
    assert check_rigid_tokens(
        "用户与电影的完整初级特征表示如公式(4)所示。",
        "用户与电影特征拼接见式（4）。",
    ).passed
    assert not check_rigid_tokens(
        "由公式(1)和(2)分别计算出用户特征与电影特征。",
        "由公式(1)计算出用户特征与电影特征。",
    ).passed
    assert check_rigid_tokens(
        "由公式(1)和(2)分别计算出用户特征与电影特征。",
        "依据式（1）与公式（2）得到用户与电影特征。",
    ).passed

    # 5. Version badge consistency across README_RELEASE.md, index.html, and pyproject.toml
    assert "v1.6.2" in (PROJECT_ROOT / "README_RELEASE.md").read_text(encoding="utf-8")
    assert ">v1.6.2<" in (PROJECT_ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert 'version = "1.6.2"' in (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")

    # 6. Dual-mode Gate 8 policy verification (online_strict vs local_relative)
    ev_p = PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"
    spec_ev = importlib.util.spec_from_file_location("ev30_v16_test", str(ev_p))
    assert spec_ev is not None and spec_ev.loader is not None
    ev30 = importlib.util.module_from_spec(spec_ev)
    spec_ev.loader.exec_module(ev30)

    fa_mock = {
        "schema_version": "fact_audit_v1",
        "arms": {
            "v5": {"rewritten_total": 76, "audited": 76, "unaudited_count": 0, "factual_ok_count": 72, "factual_ok_rate": 72 / 76, "fully_clean_count": 71, "fully_clean_rate": 71 / 76},
            "v64_ckpt50": {"rewritten_total": 90, "audited": 90, "unaudited_count": 0, "factual_ok_count": 86, "factual_ok_rate": 86 / 90, "fully_clean_count": 83, "fully_clean_rate": 83 / 90},
        },
    }
    ok_strict, _, _ = ev30.verify_fact_audit_gate8(fa_mock, cand_tag="v64_ckpt50", min_factual_ok_rate=0.97, min_fully_clean_rate=0.95)
    ok_local, reasons_local, _ = ev30.verify_fact_audit_gate8(fa_mock, cand_tag="v64_ckpt50", min_factual_ok_rate=0.95, min_fully_clean_rate=0.92)
    assert ok_strict is False
    assert ok_local is True and not reasons_local


def test_v642_audit_heterogeneous_gate8_floor_tiebreak_and_release_gate(tmp_path: Path) -> None:
    """Verify P1-2 heterogeneous Gate 8 anti-circularity, Gate 1 0.00%-floor confidence tie-break, and fail-closed pack_github_release gate."""
    import importlib.util
    import json

    from scripts.pack_github_release import build_release_bundle, verify_promotion_artifact

    spec_33 = importlib.util.spec_from_file_location("audit33_test", str(PROJECT_ROOT / "scripts" / "33_audit_fact_fidelity.py"))
    assert spec_33 is not None and spec_33.loader is not None
    aud33 = importlib.util.module_from_spec(spec_33)
    spec_33.loader.exec_module(aud33)

    spec_30 = importlib.util.spec_from_file_location("ev30_audit_test", str(PROJECT_ROOT / "scripts" / "30_eval_v6_blind_benchmark.py"))
    assert spec_30 is not None and spec_30.loader is not None
    ev30 = importlib.util.module_from_spec(spec_30)
    spec_30.loader.exec_module(ev30)

    # 1. Independent peer-review prompt strictly differs from fact_guard prompts & fails closed on bad/contradictory JSON
    ind_sha = aud33._sha256_text(aud33.INDEPENDENT_PEER_REVIEW_PROMPT)
    assert ind_sha != aud33._sha256_text(aud33.FACT_CRITIC_SYSTEM_PROMPT)
    assert ind_sha != aud33._sha256_text(aud33.STRICT_HIGH_RISK_FACT_PROMPT)

    class _FakeReasoner:
        def __init__(self, reply: str) -> None:
            self.reply = reply

        def chat(self, **_kw) -> str:
            return self.reply

    # Clean JSON passes
    r_ok = aud33.audit_candidate_independent(
        "实验提升10%，且无显著过拟合。",
        "实证结果显示增幅达10%，未出现显著过拟合。",
        ds_client=_FakeReasoner('{"number_entity_intact": true, "logic_polarity_intact": true, "terminology_intact": true, "academic_fluency_ok": true, "issue": "OK"}'),
    )
    assert r_ok.audited and r_ok.factual_ok and r_ok.fully_clean

    # Contradictory issue with all-true booleans fails closed!
    r_contra = aud33.audit_candidate_independent(
        "实验提升10%，且无显著过拟合。",
        "实证结果显示增幅达10%，未出现显著过拟合。",
        ds_client=_FakeReasoner('{"number_entity_intact": true, "logic_polarity_intact": true, "terminology_intact": true, "academic_fluency_ok": true, "issue": "主语错位"}'),
    )
    assert r_contra.audited and (not r_contra.factual_ok) and (not r_contra.fully_clean)

    # Non-bool string "true" fails closed!
    r_bad = aud33.audit_candidate_independent(
        "实验提升10%，且无显著过拟合。",
        "实证结果显示增幅达10%，未出现显著过拟合。",
        ds_client=_FakeReasoner('{"number_entity_intact": "true", "logic_polarity_intact": true, "terminology_intact": true, "academic_fluency_ok": true, "issue": "OK"}'),
    )
    assert (not r_bad.audited) and (not r_bad.factual_ok)

    # 2. Anti-circularity Gate 8: when require_independent_auditor=True, same_critic JSON is REJECTED!
    fa_same = {
        "schema_version": "fact_audit_v1",
        "provenance": {"auditor_mode": "same_critic", "model": "deepseek-chat", "independent_auditor": False},
        "arms": {
            "v5": {"rewritten_total": 80, "audited": 80, "unaudited_count": 0, "factual_ok_count": 80, "factual_ok_rate": 1.0, "fully_clean_count": 80, "fully_clean_rate": 1.0},
            "v64_ckpt50": {"rewritten_total": 89, "audited": 89, "unaudited_count": 0, "factual_ok_count": 89, "factual_ok_rate": 1.0, "fully_clean_count": 89, "fully_clean_rate": 1.0},
        },
    }
    ok_circ, reasons_circ, _ = ev30.verify_fact_audit_gate8(fa_same, cand_tag="v64_ckpt50", require_independent_auditor=True)
    assert ok_circ is False and "circular_same_critic_audit_rejected" in reasons_circ

    fa_ind = {
        **fa_same,
        "provenance": {"auditor_mode": "independent_reasoner", "model": "deepseek-reasoner", "independent_auditor": True},
    }
    ok_ind, reasons_ind, _ = ev30.verify_fact_audit_gate8(fa_ind, cand_tag="v64_ckpt50", require_independent_auditor=True)
    assert ok_ind is True and not reasons_ind

    # 3. Gate 1 exact 0.00% floor tie-break: passes only if cand_conf <= v5_conf; fails if cand_conf > v5_conf
    base_arm = {
        "zhuque_scored_papers": 9,
        "zhuque_zero_pct_papers": 9,
        "bge_mean": 0.96,
        "nli_contra_mean": 0.005,
        "rigid_pass_rate": 1.0,
        "typo_leaks_total": 0,
        "qualitative_audit": {"hallucinated_en_paras": 0, "spurious_cjk_space_paras": 0},
    }
    g_tie_win = ev30.evaluate_unified_promotion_gates(
        cand_tag="v64_ckpt50",
        arm_summary={
            "v5": {**base_arm, "zhuque_mean_pct": 0.0, "zhuque_mean_conf": 0.040},
            "v64_ckpt50": {**base_arm, "zhuque_mean_pct": 0.0, "zhuque_mean_conf": 0.025},
        },
        leak_overlaps=0,
        g7_ok=True,
        g8_ok=True,
    )
    assert g_tie_win["gate_1_zhuque_mean_lt_v5_and_lt_4_33"] is True and g_tie_win["verdict"] == "PROMOTE_ELIGIBLE"

    g_tie_lose = ev30.evaluate_unified_promotion_gates(
        cand_tag="v64_ckpt50",
        arm_summary={
            "v5": {**base_arm, "zhuque_mean_pct": 0.0, "zhuque_mean_conf": 0.020},
            "v64_ckpt50": {**base_arm, "zhuque_mean_pct": 0.0, "zhuque_mean_conf": 0.045},
        },
        leak_overlaps=0,
        g7_ok=True,
        g8_ok=True,
    )
    assert g_tie_lose["gate_1_zhuque_mean_lt_v5_and_lt_4_33"] is False and g_tie_lose["verdict"] == "HOLD_DEFAULT_V5"

    # 4. Fail-closed pack_github_release gate rejects missing, HOLD, or circular artifacts
    try:
        build_release_bundle(PROJECT_ROOT, out_dir=tmp_path / "dist_no_art", include_weights=True, promotion_artifact=None)
        assert False, "Expected fail-closed rejection without --promotion-artifact"
    except RuntimeError as exc:
        assert "promotion-artifact" in str(exc)

    hold_art = tmp_path / "hold.json"
    hold_art.write_text(json.dumps({"overall": {"verdict": "HOLD_DEFAULT_V5", "primary_candidate": "v64_ckpt50", "promotion_gates": {"all_passed": False, "failed_gates": ["gate_1"]}}}), encoding="utf-8")
    ok_h, r_h, _ = verify_promotion_artifact(hold_art, expected_candidate="v64_ckpt50")
    assert ok_h is False and any("verdict_not_promote_eligible" in x for x in r_h)

    circ_art = tmp_path / "circ.json"
    circ_art.write_text(
        json.dumps(
            {
                "overall": {
                    "verdict": "PROMOTE_ELIGIBLE",
                    "primary_candidate": "v64_ckpt50",
                    "with_fact_check": True,
                    "pipeline_code_sha256": "abc",
                    "promotion_gates": {"all_passed": True, "failed_gates": []},
                    "arms": {"v64_ckpt50": {"fact_fidelity_audit": {"independent_auditor": False}}},
                }
            }
        ),
        encoding="utf-8",
    )
    ok_c, r_c, _ = verify_promotion_artifact(circ_art, expected_candidate="v64_ckpt50", expected_pipeline_code_sha256="abc")
    assert ok_c is False and "non_independent_fact_audit_under_fact_check" in r_c

    good_art = tmp_path / "good.json"
    good_art.write_text(
        json.dumps(
            {
                "overall": {
                    "verdict": "PROMOTE_ELIGIBLE",
                    "primary_candidate": "v64_ckpt50",
                    "with_fact_check": True,
                    "pipeline_code_sha256": "abc",
                    "promotion_gates": {"all_passed": True, "failed_gates": []},
                    "arms": {"v64_ckpt50": {"fact_fidelity_audit": {"independent_auditor": True}}},
                }
            }
        ),
        encoding="utf-8",
    )
    ok_g, r_g, _ = verify_promotion_artifact(good_art, expected_candidate="v64_ckpt50", expected_pipeline_code_sha256="abc")
    assert ok_g is True and not r_g

    # 5. v6.5.0 deterministic word-stutter / broken-syntax hard gate & CoT-before-Verdict fact_guard parsing
    from src.auto_deaigc_engine import has_word_stutter_or_broken_syntax
    from src.fact_guard import FACT_CRITIC_SYSTEM_PROMPT, _parse_fact_json

    assert has_word_stutter_or_broken_syntax("该图神经系统系统具有良好表现。", source="该图神经网络具有良好表现。") is True
    assert has_word_stutter_or_broken_syntax("检测皮带上皮带撕裂现象。", source="检测传送带纵向撕裂现象。") is True
    assert has_word_stutter_or_broken_syntax("旨在将多维资源得到有机整合。", source="旨在整合多维资源。") is True
    assert has_word_stutter_or_broken_syntax("随着技术的兴起，为企业带来挑战。", source="技术兴起给企业带来挑战。") is True
    assert has_word_stutter_or_broken_syntax("在某一维度达到最大的后保持平稳。", source="在某一维度达到最大值后保持平稳。") is True
    assert has_word_stutter_or_broken_syntax("本文系统分析了一一对应关系下的模型稳定性。", source="本文分析了对应关系下的稳定性。") is False
    assert "diffs" in FACT_CRITIC_SYSTEM_PROMPT
    parsed_cot = _parse_fact_json('{"diffs":"无实质偏差","number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"issue":"OK"}')
    assert parsed_cot is not None and parsed_cot["number_binding_ok"] is True
    parsed_legacy = _parse_fact_json('{"number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"issue":"OK"}')
    assert parsed_legacy is not None and parsed_legacy["number_binding_ok"] is True


def test_v65_dataset_builder_and_version_inference() -> None:
    """Verify V6.5 clean dataset builder preserves placeholders, catches masked leaks cleanly, and infer_model_version parses v65."""
    import importlib.util
    import random
    import re

    rel_p = PROJECT_ROOT / "scripts" / "release_deaigc.py"
    spec_r = importlib.util.spec_from_file_location("rel_v65_ver_test", str(rel_p))
    assert spec_r is not None and spec_r.loader is not None
    rel_mod = importlib.util.module_from_spec(spec_r)
    spec_r.loader.exec_module(rel_mod)
    assert rel_mod.infer_model_version(Path("sinphony_qwen3_4b_v65_Q8_0.gguf"), "", "local") == "v6.5"
    assert rel_mod.infer_model_version(None, "checkpoints/dpo_qwen3_4b_v65/final_lora", "cascade") == "v6.5"

    b_p = PROJECT_ROOT / "scripts" / "34_build_v65_clean_sft_dpo.py"
    spec_b = importlib.util.spec_from_file_location("build_v65_test", str(b_p))
    assert spec_b is not None and spec_b.loader is not None
    bmod = importlib.util.module_from_spec(spec_b)
    spec_b.loader.exec_module(bmod)

    sample = (
        "在多模态融合任务中，基于⟦TERM_0⟧的特征交互机制有助于缓解长程依赖退化问题，并在⟦NUM_0⟧个基准数据集上表现出较为稳健的泛化能力。"
        "进一步实验表明，模型在部分复杂场景下仍受噪声干扰。结合⟦CITE_0⟧的分析框架，后续研究可围绕鲁棒正则化展开优化。"
    )
    assert bmod.count_sentences(sample) == 3
    assert bmod._has_masked_cjk_typography_leak(sample) is False
    assert bmod._has_masked_cjk_typography_leak(sample + ' "bad"') is True

    rng = random.Random(7)
    mut = bmod._synthesize_fidelity_defect(sample, rng, allow_stutter=True)
    assert mut is not None
    rej, sub = mut
    assert rej != sample
    assert sub in {"modality_overclaim", "scope_overclaim", "degree_exaggeration", "qualifier_drop", "broken_hybrid_syntax", "word_stutter"}
    ph_re = re.compile(r"⟦[^⟦⟧]+⟧")
    assert ph_re.findall(rej) == ph_re.findall(sample) == ["⟦TERM_0⟧", "⟦NUM_0⟧", "⟦CITE_0⟧"]


def test_github_issues_1_and_2_fixes(tmp_path: Path, monkeypatch) -> None:
    """Regression tests for GitHub Issues #1 and #2: PS 5.1 BOM/uv installer, cache-first HF loading, and live Phase 3 progress."""
    import os
    import time

    from app.sinphony_server import SinphonyApp
    from src.local_llm_backend import LocalV5Generator
    from src.runtime import is_hf_repo_cached, load_hf_with_cache_first

    # 1. Issue #2 + Issue #1 installer fixes in scripts/setup_windows_uv.ps1
    ps1_path = PROJECT_ROOT / "scripts" / "setup_windows_uv.ps1"
    raw = ps1_path.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf"), "setup_windows_uv.ps1 must have UTF-8 BOM for Windows PowerShell 5.1"
    ps1_text = raw.decode("utf-8-sig")
    assert '$ErrorActionPreference = "Continue"' in ps1_text
    assert "--index-strategy unsafe-best-match" in ps1_text
    assert "$LASTEXITCODE" in ps1_text

    # 2. Issue #1.1: cache-first HF loader never hits network when repo snapshot exists locally, and falls back to mirror when uncached
    fake_hub = tmp_path / "hf_hub"
    snap = fake_hub / "models--demo-org--cached-model" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}", encoding="utf-8")
    monkeypatch.setenv("HUGGINGFACE_HUB_CACHE", str(fake_hub))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)

    assert is_hf_repo_cached("demo-org/cached-model") is True
    assert is_hf_repo_cached("demo-org/uncached-model") is False

    seen_calls: list[tuple[str, bool, str | None]] = []

    def _cached_loader(name: str, local_files_only: bool = False):
        seen_calls.append((name, local_files_only, os.environ.get("HF_ENDPOINT")))
        assert local_files_only is True, "Cached repo must load via local_files_only=True without online calls"
        return f"loaded:{name}"

    res_cached, resolved_cached = load_hf_with_cache_first(_cached_loader, "demo-org/cached-model")
    assert res_cached == "loaded:demo-org/cached-model" and resolved_cached == "demo-org/cached-model"
    assert len(seen_calls) == 1 and seen_calls[0][1] is True

    # Uncached repo fails first online attempt, automatically flips to hf-mirror.com and succeeds
    online_calls: list[tuple[str, bool, str | None]] = []

    def _mirror_loader(name: str, local_files_only: bool = False):
        ep = os.environ.get("HF_ENDPOINT")
        online_calls.append((name, local_files_only, ep))
        if ep != "https://hf-mirror.com":
            raise OSError("WinError 10060 simulated timeout")
        return f"mirror:{name}"

    res_mirror, _ = load_hf_with_cache_first(_mirror_loader, "demo-org/uncached-model")
    assert res_mirror == "mirror:demo-org/uncached-model"
    assert len(online_calls) == 2
    assert online_calls[0][2] is None and online_calls[1][2] == "https://hf-mirror.com"

    # 3. Issue #1.5: live on_request_done callback preserves exact output slot ordering under out-of-order completion
    gen = LocalV5Generator(backend="llama_cpp", cfg={}, parallel_slots=2)
    gen._llama_post_json = lambda path, payload, timeout=15: {"tokens": [1, 2, 3]}  # type: ignore[method-assign]

    def _fake_complete(prompt_str: str, max_new: int, temp: float, top_p: float, rep_pen: float, seed=None) -> str:
        if "REQ0" in prompt_str:
            time.sleep(0.05)
            return f"out0_t{temp}"
        return f"out1_t{temp}"

    gen._llama_complete_once = _fake_complete  # type: ignore[method-assign]
    done_events: list[int] = []
    outs = gen.generate_raw_batch(
        [
            {"masked_src": "REQ0", "n_seq": 2, "temp": 0.65},
            {"masked_src": "REQ1", "n_seq": 1, "temp": 0.80},
        ],
        on_request_done=done_events.append,
    )
    assert outs == [["out0_t0.65", "out0_t0.65"], ["out1_t0.8"]]
    assert sorted(done_events) == [0, 1]
    assert done_events[0] == 1  # REQ1 completed first and fired callback live before REQ0 finished!

    # Web UI progress parser recognizes model-ready banner and live per-para counts
    st_ready, pct_ready = SinphonyApp._infer_progress(
        "  [Phase 3/4] Local V5 model ready (llama_cpp) — generating candidates for 12 paras...",
        "",
        48,
    )
    assert "权重就绪" in st_ready and pct_ready == 49
    st_p3, pct_p3 = SinphonyApp._infer_progress("  [Phase 3/4] Local V5 processed 3/12 paras", st_ready, pct_ready)
    assert "3/12" in st_p3 and pct_p3 > pct_ready

    # 4. v6.6.0 generic first-mention bilingual acronym-expansion guard + prompt /tokenize caching
    from src.fact_guard import check_acronym_integrity

    ok_exp, r_exp = check_acronym_integrity(
        "本研究引入主题模型（Latent Dirichlet Allocation，LDA）提取文本语义主题。",
        "本研究采用LDA主题模型提取文本语义主题。",
    )
    assert not ok_exp and "acronym_expansion_dropped:LDA" in r_exp
    ok_exp2, _ = check_acronym_integrity(
        "本研究引入主题模型（Latent Dirichlet Allocation，LDA）提取文本语义主题。",
        "本研究采用Latent Dirichlet Allocation（LDA）提取文本语义主题。",
    )
    assert ok_exp2

    tok_calls = 0

    def _counting_tok(path, payload, timeout=15):
        nonlocal tok_calls
        tok_calls += 1
        return {"tokens": [1, 2, 3]}

    gen._llama_post_json = _counting_tok  # type: ignore[method-assign]
    gen.generate_raw_batch(
        [
            {"masked_src": "SAME_PROMPT", "n_seq": 1, "temp": 0.62},
            {"masked_src": "SAME_PROMPT", "n_seq": 1, "temp": 0.78},
        ]
    )
    assert tok_calls == 1, f"Expected cached /tokenize call count 1, got {tok_calls}"

    # 5. V6.6 dataset builder watermark strip & bidirectional EN / CJK spacing gate
    import importlib.util

    b66_p = PROJECT_ROOT / "scripts" / "35_build_v66_expanded_datasets.py"
    spec_66 = importlib.util.spec_from_file_location("build_v66_test", str(b66_p))
    assert spec_66 is not None and spec_66.loader is not None
    b66 = importlib.util.module_from_spec(spec_66)
    spec_66.loader.exec_module(b66)

    cleaned_wm = b66.clean_journal_text("以往研究把Acta Psychologica Sinica重评作为单一策略研究, 并且结果稳健。")
    assert "Acta Psychologica" not in cleaned_wm and "，" in cleaned_wm
    from src.auto_deaigc_engine import clean_cjk_punc_spacing, find_hallucinated_english_tokens, has_spurious_cjk_punc_space

    assert clean_cjk_punc_spacing("样本占比⟦NUM_0⟧ ，显著高于对照组。") == "样本占比⟦NUM_0⟧，显著高于对照组。"
    assert not has_spurious_cjk_punc_space(clean_cjk_punc_spacing("样本占比⟦NUM_0⟧ ，显著高于对照组。"))
    assert find_hallucinated_english_tokens("本研究探讨互联网短视频商业模式。", "本研究探讨Internet short video商业模式。") == ["Internet", "short", "video"]


def test_v67_generic_syntax_statsig_and_two_stage_fact_guard() -> None:
    """Regression tests for v6.7.0 generic Chinese syntax gate, statistical significance preservation, and two-stage deep fact verification."""
    from src.auto_deaigc_engine import has_word_stutter_or_broken_syntax
    from src.fact_guard import (
        STRICT_HIGH_RISK_FACT_PROMPT,
        STRICT_SUBTLE_LOGIC_SYNTAX_PROMPT,
        audit_candidate_fidelity,
        check_polarity_preservation,
    )

    # 1. Generic Chinese academic grammar hard gates (never false-reject if present in source)
    assert has_word_stutter_or_broken_syntax("由于住房分化加剧，使社会分层更加明显。", "住房分化加剧了社会分层。") is True
    assert has_word_stutter_or_broken_syntax("样本覆盖超过80%以上的企业。", "样本覆盖超过80%的企业。") is True
    assert has_word_stutter_or_broken_syntax("模型将特征进行拼接后进行融合。", "模型对特征执行拼接与融合。") is True
    assert has_word_stutter_or_broken_syntax("该研究推动了该领域的被重视。", "该研究推动该领域受到广泛重视。") is True
    assert has_word_stutter_or_broken_syntax("实验组表现显著优于对照组，结果稳健。", "实验组显著优于对照组。") is False
    # Allowed if verbatim in source
    assert has_word_stutter_or_broken_syntax("样本覆盖超过80%以上的企业。", "样本覆盖超过80%以上的企业。") is False

    # 2. Positive statistical significance qualifier preservation
    ok_drop, r_drop = check_polarity_preservation("实验组均值显著低于对照组。", "实验组均值低于对照组。")
    assert ok_drop is False and "polarity_stat_sig_dropped" in r_drop
    ok_keep, _ = check_polarity_preservation("实验组均值显著低于对照组。", "实验组均值在统计学上显著偏低。")
    assert ok_keep is True
    ok_neg_safe, _ = check_polarity_preservation("实验组与对照组不显著高于基线。", "实验组与对照组并未高于基线。")
    assert ok_neg_safe is True

    # 3. Two-stage subtle-logic/syntax verification (opt-in, backward-compatible, fails closed)
    seen_sys: list[str] = []

    class _TwoStageClient:
        model = "deepseek-chat"

        def chat(self, messages, **_kwargs):
            sys_p = messages[0]["content"]
            seen_sys.append(sys_p)
            if sys_p == STRICT_HIGH_RISK_FACT_PROMPT:
                return '{"diffs":"无实质偏差","number_binding_ok":true,"polarity_logic_ok":true,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":false,"issue":"OK"}'
            if sys_p == STRICT_SUBTLE_LOGIC_SYNTAX_PROMPT:
                return '{"diffs":"能够改为已经","number_binding_ok":true,"polarity_logic_ok":false,"term_accuracy_ok":true,"severe_colloquial_or_broken":false,"distortion_detected":true,"issue":"情态由能够变为已经"}'
            return "{}"

    # Default two_stage_verify=False keeps single-pass backward compatibility
    r1 = audit_candidate_fidelity("该方法能够缓解延迟问题。", "该方法已经缓解延迟问题。", _TwoStageClient(), strict_high_risk=True)  # type: ignore[arg-type]
    assert r1.fully_clean is True and len(seen_sys) == 1

    # Opt-in two_stage_verify=True invokes Stage-2 subtle reviewer and catches modality drift
    seen_sys.clear()
    r2 = audit_candidate_fidelity(
        "该方法能够缓解延迟问题。",
        "该方法已经缓解延迟问题。",
        _TwoStageClient(),  # type: ignore[arg-type]
        strict_high_risk=True,
        two_stage_verify=True,
    )
    assert r2.fully_clean is False and r2.factual_ok is False and "情态" in r2.issue
    assert seen_sys == [STRICT_HIGH_RISK_FACT_PROMPT, STRICT_SUBTLE_LOGIC_SYNTAX_PROMPT]


def test_v671_bugfix_false_positives_backend_and_phase5b(tmp_path: Path, monkeypatch) -> None:
    """Regression tests for v6.7.1 bug fixes: CJK syntax/stat-sig false positives, Web backend check, transformers overlong counter & Phase 5b parity."""
    import inspect
    import importlib.util

    from app.sinphony_server import SinphonyApp
    from src.auto_deaigc_engine import has_word_stutter_or_broken_syntax
    from src.fact_guard import check_polarity_preservation
    from src.local_llm_backend import LocalV5Generator

    # 1. Valid academic Chinese terms MUST NOT be false-rejected by broken-syntax regexes
    assert has_word_stutter_or_broken_syntax("回归模型中的被解释变量为企业绩效。", "回归中，被解释变量为企业绩效。") is False
    assert has_word_stutter_or_broken_syntax("参与实验的被试均签署了知情同意书。", "所有实验被试均签署了知情同意书。") is False
    assert has_word_stutter_or_broken_syntax("面对外部冲击，企业的被动防御策略逐步显现。", "企业采取被动防御策略应对冲击。") is False
    assert has_word_stutter_or_broken_syntax("合同中的被告与原告达成和解。", "本案被告与原告达成和解。") is False
    assert has_word_stutter_or_broken_syntax("由于条件限制，使用线性模型进行拟合。", "因条件限制，采用线性模型拟合。") is False
    assert has_word_stutter_or_broken_syntax("由于成本较高，使用者难以接受。", "因成本较高，用户难以接受。") is False
    # True broken syntax MUST still be caught
    assert has_word_stutter_or_broken_syntax("该研究推动了该领域的被重视。", "该研究推动该领域受到广泛重视。") is True
    assert has_word_stutter_or_broken_syntax("该领域的被忽视导致结论偏误。", "该领域长期受到忽视导致结论偏误。") is True
    assert has_word_stutter_or_broken_syntax("由于样本过小，使得模型难以收敛。", "样本过小导致模型难以收敛。") is True

    # 2. Negated statistical-significance claims MUST NOT false-trigger polarity_stat_sig_dropped
    for neg_src, neg_cand in [
        ("实验结果表明，该方法未能显著提升模型准确率。", "实验结果表明，该方法对模型准确率的提升效果不明显。"),
        ("对比发现，两组样本并未显著降低误差。", "对比发现，两组样本的误差降幅有限。"),
        ("现有算法难以显著改善长尾分布下的召回率。", "现有算法对长尾分布召回率的改进效果有限。"),
        ("回归显示该变量不存在显著差异。", "回归显示该变量未表现出明显区别。"),
        ("该方法无法产生显著影响。", "该方法的作用十分有限。"),
    ]:
        ok_neg, r_neg = check_polarity_preservation(neg_src, neg_cand)
        assert ok_neg is True and not r_neg, f"Unexpected false positive on {neg_src!r}: {r_neg}"
    # Positive claims (including 不仅/未标注 context) MUST still trigger when 显著 is dropped
    for pos_src, pos_cand in [
        ("该方法不仅显著提升了精度，还降低了成本。", "该方法不仅提升了精度，还降低了成本。"),
        ("模型在未标注数据上显著提升准确率。", "模型在未标注数据上提升了准确率。"),
    ]:
        ok_pos, r_pos = check_polarity_preservation(pos_src, pos_cand)
        assert ok_pos is False and "polarity_stat_sig_dropped" in r_pos

    # 3. LocalV5Generator._generate_batch_transformers increments skipped_overlong_count
    class _DummyEnc(dict):
        def to(self, _dev):
            return self

    class _DummyShape:
        def __init__(self, n: int):
            self.shape = (1, n)

    class _DummyTok:
        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
            return "prompt"

        def __call__(self, prompt_str, return_tensors="pt", truncation=False):
            return _DummyEnc(input_ids=_DummyShape(9999))

    gen = LocalV5Generator(backend="transformers", max_prompt_tokens=128)
    gen._tokenizer = _DummyTok()
    done_ids: list[int] = []
    out_batch = gen._generate_batch_transformers([{"masked_src": "测试段落"}], on_request_done=done_ids.append)
    assert out_batch == [[]]
    assert gen.skipped_overlong_count == 1
    assert done_ids == [0]

    # 4. SinphonyApp.start_run rejects gguf-only without llama-server when lora is missing
    app = SinphonyApp(project_root=tmp_path, runs_dir=tmp_path / "runs", env_path=tmp_path / ".env", cache_dir=tmp_path / "cache")
    in_pdf = tmp_path / "sample.pdf"
    in_pdf.write_bytes(b"%PDF-1.4\n%%EOF\n")
    meta = app.create_upload("sample.pdf", in_pdf.read_bytes())
    monkeypatch.setattr(
        app,
        "get_model_status",
        lambda: {
            "proxy_ready": True,
            "lora_ready": False,
            "gguf_ready": True,
            "llama_server_ready": False,
        },
    )
    with pytest.raises(RuntimeError, match="llama-server|洗指纹权重"):
        app.start_run(meta["run_id"], engine="local", local_backend="auto")
    with pytest.raises(RuntimeError, match="llama_cpp"):
        app.start_run(meta["run_id"], engine="local", local_backend="llama_cpp")

    # 5. Phase 5b _select_safe_zhuque_updates exposes `mode` parameter and aligns with tiered NLI + CJK space + 2-stage verify
    rel_p = PROJECT_ROOT / "scripts" / "release_deaigc.py"
    spec = importlib.util.spec_from_file_location("rel_v671_test", str(rel_p))
    assert spec is not None and spec.loader is not None
    rel_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel_mod)
    sig = inspect.signature(rel_mod._select_safe_zhuque_updates)
    assert "mode" in sig.parameters
    src_fn = inspect.getsource(rel_mod._select_safe_zhuque_updates)
    assert "effective_nli_contra_max" in src_fn
    assert "has_spurious_cjk_punc_space" in src_fn
    assert "two_stage_verify" in src_fn



















