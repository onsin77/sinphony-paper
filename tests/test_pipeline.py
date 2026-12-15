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
        specials = ["<|im_start|>assistant\n", "<|im_start|>", "<|im_end|>", "system", "user", "assistant"]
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

    # Restoring target restores clean rigid tokens
    restored, intact = restore_placeholders(m_tgt, mapping)
    assert intact
    assert check_rigid_tokens(src, restored, terms=cfg["protected_terms"]).passed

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

    # P1-4: resolve_best_adapter prefers V5 clean LoRA when present
    from scripts.infer_rewrite import resolve_best_adapter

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
    app = SinphonyApp(runs_dir=runs_dir, env_path=env_file)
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

        # 4. POST /api/upload accepts .docx and rejects disallowed extension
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

        ok_req = urllib.request.Request(
            f"{base}/api/upload",
            data=b"PK\x03\x04dummy-docx-bytes",
            headers={"Content-Type": "application/octet-stream", "X-Filename": urllib.parse.quote("测试论文.docx")},
            method="POST",
        )
        with urllib.request.urlopen(ok_req) as r:
            up = json.loads(r.read().decode("utf-8"))
            assert r.status == 201 and up["filename"] == "测试论文.docx"
            run_id = up["run_id"]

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









