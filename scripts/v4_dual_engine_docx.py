"""V4 Dual-Engine Automated `.docx` De-AIGC Pipeline (Track 1 DeepSeek + Track 2 Local Qwen3-4B V3 + V4 VIP/Zhuque Dual Referee).

VRAM-safe 3-phase execution on RTX 5070 8GB (peak VRAM strictly < 4.5 GB):
- Phase 1: Scan all paragraphs + adjacent 2-paragraph windows with `V4 Dual-Aligned Proxy` (VIP + Zhuque) -> free GPU.
- Phase 2: Batch-generate Track 2 (`checkpoints/dpo_qwen3_4b_v3/final_lora`, 88.9% Zhuque pass rate) human-distribution
  candidates for every high-risk paragraph with `PlaceholderGuard` masking -> free GPU.
- Phase 3: Run Track 1 (DeepSeek API, VIP-calibrated authorial strategies + Track-2-anchored cascade polish) &
  jointly verify/rank ALL candidates with `LocalAuxiliaryVerifier` (`V4 Dual Proxy` + `100% Rigid Guard` +
  `BGE-large-zh` + `Erlangshen-NLI` + `Qwen2.5-0.5B PPL`), plus Round-2 diagnostic repair when needed.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_causal_lm_and_tokenizer, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import (
    BASE_SYSTEM_PROMPT,
    CandidateEval,
    HybridDeAigcEngine,
    LocalAuxiliaryVerifier,
    _build_diagnostic_feedback,
    _clean_llm_output,
    compute_hybrid_risk,
)
from src.deepseek_client import DeepSeekClient
from src.metrics import ProxyDetectorScorer, compute_burstiness, compute_cliche_stats, compute_copy_ratio
from src.placeholder_guard import check_rigid_tokens, protect_with_placeholders, restore_placeholders
from src.prompts import build_messages
from src.zhuque_client import ZhuqueClient

_OMML_TAG = "oMath"

VIP_SCHOLAR_PROMPT = (
    "改写策略【维普去解释性生成+一线作者剖析口吻】：维普检测器最容易把教科书式的平稳科普段落判为“解释性生成”。\n"
    "请模仿理工/人文一线研究者亲笔撰写论文剖析时的语感：直接切入核心症结或机制张力（可用简短判断句开篇，如“难点在于……”“之所以……症结在于……”），"
    "大幅打乱原句语序与总分总框架，刻意穿插 10-16 字短断句与 35-50 字深度推导句，杜绝“值得注意的是/此外/与此同时/不仅如此/从而显著提升”等模板词，"
    "严格逐字保留全部 ⟦...⟧ 占位符与核心事实。"
)

VIP_CONCISE_REBUILD_PROMPT = (
    "改写策略【去套话实证重构】：彻底打破原文句间平铺和对称排比，压缩虚泛修饰词，改用具体技术/研究主体作主语并用直白动词推进论证，"
    "不依赖书面连接词强行粘合句子；同时保持严谨学术规范，严格逐字保留全部 ⟦...⟧ 占位符。"
)


def _has_omml_or_drawing(paragraph: Any) -> bool:
    for elem in paragraph._p.iter():
        tag = elem.tag.split("}")[-1] if "}" in elem.tag else elem.tag
        if tag in (_OMML_TAG, "oMathPara", "drawing", "pict"):
            return True
    return False


def _is_heading_or_nonbody(paragraph: Any, min_chars: int = 55) -> bool:
    txt = (paragraph.text or "").strip()
    if len(txt) < min_chars:
        return True
    style_name = (paragraph.style.name if paragraph.style else "") or ""
    if "Heading" in style_name or "Title" in style_name or "Caption" in style_name:
        return True
    if txt.startswith(("参考文献", "致谢", "摘要：", "关键词：")) and len(txt) < 80:
        return True
    if txt.startswith("[") and "]" in txt[:6]:
        return True
    return False


def _replace_paragraph_preserving_style(paragraph: Any, new_text: str) -> None:
    if not paragraph.runs:
        paragraph.text = new_text
        return
    paragraph.runs[0].text = new_text
    for r in paragraph.runs[1:]:
        r.text = ""


def batch_generate_local_track2(
    targets: list[tuple[int, str]],
    lora_dir: Path,
    cfg: dict[str, Any],
    terms: list[str],
    temps: tuple[float, ...] = (0.72, 0.88),
) -> dict[int, list[tuple[str, int, str]]]:
    """Phase 2: Generate human-distribution candidates using Track 2 local Qwen3-4B V3 DPO LoRA."""
    import torch
    from peft import PeftModel

    out_map: dict[int, list[tuple[str, int, str]]] = {idx: [] for idx, _ in targets}
    if not targets:
        return out_map

    print(f"[Phase 2/3] Loading Track 2 Local Qwen3-4B V3 DPO ({lora_dir}) for {len(targets)} high-risk paras...", flush=True)
    base_model, tokenizer, _, _ = load_causal_lm_and_tokenizer(
        model_name=cfg["models"]["base_model"],
        max_seq_length=1536,
        load_in_4bit=True,
        backend="hf",
        for_training=False,
        fallback_model=cfg["models"].get("fallback_base_model"),
    )
    model = PeftModel.from_pretrained(base_model, str(lora_dir))
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with torch.no_grad():
        for step, (body_idx, src) in enumerate(targets, start=1):
            masked_src, mapping = protect_with_placeholders(src, terms=terms)
            msgs = build_messages(masked_src, target_para=None, context="", use_placeholders=True)
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tokenizer(prompt_str, return_tensors="pt").to(device)
            max_new = min(560, max(180, int(len(masked_src) * 1.55)))

            # Generate all candidates in a single batched pass when multiple temps requested (2x faster on 8GB GPU)
            if len(temps) >= 2:
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=float(statistics.mean(temps)),
                    top_p=0.92,
                    repetition_penalty=1.08,
                    num_return_sequences=len(temps),
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                )
                for c_idx in range(gen.shape[0]):
                    new_toks = gen[c_idx][enc["input_ids"].shape[1] :]
                    raw_out = _clean_llm_output(tokenizer.decode(new_toks, skip_special_tokens=True))
                    restored, _ = restore_placeholders(raw_out, mapping)
                    if len(restored) >= 25:
                        out_map[body_idx].append((f"track2_local_v3_s{c_idx+1}", 1, restored))
            else:
                for t_val in temps:
                    gen = model.generate(
                        **enc,
                        max_new_tokens=max_new,
                        do_sample=True,
                        temperature=t_val,
                        top_p=0.90,
                        repetition_penalty=1.08,
                        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    )
                    new_toks = gen[0][enc["input_ids"].shape[1] :]
                    raw_out = _clean_llm_output(tokenizer.decode(new_toks, skip_special_tokens=True))
                    restored, _ = restore_placeholders(raw_out, mapping)
                    if len(restored) >= 25:
                        out_map[body_idx].append((f"track2_local_v3_t{int(t_val*100)}", 1, restored))

            if step % 10 == 0 or step == len(targets):
                print(f"  [Phase 2/3] Track 2 generated {step}/{len(targets)} paras ({len(temps)} cands each)", flush=True)

    del model, base_model
    free_gpu_memory()
    return out_map


def run_dual_engine_on_texts(
    texts: list[str],
    proxy_dir: Path,
    track2_lora: Path,
    cfg: dict[str, Any],
    terms: list[str],
    skip_threshold: float = 0.25,
    target_prob: float = 0.22,
    max_rounds: int = 2,
    force_all: bool = False,
    budget_tokens: int = 800_000,
    track2_temps: tuple[float, ...] = (0.72, 0.88),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run full 3-phase Dual-Engine (Track 2 Local Qwen3-4B V3 + Track 1 DeepSeek + V4 Dual Referee)."""
    t0 = time.perf_counter()

    # Phase 1: Scan with V4 Dual Proxy (single paras + adjacent 2-para windows)
    print(f"[Phase 1/3] Scanning {len(texts)} paragraphs + 2-para windows with V4 Dual Proxy ({proxy_dir.name})...", flush=True)
    scan_proxy = ProxyDetectorScorer(str(proxy_dir))
    orig_probs = scan_proxy.predict_ai_probs(texts)
    orig_win_texts = [texts[i] + "\n" + texts[i + 1] for i in range(len(texts) - 1)]
    orig_win_probs = scan_proxy.predict_ai_probs(orig_win_texts) if orig_win_texts else []
    del scan_proxy
    free_gpu_memory()

    # Identify targets: high single-para risk OR involved in a very high 2-para window (>= 0.65)
    target_mask = [False] * len(texts)
    for i, p in enumerate(orig_probs):
        if force_all or p >= skip_threshold:
            target_mask[i] = True
    for i, wp in enumerate(orig_win_probs):
        if wp >= 0.65:
            if orig_probs[i] >= 0.18:
                target_mask[i] = True
            if orig_probs[i + 1] >= 0.18:
                target_mask[i + 1] = True

    targets = [(i, texts[i]) for i in range(len(texts)) if target_mask[i]]
    print(
        f"[Phase 1/3] Scan complete: orig_mean={statistics.mean(orig_probs):.4f}, "
        f"2para_win_mean={(statistics.mean(orig_win_probs) if orig_win_probs else 0.0):.4f}, "
        f"targets={len(targets)}/{len(texts)}",
        flush=True,
    )

    # Phase 2: Batch-generate Track 2 local Qwen3-4B V3 DPO candidates
    local_cands_map = batch_generate_local_track2(targets, track2_lora, cfg, terms, temps=track2_temps)

    # Phase 3: Load LocalAuxiliaryVerifier (V4 Dual Proxy + BGE + NLI + PPL) + DeepSeek API
    print("[Phase 3/3] Loading V4 LocalAuxiliaryVerifier + DeepSeek API for joint ranking & diagnostic repair...", flush=True)
    verifier = LocalAuxiliaryVerifier(proxy_dir=proxy_dir, protected_terms=terms)
    ds_client = DeepSeekClient(model="deepseek-chat", max_tokens_budget=budget_tokens)

    def call_ds(masked_src: str, prev_ctx: str, strat_name: str, instr: str, temp: float, rnd: int) -> tuple[str, int, str]:
        ctx_block = f"【上文衔接参考（仅作语境，请勿改写上文）】\n{prev_ctx[-180:]}\n\n" if prev_ctx else ""
        prompt = f"{ctx_block}{instr}\n\n【待润色段落（严格逐字保留全部 ⟦...⟧ 占位符）】\n{masked_src}"
        raw = ds_client.chat(
            messages=[
                {"role": "system", "content": BASE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=temp,
            top_p=0.92,
            max_tokens=max(420, int(len(masked_src) * 2.4)),
        )
        return strat_name, rnd, _clean_llm_output(raw)

    results: list[dict[str, Any]] = []
    prev_out = ""
    for idx, src in enumerate(texts):
        orig_p = orig_probs[idx]
        orig_bu = compute_burstiness(src)
        orig_cl = compute_cliche_stats(src)
        orig_ppl = verifier.fluency.score_ppl_and_curvature([src])[0][0]
        orig_risk = compute_hybrid_risk(orig_p, orig_cl["cliche_per_100chars"], orig_bu["burstiness_cv"], orig_ppl)

        if not target_mask[idx]:
            results.append(
                {
                    "body_idx": idx,
                    "status": "skipped_green",
                    "source": src,
                    "output": src,
                    "orig_v4_prob": orig_p,
                    "final_v4_prob": orig_p,
                    "orig_risk": orig_risk,
                    "final_risk": orig_risk,
                    "selected_strategy": "keep_green",
                    "bge_sim": 1.0,
                    "nli_entail": 1.0,
                    "nli_contra": 0.0,
                    "copy_src": 1.0,
                    "rigid_ok": True,
                    "gate_passed": True,
                    "burstiness_cv": orig_bu["burstiness_cv"],
                    "ppl": orig_ppl,
                    "rounds_used": 0,
                }
            )
            prev_out = src
            continue

        masked_src, mapping = protect_with_placeholders(src, terms=terms)
        r1_cands: list[tuple[str, int, str]] = list(local_cands_map.get(idx, []))

        # Generate 2 VIP-calibrated DeepSeek candidates concurrently
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [
                pool.submit(call_ds, masked_src, prev_out, "track1_ds_vip_scholar", VIP_SCHOLAR_PROMPT, 0.84, 1),
                pool.submit(call_ds, masked_src, prev_out, "track1_ds_concise_rebuild", VIP_CONCISE_REBUILD_PROMPT, 0.90, 1),
            ]
            for fut in concurrent.futures.as_completed(futs):
                s_name, rnd, m_out = fut.result()
                restored, _ = restore_placeholders(m_out, mapping)
                r1_cands.append((s_name, rnd, restored))

        all_evals: list[CandidateEval] = verifier.evaluate_candidates(src, r1_cands)
        best, sel_mode = HybridDeAigcEngine._pick_best(all_evals)
        rounds_used = 1

        # Round 2: Cascade Repair (if Track 2 got super-low V4 prob but missed a rigid token, OR if best still >= target_prob)
        need_r2 = max_rounds >= 2 and (best is None or best.v35_prob >= target_prob or sel_mode != "gate_passed")
        if need_r2:
            rounds_used = 2
            # Check if a Track 2 candidate had very low V4 risk but failed rigid_ok -> Cascade Rigid Repair!
            t2_cands = [e for e in all_evals if e.strategy.startswith("track2_")]
            best_t2 = min(t2_cands, key=lambda e: e.v35_prob) if t2_cands else None
            ref_cand = best if best is not None else min(all_evals, key=lambda e: e.composite_risk)
            diag_msg = _build_diagnostic_feedback(ref_cand)

            r2_specs: list[tuple[str, str, float]] = [
                (
                    "r2_diag_vip_deep",
                    f"【维普+朱雀双对齐定向精修】\n上轮诊断问题：{diag_msg}\n"
                    "请彻底消除“解释性生成”的教科书腔与均匀句长，站在论文作者亲笔论证视角重写本段，严格逐字保留全部 ⟦...⟧ 占位符。",
                    0.92,
                )
            ]
            if best_t2 is not None and (not best_t2.rigid_ok or not best_t2.gate_passed) and best_t2.v35_prob < 0.35:
                # Cascade Hybrid: keep Track 2's human-like wording while restoring exact rigid placeholders!
                r2_specs.append(
                    (
                        "r2_cascade_t2_repair",
                        f"【级联保真修复】下面是一段已经消除AI味的初稿，但它遗漏了部分刚性占位符或有轻微表述偏差。\n"
                        f"初稿参考：{best_t2.text}\n"
                        f"请你尽可能保留该初稿质朴自然的人类学术语感与短句节奏，仅修复缺失/错位的 ⟦...⟧ 占位符并对齐原段事实。",
                        0.65,
                    )
                )
            else:
                r2_specs.append(
                    (
                        "r2_diag_author_voice",
                        f"【口语化实证学术重构】上轮问题：{diag_msg}\n"
                        "请彻底打散原句边界，用简短精炼的判断句与具体机制推导交替行文，严禁套话与排比，严格保留全部 ⟦...⟧ 占位符。",
                        0.96,
                    )
                )

            r2_raw: list[tuple[str, int, str]] = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                futs = [pool.submit(call_ds, masked_src, prev_out, n, ins, tp, 2) for n, ins, tp in r2_specs]
                for fut in concurrent.futures.as_completed(futs):
                    s_name, rnd, m_out = fut.result()
                    restored, _ = restore_placeholders(m_out, mapping)
                    r2_raw.append((s_name, rnd, restored))

            all_evals.extend(verifier.evaluate_candidates(src, r2_raw))
            best, sel_mode = HybridDeAigcEngine._pick_best(all_evals)

        # Strict improvement acceptance with 100% rigid protection
        if best is not None and best.rigid_ok and (
            best.v35_prob < orig_p or (best.v35_prob <= orig_p + 0.02 and best.composite_risk < orig_risk)
        ):
            rec = {
                "body_idx": idx,
                "status": sel_mode,
                "source": src,
                "output": best.text,
                "orig_v4_prob": orig_p,
                "final_v4_prob": best.v35_prob,
                "orig_risk": orig_risk,
                "final_risk": best.composite_risk,
                "selected_strategy": best.strategy,
                "bge_sim": best.bge_sim,
                "nli_entail": best.nli_entail,
                "nli_contra": best.nli_contra,
                "copy_src": best.copy_src,
                "rigid_ok": best.rigid_ok,
                "gate_passed": best.gate_passed,
                "burstiness_cv": best.burstiness_cv,
                "ppl": best.ppl,
                "rounds_used": rounds_used,
            }
        else:
            rec = {
                "body_idx": idx,
                "status": "kept_original_safer",
                "source": src,
                "output": src,
                "orig_v4_prob": orig_p,
                "final_v4_prob": orig_p,
                "orig_risk": orig_risk,
                "final_risk": orig_risk,
                "selected_strategy": "keep_original",
                "bge_sim": 1.0,
                "nli_entail": 1.0,
                "nli_contra": 0.0,
                "copy_src": 1.0,
                "rigid_ok": True,
                "gate_passed": True,
                "burstiness_cv": orig_bu["burstiness_cv"],
                "ppl": orig_ppl,
                "rounds_used": rounds_used,
            }
        results.append(rec)
        prev_out = rec["output"]
        print(
            f"  [{idx+1:02d}/{len(texts):02d}] {rec['status']:18s} | V4: {rec['orig_v4_prob']:.3f} -> {rec['final_v4_prob']:.3f} | "
            f"BGE={rec['bge_sim']:.3f} | NLI_con={rec['nli_contra']:.3f} | CV={rec['burstiness_cv']:.2f} | win={rec['selected_strategy']}",
            flush=True,
        )

    # Final 2-para window score
    new_texts = [r["output"] for r in results]
    new_win_texts = [new_texts[i] + "\n" + new_texts[i + 1] for i in range(len(new_texts) - 1)]
    new_win_probs = verifier.score_proxy(new_win_texts) if new_win_texts else []

    del verifier
    free_gpu_memory()

    n = max(len(results), 1)
    win_counter = Counter(r["selected_strategy"] for r in results)
    summary = {
        "n_paras": len(results),
        "rewritten_count": sum(r["output"] != r["source"] for r in results),
        "skipped_green_count": sum(r["status"] == "skipped_green" for r in results),
        "rigid_ok_rate": round(sum(r["rigid_ok"] for r in results) / n, 4),
        "gate_passed_rate": round(sum(r["gate_passed"] for r in results) / n, 4),
        "orig_v4_mean": round(statistics.mean(r["orig_v4_prob"] for r in results), 4),
        "final_v4_mean": round(statistics.mean(r["final_v4_prob"] for r in results), 4),
        "orig_v4_pass_rate": round(sum(r["orig_v4_prob"] < 0.5 for r in results) / n, 4),
        "final_v4_pass_rate": round(sum(r["final_v4_prob"] < 0.5 for r in results) / n, 4),
        "orig_2para_win_mean": round(statistics.mean(orig_win_probs), 4) if orig_win_probs else 0.0,
        "final_2para_win_mean": round(statistics.mean(new_win_probs), 4) if new_win_probs else 0.0,
        "mean_bge_sim": round(statistics.mean(r["bge_sim"] for r in results), 4),
        "mean_nli_contra": round(statistics.mean(r["nli_contra"] for r in results), 4),
        "mean_burstiness_cv": round(statistics.mean(r["burstiness_cv"] for r in results), 4),
        "mean_ppl": round(statistics.mean(r["ppl"] for r in results), 1),
        "winner_breakdown": dict(win_counter),
        "deepseek_usage": ds_client.usage_summary(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    return results, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="V4 Dual-Engine .docx De-AIGC Pipeline")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--report-prefix", type=str, default="")
    parser.add_argument("--proxy-dir", type=str, default="checkpoints/vip_proxy_qwen05b_v4_dual/best")
    parser.add_argument("--track2-lora", type=str, default="checkpoints/dpo_qwen3_4b_v3/final_lora")
    parser.add_argument("--skip-threshold", type=float, default=0.25)
    parser.add_argument("--target-prob", type=float, default=0.20)
    parser.add_argument("--max-rounds", type=int, default=2)
    parser.add_argument("--track2-temps", type=str, default="0.76", help="Comma-separated Track 2 sampling temperatures")
    parser.add_argument("--force-all", action="store_true")
    parser.add_argument("--zhuque-audit", action="store_true", help="Also score final output with Tencent Zhuque API")
    parser.add_argument("--zhuque-budget", type=int, default=25_000)
    args = parser.parse_args()

    from docx import Document

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rep_prefix = Path(args.report_prefix) if args.report_prefix else out_path.with_suffix("")
    t2_temps = tuple(float(x.strip()) for x in args.track2_temps.split(",") if x.strip())

    cfg = load_config()
    terms = cfg.get("protected_terms", [])

    doc = Document(str(in_path))
    target_doc_indices: list[int] = []
    body_texts: list[str] = []
    for i, p in enumerate(doc.paragraphs):
        if _has_omml_or_drawing(p) or _is_heading_or_nonbody(p):
            continue
        target_doc_indices.append(i)
        body_texts.append(p.text.strip())

    results, summary = run_dual_engine_on_texts(
        texts=body_texts,
        proxy_dir=PROJECT_ROOT / args.proxy_dir,
        track2_lora=PROJECT_ROOT / args.track2_lora,
        cfg=cfg,
        terms=terms,
        skip_threshold=args.skip_threshold,
        target_prob=args.target_prob,
        max_rounds=args.max_rounds,
        force_all=args.force_all,
        track2_temps=t2_temps,
    )

    for p_idx, rec in zip(target_doc_indices, results):
        rec["doc_para_idx"] = p_idx
        out_txt = rec["output"]
        # Preserve leading "摘要：" / "摘 要：" label if original had it and rewrite omitted it
        for prefix in ("摘要：", "摘要:", "摘 要："):
            if rec["source"].startswith(prefix) and not out_txt.startswith(("摘要", "摘 要")):
                out_txt = prefix + out_txt
                rec["output"] = out_txt
                break
        if out_txt != rec["source"]:
            _replace_paragraph_preserving_style(doc.paragraphs[p_idx], out_txt)
    doc.save(str(out_path))

    # Optional real Tencent Zhuque before/after audit
    if args.zhuque_audit:
        print("[Zhuque Audit] Scoring before vs after on Tencent Zhuque API (4-worker concurrent)...", flush=True)
        zq = ZhuqueClient(max_tokens_budget=args.zhuque_budget, min_interval_sec=0.05)

        def score_list(arr: list[str]) -> tuple[list[float], list[int]]:
            confs, lbls = [0.0] * len(arr), [0] * len(arr)

            def _one(it: tuple[int, str]) -> tuple[int, float, int]:
                i, txt = it
                r = zq.classify(txt, is_merge=False)
                segs = r.get("segment_labels") or []
                l = int(max(segs, key=lambda s: float(s.get("conf", 0.0))).get("label", 0)) if segs else 0
                return i, float(r.get("softmax_confidence", 0.0)), l

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                for i, c, l in pool.map(_one, enumerate(arr)):
                    confs[i] = c
                    lbls[i] = l
            return confs, lbls

        b_confs, b_lbls = score_list([r["source"] for r in results])
        a_confs, a_lbls = score_list([r["output"] for r in results])
        n = max(len(results), 1)
        for r, bc, ac in zip(results, b_confs, a_confs):
            r["orig_zhuque"] = round(bc, 4)
            r["final_zhuque"] = round(ac, 4)
        summary["zhuque_audit"] = {
            "orig_mean": round(statistics.mean(b_confs), 4),
            "orig_median": round(statistics.median(b_confs), 4),
            "orig_pass_rate": round(sum(x < 0.5 for x in b_confs) / n, 4),
            "orig_ai_rate": round(sum(l == 1 for l in b_lbls) / n, 4),
            "final_mean": round(statistics.mean(a_confs), 4),
            "final_median": round(statistics.median(a_confs), 4),
            "final_pass_rate": round(sum(x < 0.5 for x in a_confs) / n, 4),
            "final_ai_rate": round(sum(l == 1 for l in a_lbls) / n, 4),
            "usage": zq.usage_summary(),
        }

    json_p = Path(str(rep_prefix) + "_qa.json")
    md_p = Path(str(rep_prefix) + "_qa.md")
    json_p.write_text(json.dumps({"summary": summary, "paragraphs": results}, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        f"# V4 双引擎合体降 AI 质检报告：`{in_path.name}`",
        "",
        "## 1. 全篇核心指标（Track 2 本地 Qwen3-4B V3 + Track 1 DeepSeek + V4 维普/朱雀双对齐裁判）",
        "",
        f"- 正文段数：`{summary['n_paras']}`（改写 `{summary['rewritten_count']}` 段，绿灯跳过 `{summary['skipped_green_count']}` 段）",
        f"- **V4 维普/朱雀双对齐单段风险均值**：`{summary['orig_v4_mean']:.4f}` → **`{summary['final_v4_mean']:.4f}`**（通过率 `{summary['orig_v4_pass_rate']:.1%}` → **`{summary['final_v4_pass_rate']:.1%}`**）",
        f"- **V4 相邻两段拼接窗口风险均值**：`{summary['orig_2para_win_mean']:.4f}` → **`{summary['final_2para_win_mean']:.4f}`**",
        f"- **四维保真硬门禁**：刚性保护 **`{summary['rigid_ok_rate']:.1%}`** | 综合门禁 `{summary['gate_passed_rate']:.1%}` | BGE 均值 `{summary['mean_bge_sim']:.4f}` | NLI 矛盾 `{summary['mean_nli_contra']:.4f}` | Burstiness `{summary['mean_burstiness_cv']:.3f}`",
        f"- **胜出策略分布**：`{json.dumps(summary['winner_breakdown'], ensure_ascii=False)}`",
    ]
    if "zhuque_audit" in summary:
        za = summary["zhuque_audit"]
        md.extend(
            [
                f"- **外部腾讯朱雀真值复核**：均值 `{za['orig_mean']:.4f}` → **`{za['final_mean']:.4f}`** | 中位数 `{za['orig_median']:.4f}` → **`{za['final_median']:.4f}`** | 通过率 `{za['orig_pass_rate']:.1%}` → **`{za['final_pass_rate']:.1%}`** | 明确 AI `{za['orig_ai_rate']:.1%}` → **`{za['final_ai_rate']:.1%}`**（本次新耗朱雀 `{za['usage']['session_billed_tokens']}` tokens）",
            ]
        )
    md.extend(
        [
            "",
            "## 2. 逐段质检明细",
            "",
            "| 段号 | 状态 | 胜出引擎/策略 | 原V4 | 改后V4 | 原朱雀 | 改后朱雀 | BGE | NLI矛盾 | 刚性 |",
            "|---:|---|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for r in results:
        oz = f"{r['orig_zhuque']:.3f}" if "orig_zhuque" in r else "-"
        fz = f"**{r['final_zhuque']:.3f}**" if "final_zhuque" in r else "-"
        md.append(
            f"| {r['body_idx']:02d} | {r['status']} | `{r['selected_strategy']}` | "
            f"{r['orig_v4_prob']:.3f} | **{r['final_v4_prob']:.3f}** | {oz} | {fz} | "
            f"{r['bge_sim']:.3f} | {r['nli_contra']:.3f} | {'PASS' if r['rigid_ok'] else 'FAIL'} |"
        )
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n[V4 Dual-Engine Summary]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
