"""Comprehensive Head-to-Head Audit of Track 1 (Hybrid Auto Tool) & Track 2 (Local Qwen3-4B V3).

Evaluates with BOTH 4D academic fidelity gates AND real external Tencent Zhuque API:
1. User's real Transformer AI paper (`paper_merged_for_vip_upload.docx` -> `paper_merged_auto_deaigc_v35.docx`)
2. Fixed 36-item benchmark (`data/benchmark_test.jsonl`) across:
   - Original_AI
   - Human_Ref
   - V1_DPO_Qwen2.5_3B (cached)
   - V2_GRPO_Qwen3_4B (cached)
   - Track 2: Local Qwen3-4B V3 (SFT -> DPO from DeepSeek reverse-AI flywheel)
   - Track 1: Hybrid Automated Tool (DeepSeek API + Local V3.5-Qwen0.5B Verifier)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_causal_lm_and_tokenizer, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import HybridDeAigcEngine, LocalAuxiliaryVerifier
from src.deepseek_client import DeepSeekClient
from src.metrics import compute_burstiness, compute_cliche_stats, compute_copy_ratio, verify_factual_gate
from src.placeholder_guard import protect_with_placeholders, restore_placeholders
from src.prompts import build_messages
from src.zhuque_client import ZhuqueClient


def generate_local_v3_outputs(
    items: list[dict[str, Any]],
    lora_dir: Path,
    cfg: dict[str, Any],
    terms: list[str],
) -> list[str]:
    import torch
    from peft import PeftModel

    print(f"[Track2 Eval] Loading local Qwen3-4B V3 LoRA from {lora_dir}...", flush=True)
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

    outputs: list[str] = []
    with torch.no_grad():
        for idx, it in enumerate(items, start=1):
            src = it["source_para"]
            masked_src, mapping = protect_with_placeholders(src, terms=terms)
            msgs = build_messages(masked_src, target_para=None, context=it.get("context", ""), use_placeholders=True)
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tokenizer(prompt_str, return_tensors="pt").to(device)
            gen = model.generate(
                **enc,
                max_new_tokens=min(600, max(220, int(len(masked_src) * 1.6))),
                do_sample=True,
                temperature=0.72,
                top_p=0.90,
                repetition_penalty=1.08,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
            new_toks = gen[0][enc["input_ids"].shape[1] :]
            raw_out = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
            restored, _ = restore_placeholders(raw_out, mapping)
            outputs.append(restored if len(restored) >= 25 else src)
            if idx % 12 == 0 or idx == len(items):
                print(f"  [Track2 Eval] generated {idx}/{len(items)}", flush=True)

    del model, base_model
    free_gpu_memory()
    return outputs


def score_system_4d_and_zhuque(
    name: str,
    sources: list[str],
    candidates: list[str],
    verifier: LocalAuxiliaryVerifier,
    zq_client: ZhuqueClient,
    terms: list[str],
    zq_workers: int = 4,
) -> dict[str, Any]:
    import concurrent.futures

    v35_probs = verifier.score_proxy(candidates)
    bge_sims = verifier.bge.similarity_batch(sources, candidates)
    nli_res = verifier.nli.score_batch(sources, candidates, entail_min=0.45, contra_max=0.25)
    ppls, _ = verifier.fluency.score_ppl_and_curvature(candidates)

    def _score_one_zq(idx_text: tuple[int, str]) -> tuple[int, float, int]:
        idx, txt = idx_text
        resp = zq_client.classify(txt, is_merge=False)
        segs = resp.get("segment_labels") or []
        lbl = int(max(segs, key=lambda s: float(s.get("conf", 0.0))).get("label", 0)) if segs else 0
        return idx, float(resp.get("softmax_confidence", 0.0)), lbl

    zq_confs = [0.0] * len(candidates)
    zq_labels = [0] * len(candidates)
    with concurrent.futures.ThreadPoolExecutor(max_workers=zq_workers) as pool:
        for idx, conf, lbl in pool.map(_score_one_zq, enumerate(candidates)):
            zq_confs[idx] = conf
            zq_labels[idx] = lbl

    rigid_ok = 0
    gate_ok = 0
    bursts = []
    cliches = []
    copies = []
    for i, (s, c) in enumerate(zip(sources, candidates)):
        cl = compute_cliche_stats(c)
        bu = compute_burstiness(c)
        cp = compute_copy_ratio(c, [s], n=13)
        ok, _, guard = verify_factual_gate(
            source=s,
            candidate=c,
            bge_sim=bge_sims[i],
            nli_res=nli_res[i],
            copy_src_ratio=cp,
            ppl=ppls[i],
            bge_min=0.85,
            copy_src_max=0.65,
            terms=terms,
        )
        rigid_ok += int(guard.passed)
        gate_ok += int(ok)
        bursts.append(bu["burstiness_cv"])
        cliches.append(cl["cliche_per_100chars"])
        copies.append(cp)

    n = max(len(candidates), 1)
    return {
        "system": name,
        "n": len(candidates),
        "zhuque_mean": round(statistics.mean(zq_confs), 4),
        "zhuque_median": round(statistics.median(zq_confs), 4),
        "zhuque_pass_rate(<0.5)": round(sum(x < 0.5 for x in zq_confs) / n, 4),
        "zhuque_ai_rate(1)": round(sum(l == 1 for l in zq_labels) / n, 4),
        "v35_qwen_mean": round(statistics.mean(v35_probs), 4),
        "rigid_ok_rate": round(rigid_ok / n, 4),
        "bge_mean": round(statistics.mean(bge_sims), 4),
        "nli_contra_mean": round(statistics.mean(r.max_contradiction for r in nli_res), 4),
        "burstiness_cv": round(statistics.mean(bursts), 3),
        "cliche_per_100c": round(statistics.mean(cliches), 3),
        "copy_src_13g": round(statistics.mean(copies), 3),
        "ppl_mean": round(statistics.mean(ppls), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track 1 and Track 2 with 4D gates + Real Tencent Zhuque API")
    parser.add_argument("--zhuque-budget", type=int, default=55_000, help="Hard Zhuque token budget for final verification")
    parser.add_argument("--track2-lora", type=str, default="checkpoints/dpo_qwen3_4b_v3/final_lora")
    parser.add_argument("--skip-track2", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    rep_dir = PROJECT_ROOT / "reports"

    # Load benchmark items
    bench_items = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "benchmark_test.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    eval_cache_p = rep_dir / "eval_outputs_cache.json"
    eval_cache = json.loads(eval_cache_p.read_text(encoding="utf-8")) if eval_cache_p.exists() else {}

    # 1. Reuse cached Track 2 outputs if present (avoids 7-min regeneration)
    track2_lora = PROJECT_ROOT / args.track2_lora
    track2_outputs: list[str] | None = eval_cache.get("Track2_V3_Local_Qwen3_4B_DPO")
    if track2_outputs is None and (not args.skip_track2) and track2_lora.exists():
        track2_outputs = generate_local_v3_outputs(bench_items, track2_lora, cfg, terms)
        eval_cache["Track2_V3_Local_Qwen3_4B_DPO"] = track2_outputs
        eval_cache_p.write_text(json.dumps(eval_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. Load LocalAuxiliaryVerifier once (~3.1 GB VRAM) + DeepSeekClient + ZhuqueClient
    verifier = LocalAuxiliaryVerifier(protected_terms=terms)
    ds_client = DeepSeekClient(model="deepseek-chat", max_tokens_budget=600_000)
    zq_client = ZhuqueClient(max_tokens_budget=args.zhuque_budget, min_interval_sec=0.05)

    # 3. Reuse cached Track 1 outputs if present
    track1_outputs: list[str] | None = eval_cache.get("Track1_V3.5_Hybrid_AutoTool")
    if track1_outputs is None:
        engine = HybridDeAigcEngine(
            verifier=verifier, deepseek_client=ds_client, skip_threshold=0.0, target_prob=0.20, max_rounds=2
        )
        print("[Track1 Bench] Running HybridDeAigcEngine (DeepSeek + V3.5-Qwen0.5B Referee) on 36 benchmark items...", flush=True)
        track1_outputs = []
        for i, it in enumerate(bench_items, start=1):
            res = engine.rewrite_paragraph(it["source_para"], prev_context=it.get("context", ""), force_rewrite=True)
            track1_outputs.append(res["output"])
            if i % 9 == 0 or i == len(bench_items):
                print(f"  [Track1 Bench] {i}/{len(bench_items)} | ds_usage={ds_client.usage_summary()}", flush=True)
        eval_cache["Track1_V3.5_Hybrid_AutoTool"] = track1_outputs
        eval_cache_p.write_text(json.dumps(eval_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4. Evaluate Real User Paper (.docx) Before vs After with Zhuque!
    qa_json_p = rep_dir / "paper_merged_auto_deaigc_v35_qa.json"
    docx_before_after: list[dict[str, Any]] = []
    if qa_json_p.exists():
        qa_data = json.loads(qa_json_p.read_text(encoding="utf-8"))
        paras = qa_data["paragraphs"]
        src_list = [p["source"] for p in paras]
        out_list = [p["output"] for p in paras]
        print(f"[Docx Zhuque Audit] Scoring User_AI_Transformer Before vs After ({len(paras)} paras)...", flush=True)
        docx_before_after.append(
            score_system_4d_and_zhuque("User_AI_Transformer (改写前原稿)", src_list, src_list, verifier, zq_client, terms)
        )
        docx_before_after.append(
            score_system_4d_and_zhuque("User_AI_Transformer (Track1混合工具改写后)", src_list, out_list, verifier, zq_client, terms)
        )

    # 5. Evaluate All Benchmark Systems side-by-side
    sources = [it["source_para"] for it in bench_items]
    bench_systems: list[tuple[str, list[str]]] = [
        ("Bench_Original_AI", sources),
        ("Bench_Human_Ref", [it["human_ref"] for it in bench_items]),
        ("V1_Local_Qwen2.5_3B_DPO", eval_cache["V1_DPO_Qwen2.5_3B(raw)"]),
        ("V2_Local_Qwen3_4B_GRPO", eval_cache["V2_GRPO_Qwen3_4B"]),
    ]
    if track2_outputs is not None:
        bench_systems.append(("Track2_V3_Local_Qwen3_4B_DPO (新离线本地)", track2_outputs))
    bench_systems.append(("Track1_V3.5_AutoTool (DeepSeek+Qwen0.5B裁判)", track1_outputs))

    bench_rows = []
    for sys_name, cands in bench_systems:
        print(f"[Bench Audit] Scoring {sys_name}...", flush=True)
        bench_rows.append(score_system_4d_and_zhuque(sys_name, sources, cands, verifier, zq_client, terms))

    payload = {
        "user_docx_before_after": docx_before_after,
        "benchmark_comparison": bench_rows,
        "zhuque_session_usage": zq_client.usage_summary(),
        "deepseek_session_usage": ds_client.usage_summary(),
    }
    (rep_dir / "dual_track_final_audit.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 双轨协同（Track 1 混合自动工具 + Track 2 本地 Qwen3-4B V3）外部腾讯朱雀真值验收报告",
        "",
        f"- 本次外部验收实耗朱雀额度：`{zq_client.session_billed_tokens}` tokens（缓存命中 `{zq_client.session_cache_hits}` 次）；DeepSeek 本次实耗 `{ds_client.session_total_tokens}` tokens。",
        "",
    ]
    if docx_before_after:
        md.extend(
            [
                "## 1. 真实论文端到端验收：`paper_merged_for_vip_upload.docx`（41 段正文，保留排版）",
                "",
                "| 版本 | 腾讯朱雀均值↓ | 朱雀中位数↓ | 朱雀通过率(`<0.5`)↑ | 朱雀明确AI↓ | 本地V3.5均值↓ | 刚性保护↑ | BGE语义↑ | NLI矛盾↓ | Burstiness↑ |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in docx_before_after:
            md.append(
                f"| {r['system']} | **{r['zhuque_mean']:.4f}** | {r['zhuque_median']:.4f} | "
                f"**{r['zhuque_pass_rate(<0.5)']:.1%}** | {r['zhuque_ai_rate(1)']:.1%} | {r['v35_qwen_mean']:.4f} | "
                f"{r['rigid_ok_rate']:.1%} | {r['bge_mean']:.4f} | {r['nli_contra_mean']:.4f} | {r['burstiness_cv']:.3f} |"
            )

    md.extend(
        [
            "",
            "## 2. 固定 36 条学术基准集全代际横向对比（含外部腾讯朱雀真值）",
            "",
            "| 系统 | 腾讯朱雀均值↓ | 朱雀通过率(`<0.5`)↑ | 明确AI↓ | 本地V3.5↓ | 刚性保护↑ | BGE语义↑ | NLI矛盾↓ | 13-gram复制↓ | Burstiness↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in bench_rows:
        md.append(
            f"| {r['system']} | **{r['zhuque_mean']:.4f}** | **{r['zhuque_pass_rate(<0.5)']:.1%}** | "
            f"{r['zhuque_ai_rate(1)']:.1%} | {r['v35_qwen_mean']:.4f} | {r['rigid_ok_rate']:.1%} | "
            f"{r['bge_mean']:.4f} | {r['nli_contra_mean']:.4f} | {r['copy_src_13g']:.3f} | {r['burstiness_cv']:.3f} |"
        )

    md_text = "\n".join(md) + "\n"
    (rep_dir / "dual_track_final_audit.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text, flush=True)
    free_gpu_memory()


if __name__ == "__main__":
    main()
