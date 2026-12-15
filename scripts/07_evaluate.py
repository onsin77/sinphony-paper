"""Stage 4 Evaluation: Comprehensive 4-Dimension Benchmark across V1 & V2 Systems.

Evaluates ALL systems on the exact same fixed `data/benchmark_test.jsonl`:
1. AIGC Risk: Local VIP Proxy RoBERTa probability + pass rate (<0.5) + Fast-DetectGPT analytical curvature d(x)
              + cliché density + burstiness CV + composite risk
2. Copy Ratio: 13-gram overlap against `human_ref` & `source_para`
3. Factual & Semantic Fidelity: PlaceholderGuard rigid pass rate (zero loss + zero hallucination),
   BGE similarity vs source, Bidirectional NLI entailment & contradiction rates
4. Fluency: Qwen-0.5B Perplexity
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.metrics import (
    BgeSimilarityScorer,
    BidirectionalNliScorer,
    FluencyPerplexityScorer,
    ProxyDetectorScorer,
    compute_burstiness,
    compute_cliche_stats,
    compute_composite_ai_risk,
    compute_copy_ratio,
)
from src.placeholder_guard import check_rigid_tokens, protect_with_placeholders, restore_placeholders
from src.prompts import build_messages
from src.runtime import (
    free_gpu_memory,
    load_causal_lm_and_tokenizer,
    load_config,
    resolve_path,
)


def generate_adapter_outputs(
    items: list[dict[str, Any]],
    cfg: dict[str, Any],
    adapter_dir: str | None,
    base_model_override: str | None = None,
    fallback_model_override: str | None = None,
    use_placeholders: bool = False,
    backend: str = "auto",
    temperature: float = 0.6,
    best_of_n: int = 1,
) -> list[str]:
    import torch
    from peft import PeftModel

    model_id = base_model_override or cfg["models"]["base_model"]
    fb_id = fallback_model_override if fallback_model_override is not None else cfg["models"].get("fallback_base_model")

    model, tokenizer, used_backend, used_model = load_causal_lm_and_tokenizer(
        model_name=model_id,
        max_seq_length=int(cfg["training"]["sft"]["max_seq_length"]),
        load_in_4bit=True,
        backend=backend,
        for_training=False,
        fallback_model=fb_id,
    )
    if adapter_dir:
        ad_path = resolve_path(adapter_dir, PROJECT_ROOT)
        model = PeftModel.from_pretrained(model, str(ad_path), is_trainable=False)
        model.eval()
        print(f"[Eval] Generating with {ad_path} on {used_model} ({used_backend}), placeholders={use_placeholders}, best_of_n={best_of_n}")

    terms = cfg.get("protected_terms", [])
    tokenizer.padding_side = "left"
    batch_size = 2 if best_of_n == 1 else 1
    outputs: list[str] = []

    for st in range(0, len(items), batch_size):
        batch = items[st : st + batch_size]
        mappings: list[dict[str, str]] = []
        prompts: list[str] = []

        for it in batch:
            src = it["source_para"]
            work_src, mapping = protect_with_placeholders(src, terms=terms) if use_placeholders else (src, {})
            mappings.append(mapping)
            prompts.append(
                tokenizer.apply_chat_template(
                    build_messages(
                        source_para=work_src,
                        target_para=None,
                        context=it.get("context", ""),
                        use_placeholders=use_placeholders,
                    ),
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        p_len = enc["input_ids"].shape[1]

        gen_kwargs = dict(
            max_new_tokens=int(cfg["generation"]["max_new_tokens"]),
            do_sample=(temperature > 0 or best_of_n > 1),
            repetition_penalty=float(cfg["generation"]["repetition_penalty"]),
            num_return_sequences=best_of_n,
            pad_token_id=tokenizer.pad_token_id,
        )
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = max(temperature, 0.1)
            gen_kwargs["top_p"] = 0.92

        with torch.no_grad():
            gen_ids = model.generate(**enc, **gen_kwargs)

        for b_idx, (it, mapping) in enumerate(zip(batch, mappings)):
            chunk = gen_ids[b_idx * best_of_n : (b_idx + 1) * best_of_n]
            raw_cands = [tokenizer.decode(seq[p_len:], skip_special_tokens=True).strip() for seq in chunk]
            cands: list[str] = []
            for raw_c in raw_cands:
                if use_placeholders:
                    restored, intact = restore_placeholders(raw_c, mapping)
                    cands.append(restored if intact else raw_c)
                else:
                    cands.append(raw_c)

            chosen = cands[0]
            if best_of_n > 1:
                for c in cands:
                    if check_rigid_tokens(it["source_para"], c, terms=terms).passed:
                        chosen = c
                        break
            outputs.append(chosen)

        del enc, gen_ids
        free_gpu_memory()
        done = min(st + batch_size, len(items))
        if done % 8 == 0 or done == len(items):
            print(f"[Eval] Generated {done}/{len(items)}", flush=True)

    del model, tokenizer
    free_gpu_memory()
    return outputs


def _run_or_load_system(
    cache: dict[str, list[str]],
    cache_path: Path,
    sys_name: str,
    adapter_dir: str,
    base_model: str | None,
    fallback_model: str | None,
    use_ph: bool,
    best_of_n: int,
    n_expected: int,
    args: argparse.Namespace,
) -> list[str]:
    cached = cache.get(sys_name)
    if isinstance(cached, list) and len(cached) == n_expected:
        print(f"[Eval] Loaded cached generations for {sys_name} ({len(cached)} items)", flush=True)
        return cached

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--config",
        str(args.config),
        "--benchmark",
        str(args.benchmark),
        "--backend",
        str(args.backend),
        "--cache-file",
        str(cache_path),
        "--worker-sys-name",
        sys_name,
        "--worker-adapter",
        adapter_dir,
        "--worker-best-of-n",
        str(best_of_n),
    ]
    if base_model:
        cmd.extend(["--worker-base-model", base_model])
    if fallback_model:
        cmd.extend(["--worker-fallback-model", fallback_model])
    if use_ph:
        cmd.append("--worker-use-ph")
    subprocess.run(cmd, check=True)
    reloaded = json.loads(cache_path.read_text(encoding="utf-8"))
    cache[sys_name] = reloaded[sys_name]
    return cache[sys_name]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate V1 and V2 models on fixed benchmark_test.jsonl")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--benchmark", default="data/benchmark_test.jsonl")
    parser.add_argument("--baseline", default="data/baseline_outputs.jsonl")
    parser.add_argument("--v1-dpo-lora", default="checkpoints/dpo_qwen3b/final_lora")
    parser.add_argument("--v1-base-model", default="unsloth/Qwen2.5-3B-Instruct-bnb-4bit")
    parser.add_argument("--sft-lora", default="checkpoints/sft_qwen3_4b/final_lora")
    parser.add_argument("--dpo-lora", default="checkpoints/dpo_qwen3_4b/final_lora")
    parser.add_argument("--grpo-lora", default="checkpoints/grpo_qwen3_4b/final_lora")
    parser.add_argument("--proxy-dir", default="checkpoints/vip_proxy_roberta/best")
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--skip-ppl", action="store_true")
    parser.add_argument("--best-of-n", type=int, default=2)
    parser.add_argument("--cache-file", default="reports/eval_outputs_cache.json")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--worker-sys-name", default=None)
    parser.add_argument("--worker-adapter", default=None)
    parser.add_argument("--worker-base-model", default=None)
    parser.add_argument("--worker-fallback-model", default=None)
    parser.add_argument("--worker-use-ph", action="store_true")
    parser.add_argument("--worker-best-of-n", type=int, default=2)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    th = cfg["thresholds"]
    terms = cfg.get("protected_terms", [])
    use_ph = bool(cfg.get("use_placeholder_training", False))

    bench_path = resolve_path(args.benchmark, PROJECT_ROOT)
    base_path = resolve_path(args.baseline, PROJECT_ROOT)
    rep_dir = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT)
    rep_dir.mkdir(parents=True, exist_ok=True)
    cache_path = resolve_path(args.cache_file, PROJECT_ROOT)
    cache_path.parent.mkdir(parents=True, exist_ok=True)

    bench_items = [json.loads(line) for line in open(bench_path, "r", encoding="utf-8") if line.strip()]

    if args.worker_sys_name:
        outs = generate_adapter_outputs(
            bench_items,
            cfg,
            adapter_dir=args.worker_adapter,
            base_model_override=args.worker_base_model,
            fallback_model_override=args.worker_fallback_model,
            use_placeholders=args.worker_use_ph,
            backend=args.backend,
            best_of_n=args.worker_best_of_n,
        )
        cur_cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
        cur_cache[args.worker_sys_name] = outs
        cache_path.write_text(json.dumps(cur_cache, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    cache: dict[str, list[str]] = {}
    if not args.refresh_cache and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    elif args.refresh_cache and cache_path.exists():
        cache_path.unlink()

    sources = [it["source_para"] for it in bench_items]
    human_refs = [it.get("human_ref", "") for it in bench_items]

    systems: dict[str, list[str]] = {
        "Original_AI": sources,
    }

    if base_path.exists():
        base_rows = [json.loads(line) for line in open(base_path, "r", encoding="utf-8") if line.strip()]
        if len(base_rows) == len(bench_items):
            systems["Step0_Baseline"] = [r["baseline_output"] for r in base_rows]

    v1_dpo_dir = resolve_path(args.v1_dpo_lora, PROJECT_ROOT) if args.v1_dpo_lora else None
    if v1_dpo_dir and v1_dpo_dir.exists():
        systems["V1_DPO_Qwen2.5_3B(raw)"] = _run_or_load_system(
            cache,
            cache_path,
            "V1_DPO_Qwen2.5_3B(raw)",
            str(v1_dpo_dir),
            args.v1_base_model,
            "Qwen/Qwen2.5-3B-Instruct",
            False,
            1,
            len(bench_items),
            args,
        )

    sft_dir = resolve_path(args.sft_lora, PROJECT_ROOT)
    if sft_dir.exists():
        systems["V2_SFT_Qwen3_4B"] = _run_or_load_system(
            cache, cache_path, "V2_SFT_Qwen3_4B", str(sft_dir), None, None, use_ph, args.best_of_n, len(bench_items), args
        )

    dpo_dir = resolve_path(args.dpo_lora, PROJECT_ROOT)
    if dpo_dir.exists():
        systems["V2_DPO_Qwen3_4B"] = _run_or_load_system(
            cache, cache_path, "V2_DPO_Qwen3_4B", str(dpo_dir), None, None, use_ph, args.best_of_n, len(bench_items), args
        )

    grpo_dir = resolve_path(args.grpo_lora, PROJECT_ROOT)
    if grpo_dir.exists():
        systems["V2_GRPO_Qwen3_4B"] = _run_or_load_system(
            cache, cache_path, "V2_GRPO_Qwen3_4B", str(grpo_dir), None, None, use_ph, args.best_of_n, len(bench_items), args
        )

    all_texts: list[str] = []
    all_srcs: list[str] = []
    index_slices: dict[str, tuple[int, int]] = {}
    for sys_name, outs in systems.items():
        st = len(all_texts)
        all_texts.extend(outs)
        all_srcs.extend(sources)
        index_slices[sys_name] = (st, len(all_texts))

    # 1. Proxy AI probability
    proxy = ProxyDetectorScorer(str(resolve_path(args.proxy_dir, PROJECT_ROOT)))
    proxy_probs = proxy.predict_ai_probs(all_texts)
    del proxy
    free_gpu_memory()

    # 2. BGE semantic similarity vs source
    bge = BgeSimilarityScorer(cfg["models"]["embedding_model"])
    bge_vs_src = bge.similarity_batch(all_srcs, all_texts)
    del bge
    free_gpu_memory()

    # 3. Bidirectional NLI vs source
    nli = BidirectionalNliScorer(cfg["models"]["nli_model"])
    nli_res = nli.score_batch(
        all_srcs,
        all_texts,
        entail_min=float(th["nli_entailment_min"]),
        contra_max=float(th["nli_contradiction_max"]),
    )
    del nli
    free_gpu_memory()

    # 4. PPL + Fast-DetectGPT Analytical Curvature
    ppls: list[float] | None = None
    curvs: list[float] | None = None
    if not args.skip_ppl:
        ppl_scorer = FluencyPerplexityScorer(cfg["models"]["fluency_lm_model"])
        ppls, curvs = ppl_scorer.score_ppl_and_curvature(all_texts)
        del ppl_scorer
        free_gpu_memory()

    summary_table: dict[str, dict[str, Any]] = {}
    per_sample_records: list[dict[str, Any]] = []

    for sys_name, outs in systems.items():
        st, ed = index_slices[sys_name]
        s_probs = proxy_probs[st:ed]
        s_bge = bge_vs_src[st:ed]
        s_nli = nli_res[st:ed]
        s_ppls = ppls[st:ed] if ppls is not None else None
        s_curvs = curvs[st:ed] if curvs is not None else None

        rigid_pass = []
        hallucinated_any = []
        copy_vs_ref = []
        copy_vs_src = []
        cliches = []
        bursts = []
        comp_risks = []

        for idx, (src, href, out) in enumerate(zip(sources, human_refs, outs)):
            g = check_rigid_tokens(src, out, terms=terms, forbid_hallucinated=True)
            rigid_pass.append(1.0 if g.passed else 0.0)
            hallucinated_any.append(1.0 if g.hallucinated else 0.0)
            copy_vs_ref.append(compute_copy_ratio(out, [href]) if href else 0.0)
            copy_vs_src.append(compute_copy_ratio(out, [src]))
            cs = compute_cliche_stats(out)
            bs = compute_burstiness(out)
            cliches.append(cs["cliche_per_100chars"])
            bursts.append(bs["burstiness_cv"])
            curv_val = s_curvs[idx] if s_curvs is not None else None
            comp_risks.append(
                compute_composite_ai_risk(s_probs[idx], cs["cliche_per_100chars"], bs["burstiness_cv"], curvature_d=curv_val)
            )

        row_metrics = {
            "n": len(outs),
            "proxy_ai_prob_mean": round(float(np.mean(s_probs)), 4),
            "proxy_pass_rate(<0.5)": round(float(np.mean([1.0 if p < 0.5 else 0.0 for p in s_probs])), 4),
            "curvature_d_mean": round(float(np.mean(s_curvs)), 4) if s_curvs is not None else None,
            "composite_ai_risk": round(float(np.mean(comp_risks)), 4),
            "cliche_per_100chars": round(float(np.mean(cliches)), 4),
            "burstiness_cv": round(float(np.mean(bursts)), 4),
            "rigid_guard_pass_rate": round(float(np.mean(rigid_pass)), 4),
            "hallucination_rate": round(float(np.mean(hallucinated_any)), 4),
            "bge_sim_mean": round(float(np.mean(s_bge)), 4),
            "nli_pass_rate": round(float(np.mean([1.0 if r.passed else 0.0 for r in s_nli])), 4),
            "nli_contradiction_rate": round(float(np.mean([1.0 if r.max_contradiction > float(th["nli_contradiction_max"]) else 0.0 for r in s_nli])), 4),
            "copy_13gram_vs_human_ref": round(float(np.mean(copy_vs_ref)), 4),
            "copy_13gram_vs_source": round(float(np.mean(copy_vs_src)), 4),
            "ppl_mean": round(float(np.mean(s_ppls)), 2) if s_ppls is not None else None,
        }
        summary_table[sys_name] = row_metrics

    for idx, it in enumerate(bench_items):
        rec = {"id": it.get("id", f"bench_{idx}"), "source_para": sources[idx], "human_ref": human_refs[idx]}
        for sys_name, outs in systems.items():
            st, _ = index_slices[sys_name]
            k = st + idx
            rec[sys_name] = {
                "text": outs[idx],
                "proxy_ai_prob": proxy_probs[k],
                "curvature_d": curvs[k] if curvs is not None else None,
                "bge_sim": round(bge_vs_src[k], 4),
                "nli_entail": nli_res[k].bidirectional_entail,
                "nli_contra": nli_res[k].max_contradiction,
                "rigid_passed": check_rigid_tokens(sources[idx], outs[idx], terms=terms).passed,
            }
        per_sample_records.append(rec)

    metrics_out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "benchmark_file": str(bench_path),
        "best_of_n": args.best_of_n,
        "use_placeholders_v2": use_ph,
        "summary": summary_table,
    }
    (rep_dir / "pilot_metrics.json").write_text(json.dumps(metrics_out, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(rep_dir / "pilot_samples.jsonl", "w", encoding="utf-8") as f:
        for r in per_sample_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lines = [
        "# 固定测试集四维评测对比报告（V1 vs V2 全流程升级）",
        "",
        f"- 测试集样本数：{len(bench_items)}（`{bench_path.name}`）",
        f"- V2 推理模式：`best_of_n={args.best_of_n}`, `use_placeholders={use_ph}`",
        "",
        "| 系统 | 代理AI概率↓ | 代理通过率↑ | 曲率d(x)↓ | 综合风险分↓ | 模板词/百字↓ | 突发性CV↑ | 刚性校验率↑ | 幻觉率↓ | BGE↑ | 双向NLI↑ | 原文复制比↓ | 人工复制比↓ | PPL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sys_name, m in summary_table.items():
        ppl_s = f"{m['ppl_mean']}" if m["ppl_mean"] is not None else "N/A"
        curv_s = f"{m['curvature_d_mean']:.3f}" if m.get("curvature_d_mean") is not None else "N/A"
        lines.append(
            f"| {sys_name} | {m['proxy_ai_prob_mean']:.4f} | {m['proxy_pass_rate(<0.5)']:.1%} | {curv_s} | "
            f"{m['composite_ai_risk']:.4f} | {m['cliche_per_100chars']:.3f} | {m['burstiness_cv']:.3f} | "
            f"{m['rigid_guard_pass_rate']:.1%} | {m['hallucination_rate']:.1%} | {m['bge_sim_mean']:.4f} | {m['nli_pass_rate']:.1%} | "
            f"{m['copy_13gram_vs_source']:.1%} | {m['copy_13gram_vs_human_ref']:.1%} | {ppl_s} |"
        )
    md_text = "\n".join(lines) + "\n"
    (rep_dir / "pilot_evaluation_report.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
