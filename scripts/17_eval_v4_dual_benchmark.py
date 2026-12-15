"""Fast zero-cost fusion benchmark: Track 1 + Track 2 Dual-Engine Selector under V4 VIP/Zhuque Dual Referee.

Uses already-cached 36-item benchmark outputs (`Track2_V3_Local_Qwen3_4B_DPO` & `Track1_V3.5_Hybrid_AutoTool`)
and already-cached Tencent Zhuque scores (`reports/zhuque_cache.jsonl`) — spends 0 extra API tokens!
"""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import HybridDeAigcEngine, LocalAuxiliaryVerifier
from src.metrics import compute_burstiness, compute_copy_ratio, verify_factual_gate
from src.zhuque_client import ZhuqueClient


def main() -> None:
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    rep_dir = PROJECT_ROOT / "reports"

    bench_items = [
        json.loads(l) for l in open(PROJECT_ROOT / "data" / "benchmark_test.jsonl", "r", encoding="utf-8") if l.strip()
    ]
    eval_cache = json.loads((rep_dir / "eval_outputs_cache.json").read_text(encoding="utf-8"))
    t1_list = eval_cache["Track1_V3.5_Hybrid_AutoTool"]
    t2_list = eval_cache["Track2_V3_Local_Qwen3_4B_DPO"]

    verifier = LocalAuxiliaryVerifier(
        proxy_dir=PROJECT_ROOT / "checkpoints" / "vip_proxy_qwen05b_v4_dual" / "best",
        protected_terms=terms,
    )
    zq = ZhuqueClient(max_tokens_budget=1)

    fused_outputs: list[str] = []
    winners = Counter()
    for i, it in enumerate(bench_items):
        src = it["source_para"]
        cands = [("track2_local_v3", 1, t2_list[i]), ("track1_deepseek", 1, t1_list[i])]
        evals = verifier.evaluate_candidates(src, cands)
        best, _ = HybridDeAigcEngine._pick_best(evals)
        if best is not None and best.rigid_ok:
            fused_outputs.append(best.text)
            winners[best.strategy] += 1
        else:
            # Track 1 has 100% rigid_ok so it is always a safe anchor
            fused_outputs.append(t1_list[i])
            winners["track1_fallback"] += 1

    sources = [it["source_para"] for it in bench_items]
    v4_probs = verifier.score_proxy(fused_outputs)
    bge_sims = verifier.bge.similarity_batch(sources, fused_outputs)
    nli_res = verifier.nli.score_batch(sources, fused_outputs, entail_min=0.45, contra_max=0.25)
    ppls, _ = verifier.fluency.score_ppl_and_curvature(fused_outputs)
    zq_res = zq.classify_paragraphs(fused_outputs, is_merge=False)
    zq_confs = [float(r["softmax_confidence"]) for r in zq_res]
    zq_lbls = [int(r["label"]) for r in zq_res]
    assert zq.session_api_calls == 0

    rigid_ok = 0
    bursts, copies = [], []
    for i, (s, c) in enumerate(zip(sources, fused_outputs)):
        bu = compute_burstiness(c)
        cp = compute_copy_ratio(c, [s], n=13)
        _, _, g = verify_factual_gate(s, c, bge_sims[i], nli_res[i], copy_src_ratio=cp, ppl=ppls[i], terms=terms)
        rigid_ok += int(g.passed)
        bursts.append(bu["burstiness_cv"])
        copies.append(cp)

    n = len(fused_outputs)
    summary = {
        "system": "V4_DualEngine_Fused (Track2_Local + Track1_DeepSeek + V4_Dual_Referee)",
        "n": n,
        "winners": dict(winners),
        "zhuque_mean": round(statistics.mean(zq_confs), 4),
        "zhuque_pass_rate(<0.5)": round(sum(x < 0.5 for x in zq_confs) / n, 4),
        "zhuque_ai_rate(1)": round(sum(l == 1 for l in zq_lbls) / n, 4),
        "v4_dual_mean": round(statistics.mean(v4_probs), 4),
        "rigid_ok_rate": round(rigid_ok / n, 4),
        "bge_mean": round(statistics.mean(bge_sims), 4),
        "nli_contra_mean": round(statistics.mean(r.max_contradiction for r in nli_res), 4),
        "copy_src_13g": round(statistics.mean(copies), 3),
        "burstiness_cv": round(statistics.mean(bursts), 3),
    }
    (rep_dir / "v4_dual_benchmark_fused.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[V4 Dual-Engine Fused 36-Item Benchmark]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    del verifier
    free_gpu_memory()


if __name__ == "__main__":
    main()
