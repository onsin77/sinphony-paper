"""Stage 2 of V6 Plan C: Multi-Style Reverse-AI Synthesis, Objective Fidelity Filtering & Multi-Source Hard-Negative DPO.

Crucial R-15 de-circularity guarantees:
1. ZERO V6 Proxy self-filtering: SFT targets are 100% authentic 2017-2023 published Chinese academic paragraphs
   (`data/v6/v6_train_human.jsonl`), filtered purely by objective fidelity gates (`PlaceholderGuard` with
   entity-number binding, `BGE`, bidirectional `NLI`, zero typography leak, zero run-on comma splice).
2. Strict zero-leakage enforcement: hard-asserts every train sample against `sealed_blind_para_hashes` and
   `sealed_val_para_hashes` from `data/v6/split_manifest.json`.
3. Three realistic AI source styles (`classic_ai`, `punchy_ai`, `overpolished_ai`) + three hard-negative DPO
   sources (`weak_surface_rewrite`, `raw_ai_draft`, and real flawed/weak candidates sampled from existing V5 GGUF).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment, free_gpu_memory, load_config

configure_environment(PROJECT_ROOT)

from src.auto_deaigc_engine import (
    has_cjk_typography_leak,
    has_runon_comma_splice,
    normalize_cjk_punctuation,
)
from src.deepseek_client import DeepSeekBudgetExceededError, DeepSeekClient
from src.local_llm_backend import LocalV5Generator, resolve_local_backend
from src.metrics import BgeSimilarityScorer, BidirectionalNliScorer, compute_copy_ratio
from src.placeholder_guard import (
    align_placeholders_pair,
    check_rigid_tokens,
    protect_with_placeholders,
    restore_placeholders,
)
from src.prompts import PLACEHOLDER_SYSTEM_PROMPT, build_messages, format_dpo_prompt

STYLE_PROMPTS: dict[str, str] = {
    "classic_ai": (
        "你是一名中文大模型学术写作助手。请将用户提供的学术论文原文改写为典型的大语言模型规整学术生成风格"
        "（结构对称、句长均匀、善用“值得注意的是/此外/与此同时/具体而言/从而/具有重要意义”等常见书面过渡与总分总表达）。\n"
        "硬性要求：\n"
        "1. 保持与原文完全一致的核心事实、实验数据归属、因果方向与论点，严禁编造或删减信息；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.22 倍之间。"
    ),
    "punchy_ai": (
        "你是一名顶尖前沿大模型课程论文写手。请将用户提供的学术论文原文改写为“零套话、硬核紧凑剖析风”的现代 AI 论文段落："
        "禁止使用“综上所述/值得注意的是/此外/不仅如此”等老套话，改用干脆利落的主题断言句开篇，"
        "随后紧凑平行地展开论据与数据，最后用一句凝练总结收尾。\n"
        "硬性要求：\n"
        "1. 忠实保留原文核心事实与主体数据对应关系，严禁编造或遗漏；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.22 倍之间。"
    ),
    "overpolished_ai": (
        "你是一名通用大模型学术润色工具。请对用户提供的学术原文进行全面“书面润色与规范化改写”，"
        "使其语态高度流畅工整、词汇抽象规范（多用“旨在/依托/围绕/呈现出/显著提升了/提供了重要支撑”等典型润色句式）。\n"
        "硬性要求：\n"
        "1. 严格忠实原文事实、限定条件与主体数据绑定，严禁增删论据；\n"
        "2. 必须逐字、逐个原样保留原文全部 ⟦...⟧ 占位符；\n"
        "3. 全程使用规范中文全角标点（，。：；），仅输出改写后的纯正文段落，长度在原文 0.85~1.22 倍之间。"
    ),
}

WEAK_SURFACE_PROMPT = (
    "你是一名普通文本改写助手。请对下面的段落仅做浅层同义词替换与轻微语序调整（保留原本流畅规整的 AI 书面行文节奏），"
    "严格保留全部 ⟦...⟧ 占位符与核心事实，使用规范中文全角标点，仅输出改写后的纯正文段落。"
)


def _norm_key(text: str) -> str:
    return re.sub(r"\s+", "", text or "").strip()


def _sha1_text(text: str) -> str:
    return hashlib.sha1(_norm_key(text).encode("utf-8")).hexdigest()


def _clean_out(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = re.sub(r"^(?:改写后[：:]|改写结果[：:]|输出[：:]|润色后[：:])\s*", "", s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    return normalize_cjk_punctuation(" ".join(lines)).strip()


def load_manifest() -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / "data" / "v6" / "split_manifest.json").read_text(encoding="utf-8"))


def run_synthesize(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    manifest = load_manifest()
    blind_hashes = set(manifest["sealed_blind_para_hashes"])
    val_hashes = set(manifest["sealed_val_para_hashes"])

    train_rows = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v6" / "v6_train_human.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]
    val_rows = [
        json.loads(l)
        for l in open(PROJECT_ROOT / "data" / "v6" / "v6_val_human.jsonl", "r", encoding="utf-8")
        if l.strip()
    ]

    # Hard zero-leakage check
    for r in train_rows:
        h = _sha1_text(r["text"])
        assert h not in blind_hashes and h not in val_hashes, f"Leakage detected in train: {r['id']}"
    for r in val_rows:
        h = _sha1_text(r["text"])
        assert h not in blind_hashes, f"Leakage detected in val: {r['id']}"

    # Build Plan C full-strength task list:
    # 1) ALL train chunks get 1 primary style (balanced 35% classic / 35% punchy / 30% overpolished)
    # 2) Up to target_train_tasks total by adding a SECOND distinct style on non-CS & richest CS chunks
    styles_cycle = (["classic_ai"] * 7) + (["punchy_ai"] * 7) + (["overpolished_ai"] * 6)
    rng.shuffle(train_rows)

    tasks: list[dict[str, Any]] = []
    primary_style_by_id: dict[str, str] = {}
    for idx, r in enumerate(train_rows):
        st = styles_cycle[idx % len(styles_cycle)]
        primary_style_by_id[r["id"]] = st
        tasks.append(
            {
                "task_id": f"{r['id']}__{st}",
                "split": "train",
                "id": r["id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "human_text": r["text"],
                "style": st,
                "make_weak": False,
            }
        )

    extra_needed = max(0, int(args.target_train_tasks) - len(tasks))
    if extra_needed > 0:
        # Prioritize non-CS disciplines first so finance/psychology/mgmt/data_mining get strong representation!
        non_cs = [r for r in train_rows if r["discipline"] not in ("ai_top_journal", "cs_app")]
        cs_rest = [r for r in train_rows if r["discipline"] in ("ai_top_journal", "cs_app") and 120 <= r["char_len"] <= 330]
        rng.shuffle(non_cs)
        rng.shuffle(cs_rest)
        extra_pool = (non_cs + cs_rest)[:extra_needed]
        alt_map = {
            "classic_ai": "punchy_ai",
            "punchy_ai": "overpolished_ai",
            "overpolished_ai": "classic_ai",
        }
        for r in extra_pool:
            st2 = alt_map[primary_style_by_id[r["id"]]]
            tasks.append(
                {
                    "task_id": f"{r['id']}__{st2}",
                    "split": "train",
                    "id": r["id"],
                    "doc_id": r["doc_id"],
                    "discipline": r["discipline"],
                    "human_text": r["text"],
                    "style": st2,
                    "make_weak": False,
                }
            )

    # Mark stratified ~500 train tasks for Weak Surface Rewrite (Hard Negative Source #2 for DPO)
    train_task_indices = list(range(len(tasks)))
    rng.shuffle(train_task_indices)
    for ti in train_task_indices[: min(int(args.weak_neg_count), len(train_task_indices))]:
        tasks[ti]["make_weak"] = True

    # Stratified validation tasks (~240 across all 6 val docs)
    val_by_disc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        val_by_disc[r["discipline"]].append(r)
    val_picked: list[dict[str, Any]] = []
    for disc, items in sorted(val_by_disc.items()):
        rng.shuffle(items)
        cap = 80 if disc == "ai_top_journal" else len(items)
        val_picked.extend(items[:cap])
    val_picked = val_picked[: int(args.val_tasks)]
    for idx, r in enumerate(val_picked):
        st = styles_cycle[idx % len(styles_cycle)]
        tasks.append(
            {
                "task_id": f"{r['id']}__{st}",
                "split": "val",
                "id": r["id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "human_text": r["text"],
                "style": st,
                "make_weak": False,
            }
        )

    out_path = PROJECT_ROOT / "data" / "v6" / "v6_synth_raw.jsonl"
    done_ids: set[str] = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rec = json.loads(line)
                    if rec.get("task_id"):
                        done_ids.add(rec["task_id"])
                except Exception:
                    continue

    pending = [t for t in tasks if t["task_id"] not in done_ids]
    print(
        f"[Stage 2A] Total tasks={len(tasks)} (already cached={len(done_ids)}, pending={len(pending)})",
        flush=True,
    )
    if not pending:
        print("[Stage 2A] All synthesis tasks already cached on disk.", flush=True)
        return

    ds = DeepSeekClient(model="deepseek-chat", max_tokens_budget=int(args.budget_tokens))
    write_lock = threading.Lock()
    stats = Counter()
    t0 = time.perf_counter()

    def _process_one(task: dict[str, Any]) -> dict[str, Any] | None:
        human = task["human_text"]
        masked_h, mp = protect_with_placeholders(human, terms=terms)
        sys_p = STYLE_PROMPTS[task["style"]]
        max_tok = min(900, max(280, int(len(masked_h) * 2.2)))
        try:
            raw_ai = ds.chat(
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": f"【学术原文】\n{masked_h}"},
                ],
                temperature=0.82,
                top_p=0.92,
                max_tokens=max_tok,
            )
            ai_clean_masked = _clean_out(raw_ai)
            ai_text, intact = restore_placeholders(ai_clean_masked, mp)
            ai_text = normalize_cjk_punctuation(ai_text)
            if not intact or len(ai_text) < 60:
                return None
            if has_cjk_typography_leak(ai_text, source=human):
                return None
            if not check_rigid_tokens(human, ai_text, terms=terms).passed:
                return None

            weak_text = ""
            if task["make_weak"]:
                masked_ai, mp_ai = protect_with_placeholders(ai_text, terms=terms)
                try:
                    raw_wk = ds.chat(
                        messages=[
                            {"role": "system", "content": WEAK_SURFACE_PROMPT},
                            {"role": "user", "content": masked_ai},
                        ],
                        temperature=0.55,
                        top_p=0.90,
                        max_tokens=max_tok,
                    )
                    wk_rest, wk_intact = restore_placeholders(_clean_out(raw_wk), mp_ai)
                    wk_rest = normalize_cjk_punctuation(wk_rest)
                    if (
                        wk_intact
                        and len(wk_rest) >= 60
                        and wk_rest != ai_text
                        and wk_rest != human
                        and not has_cjk_typography_leak(wk_rest, source=human)
                        and check_rigid_tokens(human, wk_rest, terms=terms).passed
                    ):
                        weak_text = wk_rest
                except DeepSeekBudgetExceededError:
                    raise
                except Exception:
                    weak_text = ""

            return {
                "task_id": task["task_id"],
                "split": task["split"],
                "id": task["id"],
                "doc_id": task["doc_id"],
                "discipline": task["discipline"],
                "style": task["style"],
                "human_text": human,
                "ai_text": ai_text,
                "weak_surface_text": weak_text,
            }
        except DeepSeekBudgetExceededError:
            raise
        except Exception:
            return None

    with out_path.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futs = [pool.submit(_process_one, t) for t in pending]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                try:
                    rec = fut.result()
                except DeepSeekBudgetExceededError as be:
                    print(f"[Stage 2A] Budget ceiling reached cleanly: {be}", flush=True)
                    break
                if rec is not None:
                    with write_lock:
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                    stats["ok"] += 1
                    if rec["weak_surface_text"]:
                        stats["weak_ok"] += 1
                else:
                    stats["rejected"] += 1
                if i % 100 == 0 or i == len(pending):
                    u = ds.usage_summary()
                    print(
                        f"  [Stage 2A] {i}/{len(pending)} done | ok={stats['ok']} weak={stats['weak_ok']} "
                        f"rej={stats['rejected']} | ds_tokens={u['session_total_tokens']:,} "
                        f"elapsed={time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )

    print(f"[Stage 2A DONE] Usage={ds.usage_summary()}", flush=True)


def run_filter(args: argparse.Namespace) -> None:
    """Objective fidelity filtering (BGE + bidirectional NLI + PlaceholderGuard) + multi-source DPO + Proxy datasets.

    Strictly uses ZERO V6 Proxy scoring for SFT/DPO filtering (resolves R-15 circularity!).
    """
    rng = random.Random(args.seed)
    cfg = load_config()
    terms = cfg.get("protected_terms", [])
    manifest = load_manifest()
    blind_hashes = set(manifest["sealed_blind_para_hashes"])
    val_hashes = set(manifest["sealed_val_para_hashes"])

    raw_path = PROJECT_ROOT / "data" / "v6" / "v6_synth_raw.jsonl"
    raw_rows = [json.loads(l) for l in raw_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Deduplicate by task_id
    dedup_map: dict[str, dict[str, Any]] = {}
    for r in raw_rows:
        dedup_map[r["task_id"]] = r
    rows = list(dedup_map.values())

    train_synth = [r for r in rows if r["split"] == "train"]
    val_synth = [r for r in rows if r["split"] == "val"]
    print(f"[Stage 2B] Loaded raw pairs: train={len(train_synth)}, val={len(val_synth)}", flush=True)

    # 1. Objective BGE + bidirectional NLI scoring on GPU (NO V6 proxy!)
    print("[Stage 2B] Scoring BGE semantic similarity...", flush=True)
    bge = BgeSimilarityScorer(cfg["models"]["embedding_model"])
    all_ai = [r["ai_text"] for r in rows]
    all_hu = [r["human_text"] for r in rows]
    bge_scores = bge.similarity_batch(all_hu, all_ai, batch_size=16)
    del bge
    free_gpu_memory()

    print("[Stage 2B] Scoring bidirectional NLI entailment/contradiction...", flush=True)
    nli = BidirectionalNliScorer(cfg["models"]["nli_model"])
    nli_scores = nli.score_batch(all_hu, all_ai)
    del nli
    free_gpu_memory()

    for r, b_sim, n_sc in zip(rows, bge_scores, nli_scores):
        r["bge_sim"] = round(float(b_sim), 4)
        r["nli_entail"] = round(float(n_sc.bidirectional_entail), 4)
        r["nli_contra"] = round(float(n_sc.max_contradiction), 4)

    # 2. Build objective-filtered SFT dataset (`data/v6/v6_sft_train.jsonl`)
    # Strict zero-leakage + objective fidelity gates (BGE >= 0.84, NLI_contra <= 0.22, rigid lock, 0 typography leak, 0 truncation)
    from transformers import AutoTokenizer

    tok_dir = PROJECT_ROOT / "checkpoints" / "dpo_qwen3_4b_v5_clean" / "final_lora"
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir) if tok_dir.exists() else cfg["models"]["base_model"])

    sft_rows: list[dict[str, Any]] = []
    valid_train_pairs: list[dict[str, Any]] = []
    drop_reasons: Counter[str] = Counter()

    for r in train_synth:
        ai_t = r["ai_text"]
        hu_t = r["human_text"]
        if _sha1_text(hu_t) in blind_hashes or _sha1_text(hu_t) in val_hashes:
            drop_reasons["leakage_blocked"] += 1
            continue
        if r["bge_sim"] < 0.84:
            drop_reasons["bge_low"] += 1
            continue
        if r["nli_contra"] > 0.22:
            drop_reasons["nli_contra_high"] += 1
            continue
        if has_cjk_typography_leak(hu_t) or has_cjk_typography_leak(ai_t, source=hu_t):
            drop_reasons["typo_leak"] += 1
            continue
        if has_runon_comma_splice(hu_t):
            drop_reasons["human_runon"] += 1
            continue
        # Ensure pair actually rewrote text (not near-verbatim copy)
        if compute_copy_ratio(ai_t, [hu_t], n=13) > 0.65:
            drop_reasons["too_similar"] += 1
            continue
        m_ai, m_hu, mp_pair, aligned_ok = align_placeholders_pair(ai_t, hu_t, terms=terms)
        if not aligned_ok:
            drop_reasons["placeholder_align_fail"] += 1
            continue
        msgs = build_messages(
            source_para=m_ai,
            target_para=m_hu,
            system_prompt=PLACEHOLDER_SYSTEM_PROMPT,
        )
        full_toks = tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False)
        if len(full_toks) > 664:
            drop_reasons["over_max_seq_len"] += 1
            continue
        r["masked_ai"] = m_ai
        r["masked_human"] = m_hu
        r["ph_map"] = mp_pair
        valid_train_pairs.append(r)
        sft_rows.append(
            {
                "task_id": r["task_id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r["style"],
                "bge_sim": r["bge_sim"],
                "nli_contra": r["nli_contra"],
                "messages": msgs,
            }
        )

    rng.shuffle(sft_rows)
    sft_path = PROJECT_ROOT / "data" / "v6" / "v6_sft_train.jsonl"
    with sft_path.open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Stage 2B] Wrote {len(sft_rows)} objective-filtered SFT samples -> {sft_path.name} (drops={dict(drop_reasons)})", flush=True)

    # 3. Sample real V5 GGUF outputs on ~320 stratified valid train pairs to harvest Hard Negative Source #3!
    v5_neg_by_task: dict[str, str] = {}
    v5_restored_records: list[dict[str, Any]] = []
    eff_bk, eff_gguf, eff_srv = resolve_local_backend("auto")
    if eff_bk == "llama_cpp" and eff_gguf is not None and eff_srv is not None:
        v5_sample_pool = list(valid_train_pairs)
        rng.shuffle(v5_sample_pool)
        v5_sample_pool = v5_sample_pool[: min(320, len(v5_sample_pool))]
        print(f"[Stage 2B] Sampling V5 GGUF ({eff_gguf.name}) on {len(v5_sample_pool)} train items for real hard negatives...", flush=True)
        with LocalV5Generator(
            backend="llama_cpp",
            gguf_path=eff_gguf,
            llama_server_bin=eff_srv,
            parallel_slots=4,
        ) as gen:
            tasks_v5 = [
                {"masked_src": r["masked_ai"], "n_seq": 1, "temp": 0.80, "top_p": 0.92, "rep_pen": 1.08}
                for r in v5_sample_pool
            ]
            outs = gen.generate_raw_batch(tasks_v5)
            for r, cand_list in zip(v5_sample_pool, outs):
                if not cand_list:
                    continue
                cand_masked = _clean_out(cand_list[0])
                restored_v5, intact_v5 = restore_placeholders(cand_masked, r["ph_map"])
                restored_v5 = normalize_cjk_punctuation(restored_v5)
                if intact_v5 and len(restored_v5) >= 60 and not has_cjk_typography_leak(restored_v5, source=r["human_text"]):
                    v5_restored_records.append(
                        {
                            "task_id": r["task_id"],
                            "doc_id": r["doc_id"],
                            "discipline": r["discipline"],
                            "text": restored_v5,
                            "source": f"v5_gguf_out_{r['discipline']}",
                        }
                    )
                # Pick as a V5 hard negative if it exhibits real observable defects OR stays too close to AI source:
                # (run-on comma splice, high 13-gram overlap with AI draft, typography/length drift, or broken placeholders)
                copy_to_ai = compute_copy_ratio(cand_masked, [r["masked_ai"]], n=13)
                len_ratio = len(cand_masked) / max(len(r["masked_human"]), 1)
                has_defect = (
                    (not intact_v5)
                    or has_runon_comma_splice(cand_masked)
                    or has_cjk_typography_leak(cand_masked, source=r["masked_ai"])
                    or copy_to_ai >= 0.30
                    or len_ratio < 0.72
                    or len_ratio > 1.32
                )
                if has_defect and cand_masked != r["masked_human"] and len(cand_masked) >= 50:
                    v5_neg_by_task[r["task_id"]] = cand_masked
        v5_out_path = PROJECT_ROOT / "data" / "v6" / "v6_v5_train_outputs.jsonl"
        with v5_out_path.open("w", encoding="utf-8") as vf:
            for vr in v5_restored_records:
                vf.write(json.dumps(vr, ensure_ascii=False) + "\n")
        print(
            f"[Stage 2B] Harvested {len(v5_neg_by_task)} authentic V5 hard negatives & {len(v5_restored_records)} clean V5 outputs for Stage 3.",
            flush=True,
        )

    # 4. Build multi-source DPO preference pairs (`data/v6/v6_dpo_train.jsonl`) — 0% V6 Proxy self-filtering!

    dpo_rows: list[dict[str, Any]] = []
    dpo_source_counts: Counter[str] = Counter()
    seen_dpo_keys: set[str] = set()

    def _add_dpo(r: dict[str, Any], rej_masked: str, neg_type: str) -> None:
        if not rej_masked or rej_masked.strip() == r["masked_human"].strip():
            return
        k = f"{r['task_id']}__{neg_type}"
        if k in seen_dpo_keys:
            return
        seen_dpo_keys.add(k)
        prompt_str = format_dpo_prompt(
            tokenizer,
            source_para=r["masked_ai"],
            system_prompt=PLACEHOLDER_SYSTEM_PROMPT,
        )
        # Ensure prompt + chosen/rejected fit cleanly within DPO max_length=672
        p_len = len(tokenizer.encode(prompt_str, add_special_tokens=False))
        c_len = len(tokenizer.encode(r["masked_human"], add_special_tokens=False))
        r_len = len(tokenizer.encode(rej_masked, add_special_tokens=False))
        if p_len > 410 or (p_len + max(c_len, r_len)) > 664:
            return
        dpo_rows.append(
            {
                "task_id": r["task_id"],
                "doc_id": r["doc_id"],
                "discipline": r["discipline"],
                "style": r["style"],
                "neg_type": neg_type,
                "prompt": prompt_str,
                "chosen": r["masked_human"],
                "rejected": rej_masked,
            }
        )
        dpo_source_counts[neg_type] += 1

    # Priority 1: Real V5 hard negatives
    for r in valid_train_pairs:
        if r["task_id"] in v5_neg_by_task:
            _add_dpo(r, v5_neg_by_task[r["task_id"]], "v5_real_defect")

    # Priority 2: Weak surface AI rewrites (aligned with same placeholders as human!)
    for r in valid_train_pairs:
        wk = r.get("weak_surface_text", "")
        if not wk:
            continue
        _, m_wk, _, ok_wk = align_placeholders_pair(r["ai_text"], wk, terms=terms)
        if ok_wk:
            _add_dpo(r, m_wk, "weak_surface_ai")

    # Priority 3: Raw 3-style AI drafts (fill up to target ~850 DPO pairs across all disciplines)
    pool_raw = list(valid_train_pairs)
    rng.shuffle(pool_raw)
    for r in pool_raw:
        if len(dpo_rows) >= int(args.target_dpo_pairs):
            break
        _add_dpo(r, r["masked_ai"], f"raw_{r['style']}")

    rng.shuffle(dpo_rows)
    dpo_path = PROJECT_ROOT / "data" / "v6" / "v6_dpo_train.jsonl"
    with dpo_path.open("w", encoding="utf-8") as f:
        for row in dpo_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Stage 2B] Wrote {len(dpo_rows)} multi-source DPO pairs -> {dpo_path.name} ({dict(dpo_source_counts)})", flush=True)

    # 5. Build clean, length-matched, zero-leakage V6 Proxy Stage A & Val base sets
    proxy_a: list[dict[str, Any]] = []
    seen_pa: set[str] = set()
    for r in valid_train_pairs:
        hk = _sha1_text(r["human_text"])
        ak = _sha1_text(r["ai_text"])
        if hk not in seen_pa:
            seen_pa.add(hk)
            proxy_a.append(
                {
                    "text": r["human_text"],
                    "label": 0,
                    "soft_label": 0.0,
                    "weight": 1.0,
                    "source": f"v6_human_{r['discipline']}",
                    "doc_id": r["doc_id"],
                }
            )
        if ak not in seen_pa:
            seen_pa.add(ak)
            proxy_a.append(
                {
                    "text": r["ai_text"],
                    "label": 1,
                    "soft_label": 1.0,
                    "weight": 1.0,
                    "source": f"v6_{r['style']}_{r['discipline']}",
                    "doc_id": r["doc_id"],
                }
            )
        wk = r.get("weak_surface_text", "")
        if wk:
            wk_k = _sha1_text(wk)
            if wk_k not in seen_pa:
                seen_pa.add(wk_k)
                proxy_a.append(
                    {
                        "text": wk,
                        "label": 1,
                        "soft_label": 0.90,
                        "weight": 0.85,
                        "source": f"v6_weak_ai_{r['discipline']}",
                        "doc_id": r["doc_id"],
                    }
                )

    # Balance class counts in proxy_a cleanly
    h_pa = [x for x in proxy_a if x["label"] == 0]
    a_pa = [x for x in proxy_a if x["label"] == 1]
    # Also include non-overlapping clean V5 human/AI Stage A samples (capped) for broader style coverage, strictly excluding blind & val!
    v5_sa_path = PROJECT_ROOT / "data" / "v5_proxy_stage_a.jsonl"
    if v5_sa_path.exists():
        v5_extra_h, v5_extra_a = [], []
        for line in v5_sa_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = normalize_cjk_punctuation(rec.get("text", ""))
            tk = _sha1_text(txt)
            if not txt or tk in seen_pa or tk in blind_hashes or tk in val_hashes or has_cjk_typography_leak(txt):
                continue
            if int(rec.get("label", 0)) == 0:
                v5_extra_h.append({"text": txt, "label": 0, "soft_label": float(rec.get("soft_label", 0.0)), "weight": 0.65, "source": "v5_carry_h"})
            else:
                v5_extra_a.append({"text": txt, "label": 1, "soft_label": float(rec.get("soft_label", 1.0)), "weight": 0.65, "source": "v5_carry_a"})
        rng.shuffle(v5_extra_h)
        rng.shuffle(v5_extra_a)
        cap_carry = min(900, len(v5_extra_h), len(v5_extra_a))
        h_pa.extend(v5_extra_h[:cap_carry])
        a_pa.extend(v5_extra_a[:cap_carry])

    # Downsample majority class if needed to stay balanced within 1.15x
    min_cls = min(len(h_pa), len(a_pa))
    rng.shuffle(h_pa)
    rng.shuffle(a_pa)
    proxy_a_final = h_pa[: int(min_cls * 1.1)] + a_pa[: int(min_cls * 1.1)]
    rng.shuffle(proxy_a_final)
    pa_path = PROJECT_ROOT / "data" / "v6" / "v6_proxy_stage_a.jsonl"
    with pa_path.open("w", encoding="utf-8") as f:
        for row in proxy_a_final:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Build clean independent validation pairs from the 6 val_docs
    proxy_val: list[dict[str, Any]] = []
    seen_pv: set[str] = set()
    for r in val_synth:
        if r["bge_sim"] < 0.82 or r["nli_contra"] > 0.25:
            continue
        if _sha1_text(r["human_text"]) in blind_hashes:
            continue
        hk, ak = _sha1_text(r["human_text"]), _sha1_text(r["ai_text"])
        if hk not in seen_pv:
            seen_pv.add(hk)
            proxy_val.append(
                {
                    "text": r["human_text"],
                    "label": 0,
                    "soft_label": 0.0,
                    "weight": 1.0,
                    "discipline": r["discipline"],
                    "doc_id": r["doc_id"],
                    "source": f"v6_val_human_{r['discipline']}",
                }
            )
        if ak not in seen_pv:
            seen_pv.add(ak)
            proxy_val.append(
                {
                    "text": r["ai_text"],
                    "label": 1,
                    "soft_label": 1.0,
                    "weight": 1.0,
                    "discipline": r["discipline"],
                    "doc_id": r["doc_id"],
                    "source": f"v6_val_{r['style']}_{r['discipline']}",
                }
            )
    pv_path = PROJECT_ROOT / "data" / "v6" / "v6_proxy_val_base.jsonl"
    with pv_path.open("w", encoding="utf-8") as f:
        for row in proxy_val:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "raw_train_pairs": len(train_synth),
        "raw_val_pairs": len(val_synth),
        "sft_train_total": len(sft_rows),
        "sft_discipline_breakdown": dict(Counter(r["discipline"] for r in sft_rows)),
        "sft_style_breakdown": dict(Counter(r["style"] for r in sft_rows)),
        "sft_mean_bge": round(statistics.mean(r["bge_sim"] for r in sft_rows), 4) if sft_rows else 0.0,
        "sft_mean_nli_contra": round(statistics.mean(r["nli_contra"] for r in sft_rows), 4) if sft_rows else 0.0,
        "sft_drop_reasons": dict(drop_reasons),
        "dpo_train_total": len(dpo_rows),
        "dpo_neg_breakdown": dict(dpo_source_counts),
        "proxy_stage_a_total": len(proxy_a_final),
        "proxy_val_base_total": len(proxy_val),
        "proxy_self_filtering_used": False,
    }
    rep_path = PROJECT_ROOT / "reports" / "v6" / "stage2_sft_dpo_summary.json"
    rep_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: V6 Plan C reverse-AI synthesis & objective filtering")
    parser.add_argument("--phase", choices=["synthesize", "filter", "all"], default="all")
    parser.add_argument("--target-train-tasks", type=int, default=1800)
    parser.add_argument("--target-dpo-pairs", type=int, default=850)
    parser.add_argument("--weak-neg-count", type=int, default=500)
    parser.add_argument("--val-tasks", type=int, default=240)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--budget-tokens", type=int, default=9_000_000)
    parser.add_argument("--seed", type=int, default=202606)
    args = parser.parse_args()

    if args.phase in ("synthesize", "all"):
        run_synthesize(args)
    if args.phase in ("filter", "all"):
        run_filter(args)


if __name__ == "__main__":
    main()
