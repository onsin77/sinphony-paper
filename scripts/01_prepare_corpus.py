"""Stage 1: Compliant Corpus Preparation, Human Pre-screening, & Synonymous AI-Style Construction.

Implements all corpus design fixes from the audit:
- Uses open-licensed Chinese datasets (HC3-Chinese expository/academic subsets + optional local human files)
  plus structured academic fixture paragraphs with realistic citations/statistics/units.
- Pre-screens human target paragraphs to filter out template-heavy false-positive candidates.
- Constructs AI-styled inputs via SENTENCE-ALIGNED SYNONYMOUS formalization (NOT lossy outline->expansion).
- Filters every parallel pair with PlaceholderGuard + BGE similarity + Bidirectional NLI entailment.
- Outputs disjoint splits: proxy_labels.jsonl, sft_train.jsonl, dpo_seeds.jsonl, benchmark_test.jsonl,
  and reference_corpus.jsonl (for 13-gram copy-ratio checking).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.runtime import configure_environment

configure_environment(PROJECT_ROOT)

from src.metrics import (
    BgeSimilarityScorer,
    BidirectionalNliScorer,
    compute_burstiness,
    compute_cliche_stats,
)
from src.placeholder_guard import (
    align_placeholders_pair,
    check_rigid_tokens,
    protect_with_placeholders,
    restore_placeholders,
)
from src.prompts import build_messages
from src.runtime import (
    free_gpu_memory,
    load_causal_lm_and_tokenizer,
    load_config,
    resolve_path,
)

# Realistic Chinese STEM/social-science academic passages with rigid numbers, citations, equations, and stats
ACADEMIC_SEED_PASSAGES: list[tuple[str, str]] = [
    (
        "催化剂孔道结构与活性位点分布决定了加氢脱硫反应的表观活化能。",
        "在 420 ℃、氢油比 300:1 的固定床反应条件下，经柠檬酸改性后的 CoMo/Al2O3 催化剂将二苯并噻吩转化率由 76.4 % 提升至 91.8 % [12]。对比氮气吸脱附表征结果可知，介孔孔容占比增加了 18.5 %，有效缓解了大分子反应物在微孔端面的扩散阻滞（p < 0.01）。",
    ),
    (
        "前序实验已验证双尺度特征金字塔网络在静态场景下的边界召回优势。",
        "引入可变形卷积模块后，模型在复杂光照数据集上的 mAP@0.5 达到 84.6 %，较基线结构提高了 3.9 个百分点（Zhang et al., 2024）。单帧推理耗时仅增加 1.8 ms，在 RTX 4060 平台上仍可维持 62.5 FPS 的实时检测帧率，满足工业在线分拣节拍要求。",
    ),
    (
        "热处理保温时间直接影响镁合金挤压板材的动态再结晶晶粒尺寸。",
        "当固溶温度控制在 480 ℃ 并保温 4 h 时，AZ31 镁合金的抗拉强度稳定在 286 ± 4.2 MPa，断后伸长率升至 19.3 % [3–5]。若继续延长保温至 8 h，晶界处析出相出现明显粗化，导致屈服强度回落约 14.2 MPa。",
    ),
    (
        "问卷信效度检验表明五个潜变量的组合信度均大于 0.80。",
        "结构方程模型拟合结果显示，GFI 为 0.931，RMSEA 降至 0.048，CFI 达到 0.956，各项指标均优于适配临界标准［7, 9］。其中技术感知有用性对采纳意愿的标准化路径系数最高（β = 0.472，p < 0.001），说明工具效率仍是科研人员首要考量因素。",
    ),
    (
        "传统线性回归模型难以刻画高维气象因子与区域径流之间的非线性滞后响应。",
        "基于 1995 年至 2020 年逐月观测资料训练的 LSTM-Attention 耦合模型，在验证期的纳什效率系数（NSE）取得 0.892，均方根误差控制在 12.4 m³/s 以内 [14]。消融实验进一步表明，剔除前期土壤含水量特征后，枯水期预测精度下降 11.7 %。",
    ),
    (
        "电极浆料固含量的微小波动会改变涂布烘干阶段的粘结剂迁移行为。",
        "将 NMP 溶剂体系下的正极浆料固含量由 68.0 % 调高至 72.5 % 后，极片剥离强度由 18.4 N/m 增至 25.7 N/m（95% CI: [23.9, 27.5]）[2]。电化学阻抗谱分析揭示，界面电荷转移电阻 Rct 同步降低了 22.8 %，循环 500 周后的容量保持率维持在 89.6 %。",
    ),
    (
        "跨模态检索任务常因图文语义粒度不匹配而产生假阴性样本。",
        "本文提出的动量对比蒸馏损失将温度系数 τ 设定为 0.07，在 Flickr30K 中文扩展测试集上的 Recall@1 取得 78.9 % [8, 11]。相较对称交叉熵基准方法，该策略在不引入额外标注开销的前提下使文本到图像检索平均倒数排名提升了 4.6 个百分点。",
    ),
    (
        "现有隐私预算分配方案在高频流式位置发布中易造成后期效用急剧退化。",
        "采用指数衰减滑动窗口机制后，算法在 ε = 0.8 的严格差分隐私约束下仍将轨迹聚类可用性误差压低至 0.064 [15]。与均匀分配策略相比，高峰时段热点区域密度估计的相对误差减少了 31.4 %（t = 4.18，p = 0.002）。",
    ),
    (
        "高频开关器件结温波动是诱发焊料层疲劳开裂的主要热机械应力来源。",
        "在 1,200 次功率循环冲击试验后，采用纳米银烧结工艺的 SiC 模块热阻仅上升 4.3 %，远低于传统锡铅焊料模块的 27.6 % 增幅（Wang & Li, 2023）。超声扫描显微成像显示，银烧结界面的空洞率始终低于 2.5 %，未观察到边缘分层裂纹扩展。",
    ),
    (
        "土壤团聚体稳定性对有机碳物理保护机制的贡献受耕作制度显著调控。",
        "连续 6 年免耕覆盖处理使 0–20 cm 土层大团聚体比例提高至 54.8 %，较常规翻耕对照增加 16.2 个百分点 [6]。回归拟合进一步确认，团聚体平均重量直径与有机碳储量呈显著正相关（R² = 0.814，p < 0.001）。",
    ),
    (
        "多智能体协同路径规划在狭窄通道交汇处容易触发死锁震荡。",
        "通过引入基于控制障碍函数的分布式避碰约束，系统在 64 台 AGV 并发调度场景下的任务完成率达到 99.2 %，平均通行等待时延缩减为 2.34 s [10]。即便将通信丢包率人工抬升至 15 %，系统仍未出现碰撞事故，鲁棒性满足仓储部署标准。",
    ),
    (
        "高盐有机废水中的氯离子会严重抑制好氧颗粒污泥的胞外聚合物分泌。",
        "在进水 NaCl 质量浓度逐步驯化至 35 g/L 的过程中，反应器对 COD 的去除效率仍稳定在 92.1 % 以上 [13]。高通量测序结果反映，耐盐菌属 Halomonas 的相对丰度由初期的 3.2 % 跃升至 28.7 %，承担了主要的芳香族化合物降解功能。",
    ),
]


def split_paragraphs_safe(text: str, min_len: int = 150, max_len: int = 580) -> list[tuple[str, str]]:
    """Split long text into (context, paragraph) chunks cleanly at Chinese sentence boundaries."""
    cleaned = re.sub(r"\r\n?", "\n", text).strip()
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", cleaned) if len(p.strip()) >= 60]
    if not raw_paras:
        raw_paras = [cleaned]

    chunks: list[tuple[str, str]] = []
    prev_tail = ""
    for para in raw_paras:
        if len(para) <= max_len:
            if len(para) >= min_len:
                chunks.append((prev_tail, para))
                sents = re.split(r"(?<=[。！？!?])", para)
                sents = [s.strip() for s in sents if s.strip()]
                prev_tail = sents[-1] if sents else para[-120:]
            continue

        # Safely split >max_len paragraph on sentence boundaries
        sents = re.split(r"(?<=[。！？!?])", para)
        sents = [s.strip() for s in sents if s.strip()]
        buf = ""
        for sent in sents:
            if len(buf) + len(sent) <= max_len:
                buf += sent
            else:
                if len(buf) >= min_len:
                    chunks.append((prev_tail, buf))
                    prev_tail = buf.split("。")[-2] + "。" if "。" in buf[:-1] else buf[-120:]
                buf = sent
        if len(buf) >= min_len:
            chunks.append((prev_tail, buf))
            prev_tail = buf[-120:]
    return chunks


def is_clean_human_target(text: str) -> bool:
    """Pre-screen human targets to avoid template-heavy or degenerate passages (Review 1.2)."""
    if len(text) < 120 or len(text) > 650:
        return False
    # Reject markdown artifacts, URLs, or weird broken encodings
    if any(bad in text for bad in ("http://", "https://", "```", "###", "【", "】", "\ufffd")):
        return False
    c_stats = compute_cliche_stats(text)
    if c_stats["cliche_hits"] >= 2:
        return False
    b_stats = compute_burstiness(text)
    if b_stats["sent_count"] >= 4 and b_stats["burstiness_cv"] < 0.08:
        return False
    return True


def rule_synthesize_ai_style(human_text: str, rng: random.Random) -> str:
    """Lossless sentence-aligned AI-style injection preserving all facts & rigid tokens."""
    text = human_text.strip()
    starters = ["综上所述，", "值得注意的是，", "从整体来看，", "研究表明，", "具体而言，"]
    mids = ["此外，", "与此同时，", "进一步而言，", "不仅如此，", "在此基础上，"]

    sents = [s.strip() for s in re.split(r"(?<=[。！？])", text) if s.strip()]
    if not sents:
        return text

    out_sents: list[str] = []
    for idx, s in enumerate(sents):
        if idx == 0 and not any(s.startswith(st[:3]) for st in starters):
            s = rng.choice(starters) + s
        elif idx == len(sents) - 1 and len(sents) >= 2 and not any(s.startswith(m[:3]) for m in mids):
            s = rng.choice(["由此可见，", "总体而言，", "进一步而言，"]) + s
        elif idx == 1 and len(sents) >= 3 and rng.random() < 0.7:
            s = rng.choice(mids) + s
        out_sents.append(s)
    return "".join(out_sents)


def llm_synthesize_ai_batch(
    human_texts: list[str],
    model_name: str,
    fallback_model: str | None,
    backend: str = "auto",
    batch_size: int = 10,
    terms: list[str] | None = None,
) -> list[str]:
    """Use local 4-bit LLM with placeholder protection to produce synonymous AI-academic prose."""
    import torch

    model, tokenizer, used_backend, used_model = load_causal_lm_and_tokenizer(
        model_name=model_name,
        max_seq_length=1280,
        load_in_4bit=True,
        backend=backend,
        for_training=False,
        fallback_model=fallback_model,
    )
    tokenizer.padding_side = "left"
    print(f"[Corpus] Teacher LLM loaded ({used_model}, backend={used_backend})")

    sys_prompt = (
        "你是一名学术文本风格转换器。请将输入的人类学术段落做【严格近义改写】，使其呈现大语言模型常见的"
        "工整模板化学术风格（可适度使用“综上所述”“值得注意的是”“具体而言”“与此同时”等学术衔接词以及对称句式）。"
        "核心铁律：所有形如 ⟦...⟧ 的占位符必须原封不动、一个不漏地保留在对应语义位置，严禁增删、篡改或臆造任何数据与结论，只输出改写后的段落。"
    )

    outputs: list[str] = []
    for st in range(0, len(human_texts), batch_size):
        batch_texts = human_texts[st : st + batch_size]
        prompts: list[str] = []
        mappings: list[dict[str, str]] = []
        for text in batch_texts:
            masked, mapping = protect_with_placeholders(text, terms=terms)
            mappings.append(mapping)
            msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"请按上述要求近义改写以下段落：\n{masked}"},
            ]
            prompts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))

        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=768).to(model.device)
        p_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=420,
                do_sample=True,
                temperature=0.75,
                top_p=0.9,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id,
            )
        for seq, mapping in zip(gen, mappings):
            raw_out = tokenizer.decode(seq[p_len:], skip_special_tokens=True).strip()
            restored, intact = restore_placeholders(raw_out, mapping)
            outputs.append(restored if intact else "")

        done = min(st + batch_size, len(human_texts))
        if done % 20 == 0 or done == len(human_texts):
            print(f"[Corpus] Teacher synthesized {done}/{len(human_texts)}")

    del model, tokenizer
    free_gpu_memory()
    return outputs


def load_hc3_chinese(max_per_subset: int = 250, seed: int = 42) -> tuple[list[dict[str, Any]], list[str]]:
    """Load Lusamine4ever/HC3-Chinese (expository/academic-adjacent subsets) via huggingface_hub."""
    from huggingface_hub import hf_hub_download

    subsets = ["baike.jsonl", "medicine.jsonl", "law.jsonl", "finance.jsonl", "psychology.jsonl"]
    proxy_records: list[dict[str, Any]] = []
    human_pool: list[str] = []
    rng = random.Random(seed)

    for fname in subsets:
        try:
            local_p = hf_hub_download(repo_id="Lusamine4ever/HC3-Chinese", filename=fname, repo_type="dataset")
        except Exception:
            import os

            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            local_p = hf_hub_download(repo_id="Lusamine4ever/HC3-Chinese", filename=fname, repo_type="dataset")

        sub_rows = []
        with open(local_p, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    sub_rows.append(json.loads(line))
        rng.shuffle(sub_rows)
        taken = 0
        for row in sub_rows:
            h_list = [x.strip() for x in row.get("human_answers", []) if isinstance(x, str) and len(x.strip()) >= 140]
            a_list = [x.strip() for x in row.get("chatgpt_answers", []) if isinstance(x, str) and len(x.strip()) >= 140]
            if not h_list or not a_list:
                continue
            h_txt = h_list[0][:620]
            a_txt = a_list[0][:620]
            if any(b in h_txt for b in ("http://", "https://", "```", "\ufffd")):
                continue
            if any(b in a_txt for b in ("http://", "https://", "```", "\ufffd")):
                continue
            proxy_records.append(
                {
                    "text": h_txt,
                    "label": 0,
                    "soft_label": 0.0,
                    "weight": 1.0,
                    "source": f"hc3_{fname[:-6]}_human",
                }
            )
            proxy_records.append(
                {
                    "text": a_txt,
                    "label": 1,
                    "soft_label": 1.0,
                    "weight": 1.0,
                    "source": f"hc3_{fname[:-6]}_ai",
                }
            )
            if is_clean_human_target(h_txt):
                human_pool.append(h_txt)
            taken += 1
            if taken >= max_per_subset:
                break

    print(f"[Corpus] Loaded HC3-Chinese: {len(proxy_records)} proxy items, {len(human_pool)} clean human passages")
    return proxy_records, human_pool


def load_csl_academic_corpus(max_items: int = 500, seed: int = 42) -> list[tuple[str, str, str]]:
    """Load pre-2022 Chinese core journal abstracts from neuclir/csl."""
    import gzip
    from huggingface_hub import hf_hub_download

    try:
        local_p = hf_hub_download(repo_id="neuclir/csl", filename="data/csl.jsonl.gz", repo_type="dataset")
    except Exception:
        import os

        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        local_p = hf_hub_download(repo_id="neuclir/csl", filename="data/csl.jsonl.gz", repo_type="dataset")

    pool: list[tuple[str, str, str]] = []
    scan_limit = max_items * 15
    with gzip.open(local_p, "rt", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= scan_limit:
                break
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            # Normalize ASCII period separators only between CJK characters if needed, prefer clean abstracts
            if len(abstract) < 170 or len(abstract) > 540:
                continue
            if "。" not in abstract and "." in abstract:
                abstract = re.sub(r"([\u4e00-\u9fff])\.", r"\1。", abstract)
            if not is_clean_human_target(abstract):
                continue
            ctx = f"本文题为《{title}》，属于{row.get('discipline', '学术研究')}领域。" if title else ""
            pool.append((ctx, abstract, f"csl_{row.get('discipline', 'academic')}"))

    rng = random.Random(seed)
    rng.shuffle(pool)
    selected = pool[:max_items]
    print(f"[Corpus] Loaded {len(selected)} clean Chinese core journal abstracts from neuclir/csl")
    return selected


def load_local_human_dir(local_dir: str | None) -> list[tuple[str, str]]:
    """Optionally load user-authorized local .txt/.md/.docx academic texts."""
    if not local_dir:
        return []
    root = Path(local_dir)
    if not root.exists():
        return []
    pairs: list[tuple[str, str]] = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() in (".txt", ".md"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            pairs.extend(split_paragraphs_safe(txt))
        elif p.suffix.lower() == ".docx":
            from docx import Document

            doc = Document(str(p))
            txt = "\n\n".join(par.text.strip() for par in doc.paragraphs if par.text.strip())
            pairs.extend(split_paragraphs_safe(txt))
    print(f"[Corpus] Loaded {len(pairs)} local human chunks from {local_dir}")
    return pairs


def _doc_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare compliant corpus & filtered parallel SFT/DPO/Benchmark splits")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default_config.yaml"))
    parser.add_argument("--local-human-dir", default=None, help="Optional directory of user-owned .txt/.md/.docx files")
    parser.add_argument("--sft-count", type=int, default=240)
    parser.add_argument("--dpo-seed-count", type=int, default=80)
    parser.add_argument("--bench-count", type=int, default=40)
    parser.add_argument("--max-hc3-per-subset", type=int, default=220)
    parser.add_argument("--max-llm-items", type=int, default=0, help="Limit LLM teacher calls (0 = all); remainder use rule synthesis")
    parser.add_argument("--preserve-benchmark", default=None, help="Existing benchmark_test.jsonl to preserve & exclude from training")
    parser.add_argument("--teacher-mode", default="llm", choices=["llm", "rule", "hybrid"])
    parser.add_argument("--backend", default="auto", choices=["auto", "hf", "unsloth"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    data_dir = resolve_path(cfg["paths"]["data_dir"], PROJECT_ROOT)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Optionally lock existing benchmark_test.jsonl to prevent leakage and allow apples-to-apples V1 vs V2 comparison
    preserved_bench_items: list[dict[str, Any]] = []
    preserved_hashes: set[str] = set()
    if args.preserve_benchmark:
        pb_path = resolve_path(args.preserve_benchmark, PROJECT_ROOT)
        if pb_path.exists():
            preserved_bench_items = [json.loads(l) for l in open(pb_path, "r", encoding="utf-8") if l.strip()]
            for item in preserved_bench_items:
                if item.get("human_ref"):
                    preserved_hashes.add(_doc_hash(item["human_ref"]))
                if item.get("source_para"):
                    preserved_hashes.add(_doc_hash(item["source_para"]))
            print(f"[Corpus] Preserving {len(preserved_bench_items)} benchmark items (excluding {len(preserved_hashes)} hashes from train pools)")

    # 1. Load HC3-Chinese human/AI proxy data & clean human passages
    proxy_records, hc3_human_texts = load_hc3_chinese(max_per_subset=args.max_hc3_per_subset, seed=args.seed)

    # Build unified human candidate pool: (context, human_para, domain_tag)
    human_items: list[tuple[str, str, str]] = []
    for ctx, para in ACADEMIC_SEED_PASSAGES:
        human_items.append((ctx, para, "academic_seed"))

    for ctx, para in load_local_human_dir(args.local_human_dir):
        if is_clean_human_target(para):
            human_items.append((ctx, para, "local_owned"))

    csl_items = load_csl_academic_corpus(max_items=max(400, args.sft_count + args.dpo_seed_count + args.bench_count + 160), seed=args.seed)
    human_items.extend(csl_items)

    for txt in hc3_human_texts:
        for ctx, para in split_paragraphs_safe(txt, min_len=140, max_len=560):
            if is_clean_human_target(para):
                human_items.append((ctx, para, "hc3_clean"))

    # Deduplicate by hash and exclude preserved benchmark texts
    seen_hashes: set[str] = set(preserved_hashes)
    dedup_items: list[tuple[str, str, str]] = []
    for ctx, para, tag in human_items:
        h = _doc_hash(para)
        if h not in seen_hashes:
            seen_hashes.add(h)
            dedup_items.append((ctx, para, tag))

    # Reserve academic seeds in benchmark first so benchmark tests rigid numbers/citations/equations
    academic_items = [x for x in dedup_items if x[2] == "academic_seed"]
    csl_pool = [x for x in dedup_items if x[2].startswith("csl_")]
    hc3_pool = [x for x in dedup_items if x[2] not in ("academic_seed",) and not x[2].startswith("csl_")]
    rng.shuffle(csl_pool)
    rng.shuffle(hc3_pool)
    other_items = csl_pool + hc3_pool

    bench_needed = 0 if preserved_bench_items else args.bench_count
    needed_total = args.sft_count + args.dpo_seed_count + bench_needed + 80
    # Over-sample before BGE+NLI asymmetry filtering
    candidate_pool = academic_items + other_items[: max(int(needed_total * 1.45), needed_total + 120)]
    print(f"[Corpus] Candidate human items before AI-style synthesis & NLI filter: {len(candidate_pool)}")

    # 2. Synthesize synonymous AI-styled inputs
    terms = cfg.get("protected_terms", [])
    human_texts_only = [p for _, p, _ in candidate_pool]
    if args.teacher_mode in ("llm", "hybrid"):
        llm_limit = args.max_llm_items if args.max_llm_items > 0 else len(human_texts_only)
        llm_limit = min(llm_limit, len(human_texts_only))
        ai_llm_part = llm_synthesize_ai_batch(
            human_texts_only[:llm_limit],
            model_name=cfg["models"]["base_model"],
            fallback_model=cfg["models"].get("fallback_base_model"),
            backend=args.backend,
            terms=terms,
        )
        ai_candidates = ai_llm_part + [""] * (len(human_texts_only) - llm_limit)
        if args.teacher_mode == "hybrid":
            ai_candidates = [
                a if a.strip() else rule_synthesize_ai_style(h, rng)
                for a, h in zip(ai_candidates, human_texts_only)
            ]
    else:
        ai_candidates = [rule_synthesize_ai_style(h, rng) for h in human_texts_only]

    # 3. Filter pairs strictly with PlaceholderGuard + BGE + Bidirectional NLI (Review 1.1)
    bge_min = float(cfg["thresholds"]["bge_similarity_min"])
    entail_min = float(cfg["thresholds"]["nli_entailment_min"])
    contra_max = float(cfg["thresholds"]["nli_contradiction_max"])

    # Step 3a: rigid token filter (CPU)
    rigid_kept_idx: list[int] = []
    for idx, (h_txt, ai_txt) in enumerate(zip(human_texts_only, ai_candidates)):
        if not ai_txt or len(ai_txt.strip()) < 80:
            continue
        if check_rigid_tokens(h_txt, ai_txt, terms=terms, forbid_hallucinated=True).passed:
            rigid_kept_idx.append(idx)
    print(f"[Corpus] Passed rigid token bidirectional check: {len(rigid_kept_idx)}/{len(candidate_pool)}")

    # Step 3b: BGE semantic similarity (GPU -> free)
    bge_scorer = BgeSimilarityScorer(cfg["models"]["embedding_model"])
    bge_sims = bge_scorer.similarity_batch(
        [human_texts_only[i] for i in rigid_kept_idx],
        [ai_candidates[i] for i in rigid_kept_idx],
    )
    del bge_scorer
    free_gpu_memory()

    bge_kept_idx = [i for i, sim in zip(rigid_kept_idx, bge_sims) if sim >= bge_min]
    bge_sim_map = {i: sim for i, sim in zip(rigid_kept_idx, bge_sims)}
    print(f"[Corpus] Passed BGE >= {bge_min}: {len(bge_kept_idx)}/{len(rigid_kept_idx)}")

    # Step 3c: Bidirectional NLI entailment (GPU -> free)
    nli_scorer = BidirectionalNliScorer(cfg["models"]["nli_model"])
    nli_results = nli_scorer.score_batch(
        [human_texts_only[i] for i in bge_kept_idx],
        [ai_candidates[i] for i in bge_kept_idx],
        entail_min=entail_min,
        contra_max=contra_max,
    )
    del nli_scorer
    free_gpu_memory()

    verified_pairs: list[dict[str, Any]] = []
    for i, nli_r in zip(bge_kept_idx, nli_results):
        if not nli_r.passed:
            continue
        ctx, h_txt, tag = candidate_pool[i]
        ai_txt = ai_candidates[i]
        # Skip degenerate identity copies where teacher didn't actually change phrasing
        if ai_txt.strip() == h_txt.strip():
            ai_txt = rule_synthesize_ai_style(h_txt, rng)
        verified_pairs.append(
            {
                "id": f"pair_{_doc_hash(h_txt)}",
                "domain": tag,
                "context": ctx,
                "source_para": ai_txt,
                "human_ref": h_txt,
                "bge_sim": round(bge_sim_map[i], 4),
                "nli_entail": nli_r.bidirectional_entail,
                "nli_contra": nli_r.max_contradiction,
            }
        )

    print(f"[Corpus] Verified factual parallel pairs (Rigid+BGE+BiNLI): {len(verified_pairs)}")

    # Ensure benchmark receives preserved test set if given, else academic_seed + clean items
    if preserved_bench_items:
        benchmark_items = preserved_bench_items
        remaining = list(verified_pairs)
        rng.shuffle(remaining)
    else:
        bench_academic = [x for x in verified_pairs if x["domain"] == "academic_seed"]
        bench_other = [x for x in verified_pairs if x["domain"] != "academic_seed"]
        rng.shuffle(bench_other)

        bench_need_other = max(0, args.bench_count - len(bench_academic))
        benchmark_items = (bench_academic + bench_other[:bench_need_other])[: args.bench_count]
        remaining = bench_other[bench_need_other:]

    sft_items = remaining[: args.sft_count]
    dpo_items = remaining[args.sft_count : args.sft_count + args.dpo_seed_count]
    proxy_extra_items = remaining[args.sft_count + args.dpo_seed_count :]

    # Enrich proxy_labels strictly from non-benchmark/non-DPO academic pairs (zero data leakage!)
    for item in proxy_extra_items[:120]:
        proxy_records.append(
            {"text": item["human_ref"], "label": 0, "soft_label": 0.0, "weight": 1.0, "source": "csl_human_clean"}
        )
        proxy_records.append(
            {"text": item["source_para"], "label": 1, "soft_label": 1.0, "weight": 1.0, "source": "csl_ai_styled"}
        )

    rng.shuffle(proxy_records)

    # Save outputs
    sft_path = data_dir / "sft_train.jsonl"
    dpo_seed_path = data_dir / "dpo_seeds.jsonl"
    bench_path = data_dir / "benchmark_test.jsonl"
    proxy_path = data_dir / "proxy_labels.jsonl"
    ref_path = data_dir / "reference_corpus.jsonl"

    use_ph = bool(cfg.get("use_placeholder_training", False))
    ph_aligned_count = 0
    with open(sft_path, "w", encoding="utf-8") as f:
        for item in sft_items:
            msg_src, msg_tgt, mapping, ph_ok = (item["source_para"], item["human_ref"], {}, True)
            if use_ph:
                m_src, m_tgt, mapping, ph_ok = align_placeholders_pair(
                    item["source_para"], item["human_ref"], terms=terms
                )
                if not ph_ok:
                    continue
                msg_src, msg_tgt = m_src, m_tgt
            ph_aligned_count += 1
            row = {
                "id": item["id"],
                "context": item["context"],
                "source_para": item["source_para"],
                "human_ref": item["human_ref"],
                "masked_source_para": msg_src,
                "masked_human_ref": msg_tgt,
                "placeholder_mapping": mapping,
                "messages": build_messages(
                    source_para=msg_src,
                    target_para=msg_tgt,
                    context=item["context"],
                    use_placeholders=use_ph,
                ),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with open(dpo_seed_path, "w", encoding="utf-8") as f:
        for item in dpo_items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    if not preserved_bench_items:
        with open(bench_path, "w", encoding="utf-8") as f:
            for item in benchmark_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(proxy_path, "w", encoding="utf-8") as f:
        for rec in proxy_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with open(ref_path, "w", encoding="utf-8") as f:
        for item in sft_items + dpo_items + benchmark_items:
            f.write(json.dumps({"id": item["id"], "text": item["human_ref"]}, ensure_ascii=False) + "\n")

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "candidate_pool": len(candidate_pool),
        "rigid_kept": len(rigid_kept_idx),
        "bge_kept": len(bge_kept_idx),
        "verified_parallel_total": len(verified_pairs),
        "sft_train_count": ph_aligned_count,
        "dpo_seeds_count": len(dpo_items),
        "benchmark_test_count": len(benchmark_items),
        "proxy_labels_count": len(proxy_records),
        "use_placeholder_training": use_ph,
    }
    stats_path = resolve_path(cfg["paths"]["reports_dir"], PROJECT_ROOT) / "corpus_prep_summary.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Corpus] Summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
