# Sinphony Paper V6.3 全量审计整改与训练计划

> ⚠️ **历史文档提示（Superseded）**：本计划文档记录早期 `V6.3` 方案，已被后续 [V6_5_VERIFICATION_REPORT.md](V6_5_VERIFICATION_REPORT.md) 与 [V6_6_VERIFICATION_REPORT.md](V6_6_VERIFICATION_REPORT.md) 取代。当前生产默认权重严格维持 **`V5 Clean`（`HOLD_DEFAULT_V5`）**。
>
> 目标：逐条彻底关闭 `V6_2_AUDIT_REPORT.txt` 中的 **全部 7 项 P0/P1 问题（A1–A7）与 6 项 P2/P3 问题（B1–B6）**，在严格零泄漏（blind + val 精确哈希 + 30 字子串重叠 = 0）的前提下，构建真正零重复的跨学科高质量训练集，完成 **SFT → Margin-Guarded DPO → BF16 GGUF（Q8_0 / Q6_K）** 全链重训，并通过官方腾讯朱雀 9 篇封印盲测 **7 项晋级硬门槛**（含新增英文零容忍门禁与 NLI 反退化否决门禁）。

---

## 一、V6.2 审计问题逐项闭环对照（A1–A7 & B1–B6）

| 审计编号 | 严重级别 | V6.2 原问题 | V6.3 代码与数据闭环整改 |
|---|---|---|---|
| **A1** | P0 | 非 CS 变体任务复用相同缓存键与 prompt，导致 SFT 121 条重复、DPO 53 条重复 | `scripts/31_build_v61_deep_sft_dpo.py` 通过 `VARIANT_DIRECTIVES` 为每个变体注入差异化视角指令与不同 `(temperature, top_p)` 组合（`0.88/0.94/0.98/0.92/...`）及 `【原文（重构变体 #k）】` 用户头，缓存键由 `messages + temperature + top_p + max_tokens` 哈希确定（实测 5,273 对无碰撞）；SFT/DPO 输出前执行**规范化文本硬去重**。V6.3 实测：**消息级唯一 SFT 880/880、DPO 530/530（0 重复）**；内容级口径同步披露：**SFT 唯一 chunk = 397（唯一 assistant = 413、32 篇文档）**，**DPO 唯一任务 = 495（唯一 chosen = 285、31 篇文档）**；非 CS 四科消息级唯一 ≥ 75（内容级唯一 chunk 为 23–39，受 33 篇基线语料物理规模限制）。 |
| **A2** | P0/P1 | 代码 BGE 上限被放宽到 `0.992`，与 V6.1 文档 `0.958` 矛盾且缺少分布记录 | **正式修订 SFT BGE 窗口为 `[0.85, 0.980]`**（较 V6.1 `0.958` 修订放宽 0.022、较 V6.2 `0.992` 收紧 0.012，彻底剔除 `>0.980` 的近逐字微调对；详见第二节说明）；`stage2_sft_summary.json` 输出 `bge_distribution`（`le_0958 / 0958_to_0965 / 0965_to_0980 / gt_0980 / max`）与完整 `gate_constants`。V6.3 实测：均值 **`0.9566`**，最大 **`0.9800`**，`>0.980` 为 **0**，`<=0.958` 占 **42.5%（374/880）**。 |
| **A3** | P1 | SFT 499（目标 750–900）与 DPO 420（目标 480–560）未达标仍继续训练 | 新增 `--strict-target-gate` 硬门禁模式：若 `meets_target_range=false`、消息级重复非零或非 CS 消息唯一配额不足，Phase 1 非零退出阻断训练。V6.3 实测：**SFT 880 ∈ [750, 900]**（最终过滤调用 `--target-sft-max 880`）、**DPO 530 ∈ [480, 560]**，均 `meets_target_range=true`。 |
| **A4** | P1 | 盲测 2 处输出凭空新增源文未出现的英文缩写/译名（`(GAN)/(A-GCN)/(A-AGCN)`、`conversion loss`）且被现有门禁放行 | 在 `src/auto_deaigc_engine.py` 实现 `find_hallucinated_english_tokens()` 与 `has_hallucinated_english_tokens()`（Step 1 已升级：支持 Unicode 连字符归一化、复数/词形容忍如 `ResNet->ResNets`、独立 2 字母全大写缩写 `AI/ML/RL` 检出与空 `source` fail-close），在 `scripts/release_deaigc.py` 接入**推理硬门禁**，在 `scripts/31_build_v61_deep_sft_dpo.py` 中矿出 45 个含新增英文的 V6 失败任务作为 DPO 负例，并在 `scripts/30_eval_v6_blind_benchmark.py` 内建为硬门槛 `hallucinated_en_paras == 0`。 |
| **A5** | P1 | V6 失败负例仅 78/160，且 55%（43/78）满足 `p_v6_out <= p_chosen` 却缺乏来源细分 | 扩大 V6 GGUF 多温度探索采样（840 任务 1,590 次尝试，均值 1.88 次/任务），矿出 **171 个失败任务（170 严格 + 1 扩展）**，按 **`210` 保守微调 + `160` V6 真实失败（159 严格 + 1 扩展）+ `160` 原始强 AI = `530` 对**配比。`v6_negative_health` 按子桶（`v6_quality_defect=144`、`v6_high_ai_residual=15`、`v6_extended_residual=1`）输出；`v6_le_chosen_count = 106/160 (66.3%)` 全属严格规则缺陷项（`v6_le_chosen_non_strict_count = 0`）——注：该偏高比例被独立审计列为 V6.3 较 V6.2 回退的重点嫌疑，将在 V6.4 清洗。 |
| **A6** | P1 | 朱雀报告将复跑缓存命中误报为“实测消耗 0 tokens”，隐去首轮 45,127 tokens 真实消耗 | `src/zhuque_client.py` 与 `scripts/30_eval_v6_blind_benchmark.py` 明确区分 **`session_billed_tokens`（本次新计费）**、**`cached_original_tokens`（缓存命中条目首轮实际计费）** 与 **`total_evaluated_tokens`（整轮覆盖总计费）**，并在 Markdown 与 JSON 报告中并列呈现。 |
| **A7** | P1/P2 | 盲测报告将“0% 持平按 confidence 胜出”混称 `wins=5`，且 NLI 矛盾从 0.0051 翻倍至 0.0102 无否决门禁 | 盲测报告并列输出 **`strict_pct_wins / losses / ties`** 与 `conf_tiebreak_wins`（并修复 `conf==0.0` 时 `or 1.0` 隐患）；新增 **Gate 4b NLI 防崩溃硬门禁**（`nli_mean <= 0.009` 且 Gate 4 `<= 0.015`，同时输出 vs V5 比值与段级 `p95` 作为防退化警戒），叠加 `hallucinated_en_paras == 0`、`spurious_cjk_spaces == 0`、`0.00% 达标 ≥ 8/9`。 |
| **B1** | P2 | 缺少运行参数快照，无法追溯 CLI 参数与超参口径 | Phase 1 自动写入 `reports/v63/run_manifest.json`（Step 1 已补齐完整 `argv`、`git_head/git_dirty`、`script_sha256`、`latest_effective_run_by_phase`）；`02_train_sft.py` 与 `06_train_dpo.py` 写入完整 `data_sha256`、`git_head/dirty`、全量超参及 TRL 实际生效/丢弃字段（不再将 TRL 1.19.0 丢弃的 `max_prompt_length` 伪记为生效项）。 |
| **B2** | P2 | `release_deaigc.py` 输出 QA 中 `release_version` 硬编码为 `v1.5-V5-zhuque-closed-loop` | `release_deaigc.py` 新增 `infer_model_version()` 自动推断 `model_version`（如 `v6.3`，未知权重返回 `unknown` 而非默认 `v5`），并同步写入 `release_version`、`model_version`、`pipeline_gate_version` 与 `pipeline_code_sha256`。 |
| **B3** | P2 | `_clean_cjk_spacing` 未覆盖全角标点后接半角括号/数字/圈号（如 `。 (1)`、`。 ②`），且统计口径不一致 | 在 `src/auto_deaigc_engine.py` 统一实现 `clean_cjk_punc_spacing()` 与 `has_spurious_cjk_punc_space()`（Step 1 已同步覆盖全角标点**前置与后置**多余空格）；Stage 1/2/3 与 Phase 4/盲测统一口径。 |
| **B4** | P2 | Stage 1 `train_chunks_before_filters` 排除 duplicate 易误读；`--from-chunks` 缺源哈希 provenance | `stage1_corpus_summary.json` 明确区分 `raw_input_records_total`（2,154）、`train_chunks_after_dedup_before_quality_filters`（1,670）、`train_chunks_total`（956），记录 `from_chunks_sources`（Step 1 已升级为完整 64 位 SHA-256）及实际 `non_cs_min_chars=105 / non_cs_min_sentences=2` 放宽阈值。 |
| **B5** | P2 | `phase4_verification.json` 缺少可复现生成脚本，定性指标无法自动重算 | 新增 `scripts/32_run_phase4_verify.py`（Step 1 已修复 fail-open：`--arm-dir` 缺失/无 QA/定性失败一律 `all_phase4_gates_passed=False` 且非零退出，写入完整 `code_sha256`、`pipeline_code_sha256`、`arm_qa_sha256` 与 `git_dirty`，并由 `30_eval` Gate 7 严格核验哈希一致性）。 |
| **B6** | P3 | 旧日志文案 `[V6.1 Synth]` 残留；Stage 3 计数字段未区分 attempts vs distinct tasks | 日志前缀改为动态 `[prefix.upper() ...]`；Stage 3 明确区分 `v6_eligibility_flags_attempts` 与 `failure_types_distinct_tasks`、`v6_le_chosen_strict_defect_count` vs `v6_le_chosen_non_strict_count`。 |

---

## 二、SFT BGE 窗口正式修订说明（`[0.85, 0.980]` 消融依据）

在 V6.1 计划中曾设定 `0.85 <= BGE <= 0.958`，但在中文学术论文「等长（`0.85–1.18`）+ 占位符 100% 锁定 + 高 NLI 蕴含（`>= 0.45`）+ 强事实一致」约束下：

1. **V6 的真正问题不在 `0.958–0.980`，而在 `>0.980` 堆积**：V6 原始 SFT 中 **65.8%（964/1,466）样本 `BGE > 0.980`**（中位 `0.9873`），导致模型退化为极保守同义词微调；
2. **V6.2 放宽到 `0.992` 过度宽松**：导致 `499` 条中 `377` 条 `>0.965` 且上限高达 `0.9917`，但若硬砍在 `0.958`，等长+高 NLI 的优质重排样本会被误杀过半（例如在 V6.3 实际过滤中，即使上限设为 `0.980`，仍有 **`1,802` 条**因 `BGE > 0.980` 被剔除；最终入选的 880 条中 **`374` 条 ≤ 0.958**、**`126` 条 ∈ (0.958, 0.965]**、**`380` 条 ∈ (0.965, 0.980]**，**0 条 > 0.980**）；
3. **协同约束确保深改写而非微调**：V6.3 在 BGE `[0.85, 0.980]` 基础上叠加 **`13-gram copy_ratio <= 0.22`**（实测均值仅 **`0.0563`**）与 **`bigram_jaccard <= 0.55`**（实测均值 **`0.4006`**），因此即使是 `(0.965, 0.980]` 区间样本也必须实现深层句式重组，同时保持极高语义忠实度（实测 `sft_mean_bge = 0.9566`、`sft_mean_nli_entail = 0.9181`、`sft_mean_nli_contra = 0.0070`）。

---

## 三、V6.3 训练与评测超参配置

### Phase 1（数据构造，已完成）
- **SFT**：`data/v63/v63_sft_train.jsonl` — **880 条唯一消息样本**（0 重复；内容级：**397 唯一 chunk / 413 唯一 assistant 目标 / 32 篇训练文档**，33 篇中 `cs_app_9f3a97bfd8` 的 6 个 chunk / 25 条 raw 合成全部在质量过滤中被淘汰；0 blind/val 泄漏；标点后空格 0，另有 1 条 `masked_human` 含 3 处标点前置空格已纳入 B3 升级检出）
  - 块长放宽说明：prepare 阶段对稀缺非 CS 学科采用 `non_cs_min_chars=105`、`non_cs_min_sentences=2`（CS 保持 `140` 字 / `3` 句），956 个训练块中含 31 个 `<140` 字非 CS 块（进入 SFT 69 行 / 19 唯一块）。
  - 学科分布（消息唯一 / 唯一 chunk）：`ai_top_journal=336 (185)`、`cs_app=193 (97)`、`finance_esg=106 (39)`、`data_mining=92 (23)`、`psychology=78 (29)`、`mgmt_mkt_ecom=75 (24)`
- **DPO**：`data/v63/v63_dpo_train.jsonl` — **530 对唯一三元组**（0 重复；**495 唯一任务 / 285 唯一 chosen / 31 篇训练文档**；0 blind/val 泄漏）
  - 负例配比：`conservative_mild=210`、`v6_real_failure=160`（159 严格 + 1 扩展）、`raw_strong_ai=160`

### Phase 2（本地 QLoRA 重训 + GGUF 导出）
- **SFT（`scripts/02_train_sft.py`）**：`epochs=1.5`（165 steps）、`lr=2e-4`、`effective_batch_size=8`、`max_seq_length=672`、`seed=42` -> 实测 `train_loss=0.7689`、`peak_vram_gb=4.007`、`elapsed_sec=1499.18s`
- **DPO（`scripts/06_train_dpo.py`）**：双适配器 SFT 参考锚定 + `_WddmSafeDPOTrainer`（在 `compute_ref_log_probs` 每步后显式清理 CUDA 缓存，根治 Windows WDDM `max_split_size_mb:64` 下的 VRAM 分页降速），`epochs=1.0`、`beta=0.15`、`lr=4e-6`、`target_margin_stop=2.8`、`min_steps=35`、`patience=2`、`save_steps=25` -> 实测在 **step 84** 由 Margin Guard 提前收敛停止（`stopped_margin=3.6168`、`train_loss=0.3243`、`peak_vram_gb=4.162`、`elapsed_sec=935.97s`）
- **GGUF 导出（`scripts/export_v5_gguf.py`）**：基于本地 `.cache/qwen3_4b_bf16_base` 全精度 BF16 融合并导出 `checkpoints/gguf_v63/sinphony_qwen3_4b_v63_Q8_0.gguf`（4,082.12 MB）与 `Q6_K`（3,153.10 MB）

### Phase 3 & Phase 4（盲测实测、V6.2 对照与晋级判定）
- 9 篇封印跨学科盲测（`--engine local --mode deep --local-backend llama_cpp --no-fact-check`）：
  - **注（P1-1 公平性披露）**：原 V6.3 三臂报告中 V5/V6 复用 12-16 旧管线缓存，与 12-21 新门禁生成的 V6.3 存在管线版本差异（定性 `0/0` 与耗时混合了管线升级贡献）；因此已另行在同一代码快照（`--unified-fair`）下重跑 V5 / V5+V6Proxy / V6 / V6.2 / V6.3 全量同管线公平基线（见第四节）。
- **朱雀计费透明度（A6）**：V6.3 首轮新增调用 9 篇实耗 **`44,225` tokens**（AI `43,691` + V5 `44,436` + V6 `44,177` 命中缓存原计费 `132,304` tokens），折合 36 篇次全量评估原始 tokens = **`176,529`**。
- **核心对比结论（含 V6.2 对照）**：
  - 腾讯朱雀均值：AI 原稿 `28.25%` → V5 `4.33%` → V6 `7.53%` → V6.2 **`3.02%`** → **V6.3 `3.47%`**。V6.3 均值优于 V5（`-0.86 pp`，严格 1 胜 / 7 平 / 1 负），但**弱于 V6.2（`+0.45 pp`，严格 1 胜 / 6 平 / 2 负：胜 `blind_09`，负 `blind_03` 与 `blind_07`）**；
  - 语义与质量指标：BGE **`0.9634`**（高于 V5 `0.9609`，低于 V6.2 `0.9685` / V6 `0.9733`）、NLI 双向矛盾篇均 **`0.0067`** / 段中位 **`0.0017`** / `p95=0.0309`（较 V6.2 `0.0102` 显著修复并低于 `0.009` 防崩溃线，但篇均高于 V5 `0.0051` 约 +31.4%）、刚性数据锁 **`100.00%`**、排版泄露 **`0`**；历史口径定性扫描（新增英文 / 标点后空格）：V5 `2/5`、V6 `2/53`、V6.2 `2/2`（另前置空格 3 段）、V6.3 `0/0`（含新门禁贡献，同管线对照见第四节）；
  - 0.00% 达标篇数：**`7 / 9`**（`blind_03 cs_app = 4.50%`、`blind_07 mgmt_mkt_ecom = 26.75%`；其余 7 篇全部 0.00%）；
  - Phase 4 可复现验证（`scripts/32_run_phase4_verify.py`）：已按 `P1-7` 修复 fail-open 与哈希溯源。
- **最终门禁判定**：9 项硬门禁通过 **8 / 9**（Gate 2 `0.00% 达标 ≥ 8/9` 为 `False`，实测 `7/9`），严格输出 **`KEEP_V5_DEFAULT_REVIEW_V63`**，**不替换默认 V5 权重**，将 V6.3 归档为「数据缺陷已显著收敛、效果未超 V6.2 且未达晋级线」的实验候选权重。

---

## 四、同管线公平对照复测（Step 1 工程底座整改实证）

为彻底消除 `V6_3_AUDIT_REPORT.txt` 指出的 **`[P1-1]` 管线版本混杂**（原报告中 V5/V6 复用 12-16 旧管线缓存、V6.3 使用 12-21 新门禁），在完成 `P1-1 / P1-2 / P1-6 / P1-7 / P2-1 / P2-2 / P3-1` 底座整改后，使用**完全一致的当前代码快照**（`pipeline_gate_version=v6.3.1-en-v2-cjkspace-v2`，`pipeline_code_sha256=3543a5b9baf0c4352c8f716cda134cdcca9f0642094b75dad97dbda78262d322`）与 `--zhuque-cache-only`（**0 付费 API 调用**），在同机重跑全部 5 臂（新增 `V5+V6P` 消融臂拆解 Proxy 贡献）：

- 产物：`reports/v63/v63_unified_fair_report.md`、`docs/benchmarks/v63_unified_fair_ab_summary.json`、`reports/v63/phase4_verification_unified.json`
- 零泄漏全口径审计：`V6` 8 个训练/中间文件 blind 429 哈希 / 64,794 个 30 字 n-gram = `0`、val 443 哈希精确 = `0`（`v6_synth_raw.jsonl` 显式 `split=val` 168 条除外）；`V6.3` 8 个文件活跃训练集相对 blind + val（443 哈希 + 61,033 n-gram）重叠 = `0`（废弃 `v63_synth_raw.jsonl` 1 条 6 汉字短双语术语碰撞已硬断言未进入活跃集）
- Phase 4 严格门禁（Gate 7）：**`True`**（全量单测 `38 passed, 0 failed`、隐私门禁 `89` 源文件 `0` 违规、`pipeline_code_sha256` 与 `arm_qa_sha256=47d7e69a...` 全匹配）

| 指标（同管线 9 篇盲测，0 朱雀新增调用） | V5（V5+V5P） | V5+V6P（消融） | V6（V6+V6P） | V6.2（V6.2+V6P） | V6.3（V6.3+V6P） |
|---|---:|---:|---:|---:|---:|
| 改写覆盖段数 / 121 | 69 / 121 | 66 / 121 | 88 / 121 | 86 / 121 | 82 / 121 |
| 高风险段原样保留数（`kept_original`） | 11 | 7 | 6 | 3 | 3 |
| BGE 语义保真度均值 | 0.9620 | 0.9635 | 0.9751 | 0.9656 | 0.9662 |
| NLI 双向矛盾（篇均 / 中位 / p95 / 最大） | 0.0095 / 0.0015 / 0.0338 / 0.1993 | 0.0071 / 0.0019 / 0.0198 / 0.1900 | 0.0076 / 0.0023 / 0.0230 / 0.1867 | 0.0098 / 0.0022 / 0.0312 / 0.2019 | **0.0062 / 0.0017 / 0.0151 / 0.1053** |
| NLI 防崩溃（≤0.009） / 防退化警戒（≤0.0109） | FAIL / OK | PASS / OK | PASS / OK | FAIL / OK | **PASS / OK** |
| NLI > 0.05 异常段数 | 2 | 1 | 2 | 4 | 2 |
| **门禁前原始候选幻觉英文（候选数 / 总数，段数）** | 20/295 (6.78%, 17段) | 15/309 (4.85%, 12段) | 3/343 (0.87%, 3段) | 8/342 (2.34%, 4段) | 7/339 (2.06%, 4段) |
| **门禁后最终输出定性（幻觉英文段 / 标点空格段）** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** | **0 / 0** |
| 代理风险均值（原文 → 改写后） | 0.3398 → 0.1266 | 0.3255 → 0.1218 | 0.3255 → 0.0956 | 0.3255 → 0.1030 | 0.3255 → 0.1072 |
| 单篇平均耗时（同代码/同机器） | 83.6s | 88.1s | 74.2s | 78.8s | 79.8s |

**同管线拆解结论（清晰区分「管线收益」与「权重收益」）**：
1. **管线升级贡献**：统一新门禁后，**五臂最终输出定性扫描全部收敛为 `0 / 0`**（100% 拦截全部门禁前幻觉英文候选），且五臂单篇耗时收敛至 `74.2s–88.1s`（说明旧报告中 V6.3 `0/0` 与耗时缩减主要由管线升级贡献，而非单纯权重优势）。
2. **权重与 Proxy 真实差异**：
   - **Proxy 消融（`V5` vs `V5+V6P`）**：同为 V5 权重，切换至 V6 Proxy 后，高风险 `kept_original` 从 `11 → 7`，NLI 均值 `0.0095 → 0.0071`（`p95 0.0338 → 0.0198`），说明 V6 Proxy 选优更稳健；
   - **幻觉英文原生倾向（门禁前）**：V6（`0.87%`）< V6.3（`2.06%`）< V6.2（`2.34%`）<< V5（`6.78%`），V6.x 权重原生英文幻觉率较 V5 下降约 3 倍，但未归零，仍依赖推理硬门禁兜底；
   - **语义忠实度与风险权衡**：同管线下 **V6.3 取得五臂最低 NLI 矛盾（`0.0062` / `p95=0.0151` / `max=0.1053`）** 且高风险回退降至 `3` 段，但改写后代理风险均值 `0.1072` 略高于 V6.2（`0.1030`）与 V6（`0.0956`）——与 `[P1-5]` 诊断一致（V6.3 DPO 中 `66.3%` 的 V6 负例 `p_v6 <= p_chosen`，偏保守），为下一步 V6.4 清洗 DPO 负例占比与扩样兜底提供直接基线。
