# Sinphony Paper `v6.5.0` 独立学术保真突破、零残留 V6.5 模型重训与 GitHub Issues #1/#2 工程修复验证报告（`HOLD_DEFAULT_V5`）

> 本报告记录 `v6.5.0` 的三大核心交付：
> 1. **零过拟合管线保真突破**（确定性结巴词/杂糅病句硬门禁 + 100% 通用 CoT-before-Verdict `deepseek-chat` 事实守卫 + 紧致/多样双温洗指纹校准 + 深度候选扫描），使生产默认 `--engine cascade --mode deep --with-fact-check` 在**完全冻结的异构独立 `deepseek-reasoner`（4096 tok）审稿审计**下，事实准确率从 `v6.4.3` 的 **`54.7%`（V5）/ `57.5%`（V6.4-ckpt50）** 飙升至 **`72.9%`（V5）/ `82.9%`（V6.4-ckpt50）/ `86.3%`（V6.5）**，全清洁率从 **`53.3% / 51.7%`** 飙升至 **`71.4% / 82.9% / 84.9%`**；
> 2. **零 `P2-2` 遗留 V6.5 数据集与重训模型**（`scripts/34_build_v65_clean_sft_dpo.py`：`0` 条 `<140` 字、`0` 条 `<3` 句、`33/33` 篇全覆盖、`0` 条非 strict 负例、`51.0%` 非 CS DPO 覆盖、`100` 对忠实度/流畅度难负样本、`0` 盲测与验证集泄漏），在冻结同管线下将独立 `deepseek-reasoner` 事实准确率再推高至 **`86.3%`**（领先同管线 `V5` **`+13.4pp`**、领先同管线 `V6.4-ckpt50` **`+3.4pp`**），门禁前幻觉英文候选率降至 **`0.36%`（2/549）**；
> 3. **GitHub Issues #1 & #2 真实部署 Bug 全量闭环修复**（Windows PowerShell 5.1 UTF-8 BOM / `$LASTEXITCODE` / `uv --index-strategy unsafe-best-match`、HuggingFace 模型缓存优先 `local_files_only=True` 秒加载 + 镜像自动回退、Phase 3 零吞吐折损逐段实时进度反馈），全量单测 **`46/46` 通过**、隐私门禁 **`0` 违规（100 文件）**。
>
> **治理立场**：后续使用新腾讯朱雀 API 额度对完全相同的冻结产物（`V5` vs `V6.5`，18 篇，消耗 `88,505` tokens，零重跑）补测官方朱雀后，**`V6.5` 以 `2.27%` 均值（`7/9` 篇 `0.00%`、软置信度 `0.0962`）大幅击败同管线 `V5` 的 `8.05%`（`6/9` 篇 `0.00%`、软置信度 `0.1337`）并通过 Gate 1**；但 `0.00%` 篇数为 `7/9`（仅差 1 篇未达 Gate 2 `≥8/9`，两篇非零均集中在缺语料的经管 `15.38%` 与心理学 `5.03%`），且独立 `deepseek-reasoner` Gate 8（`86.3%`）虽跃升 `+31.6pp` 仍低于 `97%` 硬阈值，因此生产默认权重**继续严格保持 `HOLD_DEFAULT_V5`（`V5 Clean`）**。

---

## 一、`v6.5.0` 核心架构升级与 Issues #1/#2 工程修复

### 1. 管线学术保真升级（100% 通用，零盲测专有词）
- **确定性结巴词 / 杂糅病句硬门禁（`src/auto_deaigc_engine.py` `has_word_stutter_or_broken_syntax`）**：拦截本地 4B 偶发的相邻重复词（如“系统系统”）、介词桥接重复（如“模型中模型”）及典型杂糅残句（放行合法成语如“一一对应”“方方面面”及原文已存在片段），全链路接入 `release_deaigc.py` 候选筛选、Phase 4b 外科精修与 Phase 5b 闭环洗指纹。
- **100% 通用 CoT-before-Verdict 事实守卫（`src/fact_guard.py`）**：要求运行期 `deepseek-chat` 在输出布尔字段前先输出 `"diffs"` 逐项比对数值、对象、限定语气、概念外延与语法，在 20 条独立审稿检出的历史疑难缺陷样本上将召回率由 `0%` 提升至 **`85.0% (17/20)`**，同时与独立 Gate 8 审稿模型 `deepseek-reasoner` 保持 **100% 异构独立**（不同模型家族、不同提示词、不同缓存）。
- **Phase 3 紧致+多样双温校准 & 深度候选扫描（`scripts/release_deaigc.py`）**：在不增加单段总采样数的前提下，将本地洗指纹拆分为紧致高保真采样（`T=0.62–0.65, top_p=0.88, rep_pen=1.05`）与多样化重构采样（`T=0.78–0.82`），并将 Phase 4 事实守卫候选扫描深度扩至 `10`。

### 2. GitHub Issues #1 & #2 真实部署 Bug 修复（零吞吐/零效果折损）
- **Windows PowerShell 5.1 安装脚本修复（`scripts/setup_windows_uv.ps1`，关闭 Issue #2 及 Issue #1 附带安装问题）**：
  - 统一以 **UTF-8 with BOM（`EF BB BF`）** 编码存储，通过 Windows 原生 PowerShell 5.1 `Parser::ParseFile` 实测（`setup_windows_uv.ps1 / launch_sinphony.ps1 / run_deaigc.ps1` 全部 `errors=0`）；
  - 改用 `$ErrorActionPreference = "Continue"` + `Invoke-Checked` 每步显式校验 `$LASTEXITCODE`，防止 PS 5.1 将 `uv venv` 的正常 stderr 误判为终止错误，也防止失败后继续执行；
  - `[3/4]` 锁定依赖安装增加 `--index-strategy unsafe-best-match`，根治 PyTorch `cu128` 源与 PyPI 的 `idna==3.20` 解析冲突。
- **HuggingFace 模型缓存优先秒开（`src/runtime.py`、`src/metrics.py`、`src/local_llm_backend.py`，关闭 Issue #1 问题 1）**：
  - 新增 `is_hf_repo_cached()` 与 `load_hf_with_cache_first()`，统一覆盖 `AutoTokenizer` / `AutoConfig` / `AutoModelForCausalLM` / `FastLanguageModel` / `BgeSimilarityScorer` / `BidirectionalNliScorer` / `ProxyDetectorScorer` / `FluencyPerplexityScorer` 及本地 `PeftModel`；
  - 已缓存模型优先 `local_files_only=True` **0 联网请求秒开**；仅缺失时才联网下载（`HF_HUB_ETAG_TIMEOUT=10`）并自动回退至 `https://hf-mirror.com`，权重与计算路径逐比特不变。
- **Phase 3 零折损逐段实时进度反馈（`src/local_llm_backend.py`、`scripts/release_deaigc.py`、`app/sinphony_server.py`，关闭 Issue #1 问题 5）**：
  - 完整保留 `llama_cpp` `chunk_size=8` 与 `parallel_slots=4` 连续批处理队列饱和度，通过零阻塞 `on_request_done` 回调在固定槽位 `output_slots[r_idx][seq_k]` 保持精确输出序，每完成一段实时打印 `Local V5 processed {done}/{total} paras`；权重就绪即输出 `Local V5 model ready`，前端进度条立即由 `48%` 推进至 `49%` 并逐段平滑更新至 `74%`。
  - （注：Issue #1 问题 2/3/4 涉及的启动竞态假死、同 `run_id` 并发重入与 `uv` 子进程树杀不掉问题已在 `v1.5+` 中通过 `_launching_gens` + `exec_gen` + Windows Job Object + `taskkill /F /T` 彻底修复。）

---

## 二、零残留 V6.5 数据构建与训练明细（关闭 `P2-2` 全部数据遗留）

由 `scripts/34_build_v65_clean_sft_dpo.py` 生成于 `data/v65/`，在保持**零外部泄漏**的前提下彻底清零 `data/v64` 历史遗留：

| 维度 | `data/v64`（历史） | `data/v65`（本轮） | 说明 |
|---|---:|---:|---|
| SFT 样本数 / 覆盖训练论文数 | 880 / 33 | **849 / 33（100% 无截断）** | 过滤 `nli_contra <= 0.08`、0 结巴/排版泄露 |
| SFT `<140` 字 / `<3` 句行数 | 69 / 95 | **0 / 0** | `P2-2` 短段与 2 句块彻底清零 |
| DPO 样本数 / 覆盖训练论文数 | 530 / 32 | **510 / 33** | 补齐缺失论文，覆盖全部 33 篇训练文档 |
| DPO `<140` 字 / `<3` 句 / 非 strict 负例 | 38 / 67 / 2 | **0 / 0 / 0** | 全部 `v6_real_failure` 严格满足 `v6_strict_fail=True` |
| DPO 非计算机学科占比 | — | **51.0%（260 / 510）** | `data_mining: 90, finance_esg: 72, psychology: 58, mgmt_mkt_ecom: 40` |
| DPO 负样本配比 | 3 桶反 AI | **80.4% 强反 AI + 19.6% 忠实度难负例** | `conservative_mild: 179, raw_strong_ai: 124, v6_real_failure: 107, fidelity_defect: 100`（占位符 `100%` 逐个保持） |
| 盲测 + 验证集零泄漏审计 | 0（含 1 条废弃术语注记） | **0（连术语注记碰撞均为 0）** | 覆盖盲测 429 哈希 / 64,794 30-gram + 验证集 443 哈希 / 61,033 30-gram |

> **物理上限透明披露**：受限于已封印的 33 篇训练集文档基数，过滤严格 `>=140` 字且 `>=3` 句后，4 个非计算机学科的唯一物理 chunk 数为 `data_mining=23, finance_esg=28, mgmt_mkt_ecom=12, psychology=25`（物理上限 `<60`，无法在不引入新外部论文的情况下凭空增加唯一 chunk，本报告如实披露，并通过多风格/难负例配对使非 CS 在 DPO 中占比达到 `51.0%`）。

- **训练收敛与导出产物**：
  - **SFT**（`1.5` epochs / `161` steps，`lr=2e-4`，峰值显存 `4.007 GB`）：`train_loss = 0.7632`（优于 V6.4 的 `0.7976`）；
  - **DPO**（`1.0` epoch / `128` steps 全遍历 510 对，`beta=0.20`，`lr=2.5e-6`，`MarginGuard=2.2`，峰值显存 `4.197 GB`）：`train_loss = 0.4297`，`last_logged_margin = 1.7263`（健康温和无 margin 崩塌）；
  - **GGUF 导出**：基于本地 BF16 基座无损合并导出 `sinphony_qwen3_4b_v65_Q8_0.gguf`（`3.986 GB`）与 `sinphony_qwen3_4b_v65_Q6_K.gguf`（`3.079 GB`）。

---

## 三、`v6.5.0` 生产默认 `cascade + fact-check` 三臂同管线公平盲测结果（9 篇 121 段）

- **受控脱敏产物**：3 臂无朱雀版 [docs/benchmarks/v65_cascade_unified_fair_ab_summary.json](benchmarks/v65_cascade_unified_fair_ab_summary.json)；同指纹补测官方朱雀 2 臂版（`V5` vs `V6.5`）[docs/benchmarks/v65_cascade_zq_unified_fair_ab_summary.json](benchmarks/v65_cascade_zq_unified_fair_ab_summary.json)
- **管线指纹（完全一致）**：`pipeline_gate_version=v6.5.0-en-v2-cjkspace-v2-nlicov-hrrescue-nlitier-localfc-eqref-stutter-cotfg`，`pipeline_code_sha256=c28ed0736495b0e64a5a72f0885cb14e15b2193e156938d112c9d0866163f9bb`
- **异构独立事实审计（`scripts/33_audit_fact_fidelity.py`）**：`mode=independent_reasoner`，`model=deepseek-reasoner`，`max_tokens=4096`，`independent_auditor=True`，**覆盖率 `219 / 219 = 100.0%`（0 解析错误）**；
  - **Token 透明分拆**：激活缓存原计费合计 `262,615` tokens = 本次会话新增 `218` calls / `261,273` tokens + `1` 次缓存命中（历史原计费 `1,342` tokens）。
- **腾讯朱雀官方实测账目（`v65_cascade_zq`，零重跑复测同一批 18 篇终稿）**：`cache_only=False`；激活缓存键 `27` 个（`9` AI 原稿 `43,691` + `V5` `44,013` + `V6.5` `44,492` = `132,196` tokens），本次新增 `18` calls / **`88,505` tokens**（`9` 次原稿缓存命中）。`V6.5` 均值 **`2.27%`**（`7/9` 篇 `0.00%`，软置信度 `0.0962`）显著优于同管线 `V5` 的 **`8.05%`**（`6/9` 篇 `0.00%`，软置信度 `0.1337`），**Gate 1 PASS**；唯一两篇非零为 `blind_08 (mgmt_mkt_ecom, 15.38%)` 与 `blind_09 (psychology, 5.03%)`（Gate 2 `7/9` 差 1 篇）。

### 1. 同管线公平三臂对比 + 与 `v6.4.3` 跨版本因子分解

| 指标（生产默认 `--engine cascade --mode deep --with-fact-check`） | `v6.4.3` V5（旧基线） | `v6.4.3` V6.4-ckpt50 | `v6.5.0` V5（生产默认权重） | `v6.5.0` V6.4-ckpt50 | **`v6.5.0` V6.5（新候选）** |
|---|---:|---:|---:|---:|---:|
| **官方腾讯朱雀 AI 均值（AI 原稿 `28.25%`，Gate 1）** | 未缓存 | 未缓存 | `8.05%`（`6/9` 篇 `0%`, conf `0.1337`） | 未缓存 | **`2.27%`**（**`7/9` 篇 `0%`**, conf **`0.0962`**, **Gate 1 PASS**） |
| **异构独立 `deepseek-reasoner` `factual_ok`** | 41/75 (`54.7%`) | 50/87 (`57.5%`) | 51/70 (`72.9%`) | 63/76 (`82.9%`) | **63/73 (`86.3%`)** |
| **异构独立 `deepseek-reasoner` `fully_clean`** | 40/75 (`53.3%`) | 45/87 (`51.7%`) | 50/70 (`71.4%`) | 63/76 (`82.9%`) | **62/73 (`84.9%`)** |
| **严重口语/病句段数（`sev`）** | 17 | 14 | **5** | **4** | **5** |
| **改写覆盖段数 / 121（高风险原样保留）** | 75 (`6`) | 87 (`1`) | 70 (`6`) | 76 (`4`) | **73 (`3`)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9587 / 0.9744 | 0.9622 / 0.9729 | 0.9604 / 0.9760 | 0.9634 / 0.9766 | **0.9656 / 0.9784** |
| **NLI 双向矛盾（改写段篇均 `≤0.009` / 最大 / `>0.05`段）** | 0.0068 / 0.0797 / 1 | 0.0056 / 0.0384 / 0 | **0.0037** / 0.0351 / 0 | 0.0051 / 0.0461 / 0 | 0.0066 / 0.1224 / 1 |
| **门禁前本地候选幻觉英文率（`stage_cache`）** | 22/483 (`4.55%`) | 7/550 (`1.27%`) | 8/492 (`1.63%`) | 4/550 (`0.73%`) | **2/549 (`0.36%`)** |
| **终稿刚性锁（含 `EQ_REF`）/ 排版 / 幻觉英文 / 多余空格** | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | **100% / 0 / 0 / 0** |
| **代理风险均值（原文 → 改写后）** | 0.3398 → 0.1002 | 0.3255 → 0.0752 | 0.3398 → 0.1087 | 0.3255 → 0.1032 | 0.3255 → 0.1172 |
| **Phase 4 Gate 7（46 单测 + 100 文件 0 隐私违规 + 全哈希）** | — | PASS | — | — | **PASS** |
| **最终 Fail-Closed 判定（`verdict`）** | 基线 | `HOLD_DEFAULT_V5` | 基线 | `HOLD_DEFAULT_V5` | **`HOLD_DEFAULT_V5`**（仅余 Gate 2 & Gate 8） |

### 2. 关键结论与诚实边界
1. **纯管线收益巨大且即时惠及现有 `V5 Clean` 生产默认用户**：即使不换模型权重，仅升级 `v6.5.0` 管线就使 `V5` 的独立 `deepseek-reasoner` 事实准确率跃升 **`+18.2pp`（`54.7% → 72.9%`）**、全清洁率跃升 **`+18.1pp`（`53.3% → 71.4%`）**、严重语病段数下降 **`70.6%`（`17 → 5`）**、NLI 矛盾均值减半（`0.0068 → 0.0037`）。
2. **纯模型收益清晰可复现（冻结同管线三臂对比）**：在完全相同的 `v6.5.0` 管线下，`V6.5` 领先 `V5` **`+13.4pp` `factual_ok`（`86.3%` vs `72.9%`）** 与 **`+13.5pp` `fully_clean`（`84.9%` vs `71.4%`）**，同时领先 `V6.4-ckpt50` **`+3.4pp` `factual_ok`**、更高 BGE（`0.9656` 全场最高）、更低门禁前幻觉英文（`0.36%`，仅为 `V5` 的 `1/4.5`）及更少高风险原样保留（`3` vs `4` vs `6`）。
3. **耗时与吞吐透明说明**：`v6.5.0` 的 Phase 3 生成总 token 与 `v6.4.3` 完全持平（V5 `66.9k` vs `68.2k`，V6.4 `73.3k` vs `74.8k`）；端到端单篇耗时上升约 30–40 秒，主要源于更敏锐的 CoT 事实守卫拦截了更多细微缺陷并触发 Phase 4b 外科精修（Phase 4b token 由 `6k–13k` 增至 `21k–23k`），这正是独立审稿准确率飙升 `+18~31pp` 的直接来源。
4. **下一步晋级条件（保持零妥协 `HOLD_DEFAULT_V5`）**：待具备新腾讯朱雀 API 额度后，在 `v6.5.0` 生产默认 `cascade` 管线下执行一次完整同管线官方朱雀实测（Gate 1–2），并持续打磨剩余约 12–14% 的细粒度语义/搭配瑕疵；在产生单一 `verdict == PROMOTE_ELIGIBLE` 完整证据产物前，生产默认权重与发布打包器均严格维持 `V5 Clean`。
