# Sinphony Paper V6 训练与独立跨学科盲测方案（方案 C · 满血全量版）

> ⚠️ **历史文档提示（Superseded）**：本计划文档记录早期 `V6.0` 方案，已被后续 [V6_5_VERIFICATION_REPORT.md](V6_5_VERIFICATION_REPORT.md) 与 [V6_6_VERIFICATION_REPORT.md](V6_6_VERIFICATION_REPORT.md) 取代。当前生产默认权重严格维持 **`V5 Clean`（`HOLD_DEFAULT_V5`）**。
>
> 版本规划：V6（跨学科纯正学术正文 + 根治 R-15 同源循环验证与数据泄漏）  
> 目标硬件：NVIDIA RTX 5070 Laptop 8GB VRAM（全流程 4-bit QLoRA / LoRA，不覆盖现有 V5 权重）  
> 语料来源：48 篇独立、去重、质量门禁通过且无现代大模型污染的 2017–2023 真实人类中文学术论文（自动剔除 1 篇全角编码损坏文档 `test_cjc_cnn.docx`）+ 10 篇经典英文 AI 论文术语词表补充（新增 24 项高置信模型/基准缩写，保留连字符型号由 `ID` 规则自动锁定）

---

## 一、核心升级目标（对比 V5 与 R-15 根治）

1. **语料质量质变**：V5 仅含 444 条 SFT / 220 条 DPO，且大量混入政府工作报告、法律条文、新闻与 CSL 短摘要。V6 将训练主体全面升级为**真实发表的跨学科中文学术论文正文**（含《软件学报》9 篇 + 《计算机学报》2 篇中文 AI 顶刊综述，以及 2023 年 CC BY 4.0 开放获取 8 学科 38 篇论文：计算机应用、数据挖掘、金融/ESG、心理学、管理、市场营销、电子商务），并剔除全部 28 组重复拷贝、测试文件与纯英文论文。
2. **彻底根治 R-15（零泄漏 + 去同源闭环）**：
   - **整篇论文级分层分组切分**：严格以**整篇论文**为原子单位切分，落地受版本控制的 `data/v6/split_manifest.json`（含每篇论文指纹 SHA-256），全部合成/训练脚本强制硬断言拦截，确保同一篇论文绝不跨集合；
   - **封印独立盲测集（`test_blind_docs`，9 篇跨学科论文）**：永不参与任何代理训练、SFT/DPO 合成、门禁过滤或超参/Checkpoint 选择；
   - **解耦 Proxy 与洗指纹训练**：SFT 目标直接取真实 2017–2023 人类学术原文，仅由客观保真门禁（`PlaceholderGuard` 含数值—实体绑定 + 零排版泄露 + `BGE` 语义 + 双向 `NLI`）过滤，**不再由 V6 Proxy 自筛自评**；DPO 采用多源真实硬负例（原始 AI 稿、浅层弱改写、现有 V5 模型暴露出的缺陷输出），摆脱同源循环论证；
   - **权威外部盲测口径**：对外成绩单统一以封印 9 篇盲测集上的**真实腾讯朱雀官方接口 A/B 结果（V5 GGUF vs V6 GGUF）**与客观保真门禁为准，本地 V6 Proxy 分数仅作内部排序参考。

---

## 二、语料清单与严格整篇分组切分（48 篇独立清洁中文论文）

| 学科 / 期刊桶 | 总篇数 | 训练集 `train_docs` | 验证集 `val_docs` | 封印盲测集 `test_blind_docs` |
|---|---:|---:|---:|---:|
| 中文 AI 顶刊综述（《软件学报》9 + 《计算机学报》1） | 10 | 6 | 2 | 2 |
| 计算机科学与应用（2023 OA） | 20 | 16 | 2 | 2 |
| 数据挖掘（2023 OA） | 3 | 2 | 0 | 1 |
| 金融 / ESG / 经济（2023 OA） | 6 | 4 | 1 | 1 |
| 心理学进展（2023 OA） | 4 | 2 | 1 | 1 |
| 管理科学与工程 / 现代管理 / 营销 / 电商（2023 OA） | 5 | 3 | 0 | 2 |
| **合计** | **48** | **33** | **6** | **9** |

- **10 篇经典英文 AI 论文**（GAN/ResNet/Transformer/BERT/GPT-3/DDPM/ViT/LoRA/InstructGPT 等）：仅提取高频英文学术模型/方法缩写补充到 `configs/protected_terms.txt`，**不混入中文改写语料**。
- **对称防作弊清洗（Anti-Reward-Hacking）**：去除 MinerU 公式块、图注表注、页眉页脚、参考文献、目录与噪声短行；对 Human 与 AI 两侧对称执行 `normalize_cjk_punctuation()` 与内联 LaTeX 规范化，保证零半角标点捷径。

---

## 三、预算与资源硬上限控制（50 万免费朱雀额度余量保障）

| 资源 / 接口 | 用途 | 预估消耗 | 硬上限锁 |
|---|---|---:|---:|
| **DeepSeek API** | Stage 2 满血 3 风格反向 AI 合成（~1,800 训练段 + ~250 验证段 + 盲测集 AI 稿 + 硬负例弱改写） | ~550–700 万 tokens（约 ¥7–¥12） | `--budget-tokens 9000000` |
| **腾讯朱雀 API · 蒸馏** | Stage 3 跨学科软标签蒸馏（~300 段，覆盖 `train_docs` 与 `val_docs`，绝不触碰 `test_blind_docs`） | ~10–11 万 tokens | `--zhuque-budget 110000` |
| **腾讯朱雀 API · 盲测验收** | Stage 5 封印 9 篇跨学科盲测集 V5 vs V6 整篇 A/B（每篇连续 3,500–4,000 字核心正文 × 3 版） | ~16–18 万 tokens | `--zhuque-budget 185000` |
| **朱雀总消耗合计** | 蒸馏 + 9 篇跨学科盲测 A/B | **≤ 29.5 万 tokens** | 50 万免费额度仍留 **≥ 20 万**供日常使用 |
| **本地 GPU / 磁盘** | RTX 5070 8GB（4-bit QLoRA 峰值 ~4.3 GB），所有产物写入独立 `*_v6` 目录，不覆盖 V5 | 耗时约 3–3.5 小时（全阶段断点续跑） | 磁盘占用 < 12 GB |

---

## 四、五阶段执行流水线与命令

### Stage 1 · 语料抽取、去重清洗、术语补充与分组封印
- **脚本**：`scripts/27_prepare_v6_corpus.py`
- **动作**：
  1. 扫描外部语料目录（`--corpus-dir`）中的全部 `.docx`、`cjc_gan.pdf` 与 `中文论文_2023.zip`，按正文内容哈希去重（剔除 28 组重复副本及测试文档），抽取出 49 篇独立中文论文；
  2. 对过长段落（>380 字）按中文句界切分为训练友好段落（85–340 字，同时为整篇盲测保留原始完整段落序列），对称清洗排版与公式残留；
  3. 从 10 篇英文经典 AI 论文中抽取高置信英文模型/技术缩写并去重合并至 `configs/protected_terms.txt`；
  4. 执行学科分层、整篇论文级切分，输出：
     - `data/v6/split_manifest.json`（受版本控制，锁定 34 train / 6 val / 9 blind test 论文哈希）
     - `data/v6/v6_train_human.jsonl`、`data/v6/v6_val_human.jsonl`、`data/v6/v6_blind_test_docs.jsonl`
     - `reports/v6/stage1_corpus_summary.json`

### Stage 2 · 满血多风格反向 AI 合成、多源硬负例与客观门禁过滤（0 Proxy 自筛）
- **脚本**：`scripts/28_build_v6_sft_dpo.py`
- **动作**：
  1. **三风格反向 AI 合成（DeepSeek 并发 + 断点缓存）**：对 `v6_train_human.jsonl`（目标 ~1,800 段）与 `v6_val_human.jsonl`（~250 段）注入 `⟦...⟧` 刚性占位符后，均衡生成 3 种风格 AI 源稿：
     - `style_a_classic_ai`（35%）：经典规整书面过渡 AI 风；
     - `style_b_punchy_ai`（35%）：现代前沿大模型零套话硬核短句剖析风；
     - `style_c_overpolished_ai`（30%）：通用大模型“学术润色/降重”后反而带高 AI 统计指纹的真实用户痛点风；
  2. **多源硬负例构造（面向 DPO，去同源化）**：
     - 负例源 1：合成出的原始 AI 稿；
     - 负例源 2：DeepSeek 浅层表面微调稿（仍保留机械节奏与句式骨架）；
     - 负例源 3：用现有 V5 GGUF 模型批量采样生成的真实缺陷输出（如连逗句、高 13-gram 复读、标点异常或长度失衡）；
  3. **纯客观保真过滤（完全不使用 V6 Proxy）**：
     - 强制通过 `PlaceholderGuard`（含数值—实体绑定）+ `has_cjk_typography_leak == False` + `has_runon_comma_splice == False` + `BGE >= 0.85` + `NLI_contra <= 0.20`；
  4. **输出**：
     - `data/v6/v6_sft_train.jsonl`（预期 ~1,300–1,450 条完整未截断 ChatML 样本）
     - `data/v6/v6_dpo_train.jsonl`（预期 ~750–850 条多源硬负例偏好对）
     - `data/v6/v6_proxy_stage_a.jsonl` / `data/v6/v6_proxy_val.jsonl`（长度对齐、0 标点捷径）
     - `reports/v6/stage2_sft_dpo_summary.json`

### Stage 3 · 跨学科朱雀软标签蒸馏（≤11 万 tokens）与 V6 代理检测器训练
- **脚本**：`scripts/29_distill_and_train_v6_proxy.py`
- **动作**：
  1. 从 `train_docs`（~220 段）与 `val_docs`（~80 段）按学科分层抽取跨学科 Human + 3 风格 AI + V5 输出样本（**硬断言 0 盲测泄漏**），调用真实腾讯朱雀 API（`--zhuque-budget 110000` 硬上限 + 缓存）获取官方软标签；
  2. 合并历史非泄漏蒸馏数据 `data/zhuque_distill_labels.jsonl`（剔除一切与 `test_blind_docs` 重叠条目）构造 Stage B 蒸馏校准集与纯外部朱雀标注的独立 `v6_zhuque_val.jsonl`；
  3. 调用 `scripts/13_train_v35_qwen_proxy.py` 训练 `Qwen/Qwen2.5-0.5B` 两阶段（Stage A 广谱跨学科 + Stage B 朱雀软标签校准）代理检测器，输出至 `checkpoints/vip_proxy_qwen05b_v6/best` 与 `reports/v6/v6_proxy_metrics.json`。

### Stage 4 · Qwen3-4B V6 SFT → DPO 满血训练与 GGUF 融合导出
- **动作**：
  1. **SFT（4-bit QLoRA + Response-Only Loss Masking）**：
     ```powershell
     .\.venv\Scripts\python.exe scripts\02_train_sft.py `
       --data data\v6\v6_sft_train.jsonl `
       --output-dir checkpoints\sft_qwen3_4b_v6 `
       --metrics-out reports\v6\sft_train_metrics.json `
       --epochs 1.5
     ```
  2. **DPO（Dual-Adapter SFT Reference Anchoring，β=0.1）**：
     ```powershell
     .\.venv\Scripts\python.exe scripts\06_train_dpo.py `
       --sft-lora checkpoints\sft_qwen3_4b_v6\final_lora `
       --data data\v6\v6_dpo_train.jsonl `
       --output-dir checkpoints\dpo_qwen3_4b_v6 `
       --metrics-out reports\v6\dpo_train_metrics.json `
       --epochs 1.5
     ```
  3. **BF16 无损融合 + GGUF Q8_0 / Q6_K 导出（带指纹清单与原子替换）**：
     ```powershell
     .\.venv\Scripts\python.exe scripts\export_v5_gguf.py `
       --base-model .cache\qwen3_4b_bf16_base `
       --lora-dir checkpoints\dpo_qwen3_4b_v6\final_lora `
       --out-dir checkpoints\gguf_v6 `
       --name-prefix sinphony_qwen3_4b_v6 `
       --quants Q8_0 Q6_K
     ```
  4. 所有 V6 指标写入独立 `reports/v6/`，不覆盖现有 V5 报告与权重。

### Stage 5 · 封印 9 篇跨学科盲测集 V5 vs V6 独立 A/B 验收（≤18.5 万朱雀 tokens）
- **脚本**：`scripts/30_eval_v6_blind_benchmark.py`
- **评测协议（彻底解决 R-15）**：
  1. 对 9 篇封印盲测论文（横跨 AI 顶刊、计科、数据挖掘、金融、心理、管理/营销/电商），每篇抽取连续 `3,500–4,000 字` 核心正文，用 DeepSeek 反向合成高 AI 率盲测输入稿（模拟真实高 AIGC 原稿，全程缓存）；
  2. 分别使用 **Arm V5**（`gguf_v5_clean` + `vip_proxy_qwen05b_v5_clean`）与 **Arm V6**（`gguf_v6` + `vip_proxy_qwen05b_v6`）在**完全相同的改写参数、门禁阈值与数据锁**下运行，禁用单边特权；
  3. 统一调用真实腾讯朱雀整篇合并接口（`is_merge=true`，`--zhuque-budget 185000`）评估 **AI 原稿 / V5 终稿 / V6 终稿**，并核对改写段 `BGE`、`NLI 矛盾度`、`Counter + 实体绑定数据锁`、严格事实洁净率、排版泄露数及吞吐速度；
  4. 输出脱敏汇总报告至 `docs/benchmarks/v6_blind_9paper_ab_summary.json` 与 `reports/v6/v6_blind_ab_report.md`。

---

## 五、晋级验收门槛（V6 取代 V5 的客观标准）

仅当 V6 在 **9 篇封印跨学科盲测集**上同时满足以下条件时，才将默认推理权重升级为 V6：
1. **外部真实腾讯朱雀整篇 AIGC 均值**显著优于或持平 V5（尤其在金融/心理/管理等非 AI 跨学科稿件上降幅更稳）；
2. **改写段严格事实洁净率与刚性数据锁**不低于 V5（排版/标点泄露严格为 `0`）；
3. **改写段 BGE 语义相似度均值 ≥ 0.90**、**NLI 矛盾度均值 ≤ 0.02**；
4. **全量隔离单测与隐私门禁**保持 100% 通过。
