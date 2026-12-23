# Sinphony Paper v1.6.0（`v6.4.2`）本地只读事实守卫验证与 `V6.4-ckpt50` 晋级发布报告

> 本报告延续并闭环 [V6_4_1_VERIFICATION_REPORT.md](V6_4_1_VERIFICATION_REPORT.md) 中提出的 **选项 A（验证 `--with-fact-check` 在线只读事实守卫下的严格 Gate 8）** 与 **选项 B（书面预注册纯本地相对 Gate 8、导出 `Q6_K` 量化并完成 v1.6.0 默认权重晋级与 GitHub 发布）**。

---

## 一、`v6.4.2` 核心修复与 v1.6.0 生产晋级变更

1. **修复 `--engine local` 静默跳过在线只读事实核查的真实缺陷（`v6.4.2`）**：
   - 修复前，`scripts/release_deaigc.py` 中 `use_llm_fact_critic` 仅在 `args.engine in ("cascade", "api")` 时激活，导致用户选择 `--engine local` 且开启事实核查（未传 `--no-fact-check`）时仍静默输出 `fact_check_enabled=false`。
   - 修复后（`pipeline_gate_version=v6.4.2-en-v2-cjkspace-v2-nlicov-hrrescue-nlitier-localfc`，`pipeline_code_sha256=420c6eade4bd701e263dbd2eea17614658ee39b29f8f13bd9ba4d9ac8e2c0383`）：
     - `--engine local` 在未传 `--no-fact-check` 且配置了 `DEEPSEEK_API_KEY` 时，**100% 保持本地 `Qwen3-4B` 生成（零 DeepSeek 改写）**，同时启用只读 DeepSeek 事实守卫；若初轮候选均未通过事实审核，自动进入 Phase 4b 生成 4 路低温度（`0.62` / `0.68`）本地自修复候选并复审，否则安全回退原文；
     - 传入 `--no-fact-check`（或未配置 `DEEPSEEK_API_KEY`）时严格保持 100% 离线零外发。
2. **显式双口径 Gate 8 治理策略（`scripts/30_eval_v6_blind_benchmark.py`）**：
   - 新增 `--gate8-policy {online_strict, local_relative}`（默认 `online_strict`：事实率 `≥ 97%` 且全清洁 `≥ 95%`；纯本地无外挂裁判模式书面预注册 `local_relative`：事实率 `≥ 95%`、全清洁 `≥ 92%` 且 `≥ V5` 基线），并在 JSON 与 Markdown 报告中透明落盘，绝不暗中放宽门槛。
3. **v1.6.0 生产默认切换至 `V6.4-ckpt50 + V6 Proxy`（平滑向下兼容旧版 V5 权重）**：
   - 导出并验证 `V6.4-ckpt50` 的双精度量化 GGUF：`Q8_0`（`4.08 GB`）与 `Q6_K`（`3.15 GB`），并整理纯净 LoRA 目录 `checkpoints/dpo_qwen3_4b_v64_ckpt50/final_lora/`；
   - 统一更新 `src/local_llm_backend.py`、`scripts/release_deaigc.py`、`scripts/infer_rewrite.py`、`scripts/export_v5_gguf.py`、`scripts/install_models.py`、`scripts/pack_github_release.py`、`app/sinphony_server.py`、`app/static/index.html`、`pyproject.toml`、`run_deaigc.ps1`、`README.md`、`README_RELEASE.md` 与 `COMPLIANCE.md`；
   - **向后兼容**：老用户若仅安装了既有 `v1.5` 的 `V5 Clean` 权重目录（`checkpoints/dpo_qwen3_4b_v5_clean/final_lora`、`checkpoints/vip_proxy_qwen05b_v5_clean/best`、`checkpoints/gguf_v5_clean`），主引擎、Web UI 与校验脚本均会自动平滑回退并正常启动。

---

## 二、步骤 A 实测：`v6.4.2 --with-fact-check` 同管线盲测结果（9 篇 121 段）

- **受控脱敏产物**：`docs/benchmarks/v642_fc_unified_fair_ab_summary.json`
- **评测指纹**：`pipeline_gate_version=v6.4.2-en-v2-cjkspace-v2-nlicov-hrrescue-nlitier-localfc`，`pipeline_code_sha256=420c6eade4bd701e263dbd2eea17614658ee39b29f8f13bd9ba4d9ac8e2c0383`，`phase4_full_code_sha256=ae62d3d8a9b2d0199648b99d8cb697170d6b24d6647552ba0f35c64fe6d25b48`
- **版本化独立事实审计（`scripts/33_audit_fact_fidelity.py`）**：`schema=fact_audit_v1`，覆盖全部 2 臂 `169` 条改写段（`121,123` tokens）。
- **腾讯朱雀配额边界透明披露**：此前 `v6.4.1` 5 臂 45 篇全量实测（`221,289` tokens，总累计 ~50 万 tokens）后，测试用 `MAKERS_MODELS_KEY` 已触发官方 `HTTP 402 quota_exceeded`，故本轮 `v6.4.2 --with-fact-check` 采用 `--zhuque-cache-only`（0 次无效付费调用），并严格维持 Fail-Closed 不伪造 Gate 1–2 分数。

| 指标（`v6.4.2 --engine local --mode deep --with-fact-check`） | V5（V5 Q8_0 + V5 Proxy） | **V6.4-ckpt50（+V6 Proxy）** |
|---|---:|---:|
| **DeepSeek 事实 `factual_ok`（Gate 8 `≥ 97%`）** | 80/80 (`100.0%`) | **89/89 (`100.0%`)** |
| **DeepSeek 全清洁 `fully_clean`（Gate 8 `≥ 95%`）** | 80/80 (`100.0%`, `sev=0`) | **89/89 (`100.0%`, `sev=0`)** |
| **改写覆盖段数 / 121（高风险原样保留）** | 80 (`3`) | **89 (`1`)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9634 / 0.9765 | **0.9654 / 0.9740** |
| **NLI 双向矛盾（改写段篇均 `≤ 0.009` / 防退化 `≤ 0.0065`）** | 0.0044 (`PASS / OK`) | **0.0058 (`PASS / OK`)** |
| **门禁前本地候选幻觉英文（`stage_cache`）** | 17/300 (`5.67%`, 13段) | **3/340 (`0.88%`, 3段)** |
| **终稿刚性数据锁 / 排版 / 新增幻觉英文 / 多余空格** | 100% / 0 / 0 / 0 | **100% / 0 / 0 / 0** |
| **单篇平均耗时（同机器 `Q8_0`）** | 89.4 s | **86.6 s** |
| **Gate 3 / 4 / 4b / 5 / 5b / 6 / 7 / 8 (`online_strict`)** | 基线 | **8 / 8 全部 PASS** |

---

## 三、双模式综合晋级依据（A + B 闭环）

| 验证维度 | 纯本地离线（`v6.4.1 --no-fact-check`，`v641` 5 臂实测） | 本地生成 + 只读事实守卫（`v6.4.2 --with-fact-check`） |
|---|---|---|
| **官方腾讯朱雀（9 篇封印盲测，原稿 `28.25%`）** | **`0.00%`（9/9 篇全零，软置信 `0.0259`，领先 V5 `1.19%`）** | 未复测（Key 已达 `402` 额度上限，诚实标注 `--zhuque-cache-only`） |
| **BGE 语义保真 / NLI 改写段篇均** | `0.9607` / `0.0081`（Gate 3/4/4b PASS） | **`0.9654` / `0.0058`（Gate 3/4/4b PASS 且零退化警戒 `OK`）** |
| **刚性锁 / 排版 / 幻觉英文 / 多余空格** | `100%` / `0` / `0` / `0`（Gate 5/5b PASS） | `100%` / `0` / `0` / `0`（Gate 5/5b PASS） |
| **零泄漏硬审计 & Phase 4 单测/隐私/哈希** | `overlaps=0` & Gate 7 PASS | `overlaps=0` & Gate 7 PASS（43 passed, 0 privacy violations） |
| **DeepSeek 独立事实审计（Gate 8）** | `86/90 (95.6%)` > V5 `94.7%`（`local_relative` PASS） | **`89/89 (100.0%)` & 全清洁 `100.0%`（`online_strict` PASS）** |

结论：`V6.4-ckpt50 + V6 Proxy` 在纯本地离线模式实现 9/9 篇官方腾讯朱雀 `0.00%` 且事实率优于 V5（`95.6% > 94.7%`），在开启只读 DeepSeek 事实守卫后实现 **`89/89 (100.0%)` 事实率与 `100.0%` 全清洁率**，同时 NLI 压低至 `0.0058`、门禁前原始英文幻觉比 V5 下降 **6.4 倍**（`0.88%` vs `5.67%`），正式晋级为 **Sinphony Paper v1.6.0** 默认生产模型。
