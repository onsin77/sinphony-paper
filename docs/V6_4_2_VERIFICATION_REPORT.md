# Sinphony Paper `v6.4.2` 本地只读事实守卫验证与独立审计修订报告（`HOLD_DEFAULT_V5`）

> **重要治理修订说明（依据独立审计 `V6_4_2_AUDIT_REPORT.txt` 全面修订）**：
> - 此前 `v1.6.0` 曾误将 `v6.4.1`（Gate 1–7 PASS / Gate 8 FAIL）与 `v6.4.2`（同裁判自洽 Gate 8 PASS / Gate 1–2 FAIL）的通过项拼接后提前切换生产默认权重至 `V6.4-ckpt50`，违反 Fail-Closed 门禁纪律。
> - 本修订版严格以单一运行产物 `reports/v642_fc/v642_fc_unified_fair_full.json`（脱敏汇总：[docs/benchmarks/v642_fc_unified_fair_ab_summary.json](benchmarks/v642_fc_unified_fair_ab_summary.json)）为准：**`verdict = HOLD_DEFAULT_V5`**，`v1.6.1` 已将全部默认代码、Web UI、安装器与发布包回退并锁定为 **`V5 Clean`**，并将 `V6.4-ckpt50 + V6 Proxy` 降级为**显式 opt-in 实验候选**。

---

## 一、`v6.4.2` 本地只读事实守卫与异构独立 Gate 8 复核（9 篇 121 段封印盲测）

- **评测模式**：`--engine local --mode deep --with-fact-check`（注：不是默认 `cascade` 模式；`cascade` 模式另见 `v6.4.3` 报告）
- **管线指纹**：`pipeline_gate_version=v6.4.2-en-v2-cjkspace-v2-nlicov-hrrescue-nlitier-localfc`，`pipeline_code_sha256=420c6eade4bd701e263dbd2eea17614658ee39b29f8f13bd9ba4d9ac8e2c0383`
- **同裁判自洽（非独立审计，仅供参考）**：
  - `reports/v642_fc/deepseek_llm_fact_audit_2arms.json`（`mode=same_critic`，`deepseek-chat` + 与筛选器相同的 `fact_guard.py` 提示词与缓存）：V5 `80/80 (100.0%)`、V6.4-ckpt50 `89/89 (100.0%)`。
  - **Token 透明分拆**：激活缓存原计费合计 `121,123` tokens = 本次会话新增 `33` calls / `22,011` tokens + `136` 次命中 `release_deaigc.py` 筛选缓存。因属同裁判循环验证，升级后的 `30_eval_v6_blind_benchmark.py` 已硬编码拒绝将其作为 `--with-fact-check` 下的 Gate 8 通过依据（`circular_same_critic_audit_rejected`）。
- **真正异构独立 Gate 8 审计（`deepseek-reasoner` + 独立对抗式审稿提示词 + 独立缓存 `reports/deepseek_independent_audit_cache.jsonl`）**：
  - **Token 透明分拆**：激活缓存原计费合计 `202,031` tokens（本次会话新增 `169` calls / `226,610` tokens + `0` 次缓存命中；其中 9 段因初版 `max_tokens=2048` 思考链截断未出 JSON，已在 `v6.4.3` 扩容至 `4096`）。
  - 独立审稿模型不仅证明 **`V6.4-ckpt50` 事实保真明显优于 `V5`（`58.4%` vs `51.2%`，领先 `+7.2pp`；全清洁 `53.9%` vs `48.8%`）**，更暴露出旧版 `deepseek-chat` `fact_guard.py` 漏放的真实学术缺陷（如丢 `公式(4)`、`缓解→解决`、`归一化→标准化`、`在利用` 错字等），直接催生了 `v6.4.3` 的公式编号刚性保护与审稿级事实守卫加固。
- **腾讯朱雀官方配额边界（Gate 1–2）**：
  - 核实 `MAKERS_MODELS_KEY`（`sk-V...VxAg`）总计 50 万 `makers_models_usage` 额度在完成 `v6.4` + `v6.4.1`（494,410 tokens）后仅余约 ~5,566 tokens（不足单篇全稿调用），故本轮触发 `quota_exceeded`，`zhuque_scored_papers = 0 / 9`，**Gate 1 & Gate 2 严格判 FAIL**。

| 指标（`v6.4.2 --engine local --mode deep --with-fact-check`） | V5（V5 Q8_0 + V5 Proxy） | V6.4-ckpt50（实验候选） |
|---|---:|---:|
| **官方腾讯朱雀（Gate 1 / Gate 2）** | 未完成（`quota_exceeded`，0/9） | **未完成（`quota_exceeded`，0/9，FAIL）** |
| **改写覆盖段数 / 121（高风险原样保留）** | 80 (`3`) | **89 (`1`)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9634 / 0.9765 | **0.9654 / 0.9740**（Gate 3 PASS） |
| **NLI 双向矛盾（改写段篇均 `≤0.009` / 防退化 `≤0.0065`）** | 0.0044 (`PASS / OK`) | **0.0058 (`PASS / OK`)**（Gate 4/4b PASS） |
| **门禁前本地候选幻觉英文率（`stage_cache`）** | 17/300 (`5.67%`, 13段) | **3/340 (`0.88%`, 3段)** |
| **终稿刚性数据锁 / 排版 / 新增英文 / 多余空格** | 100% / 0 / 0 / 0 | **100% / 0 / 0 / 0**（Gate 5/5b PASS） |
| **同裁判自洽检查（`same_critic`，不计入 Gate 8）** | 80/80 (`100.0%`) | 89/89 (`100.0%`) |
| **异构独立审计（`deepseek-reasoner`，Gate 8）** | 41/80 (`51.2%`) / clean `48.8%` | **52/89 (`58.4%`) / clean `53.9%`（FAIL `<97%`）** |
| **Phase 4（Gate 7：44 单测 + 96 文件 0 隐私违规 + 全哈希）** | — | **PASS** |
| **最终 Fail-Closed 判定（`verdict`）** | 基线 | **`HOLD_DEFAULT_V5`** |

---

## 二、已知数据质量遗留（`P2-2`，规划在 V6.5 彻底清零）

`V6.4-ckpt50` 复用了 `data/v64` 权重（零重训），以下训练数据遗留继续保留并如实披露，列为 **V6.5 晋级前置门禁**：
- SFT（`880` 行 / `447` chunk / `33` 篇）：含 `69` 行 `<140` 字（`31` chunk，最短 `105` 字）与 `95` 行来自 2 句块（`30` 块）；
- 非 CS 学科唯一 chunk 覆盖度（`data_mining` / `finance_esg` / `mgmt_mkt_ecom` / `psychology`：`27 / 46 / 25 / 35`）仍低于 `60` 目标；
- DPO（`530` 条）：覆盖 `32/33` 篇文档，含 `1` 条非 strict 低 AI 负例（`v6_le_chosen`）。
- 历史 `data/v6` 存在 5 个活跃文件共 9 行短双语术语注记（`循环神经网络（RNN）`）与 val 30-gram 碰撞（已在 `v6.4.1` 显式披露）；`data/v64` 活跃训练集 blind + val 重叠严格为 `0`。
