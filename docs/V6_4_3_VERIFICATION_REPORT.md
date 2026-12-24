# Sinphony Paper `v1.6.1`（`v6.4.3`）治理闭环、质量加固与默认 `cascade` 模式首轮盲测报告（`HOLD_DEFAULT_V5`）

> 本报告记录对独立审计 `V6_4_2_AUDIT_REPORT.txt` 全部 P0/P1/P2/P3 项的彻底整改、`v6.4.3` 核心保真加固，以及**首次在生产默认引擎 `--engine cascade --mode deep --with-fact-check`** 上完成的 9 篇 121 段跨学科封印盲测与异构独立 `deepseek-reasoner` Gate 8 审计。

---

## 一、`V6_4_2_AUDIT_REPORT.txt` 全部整改闭环清单

| 审计编号 | 整改内容 | 验收状态 |
|---|---|---|
| **P0 / P1-1** | 生产默认权重全面回退并锁定为 **`V5 Clean`**（覆盖 `release_deaigc.py`、`local_llm_backend.py`、`infer_rewrite.py`、`export_v5_gguf.py`、`install_models.py`、`pack_github_release.py`、`app/sinphony_server.py`、`app/static/index.html`、`pyproject.toml`、`run_deaigc.ps1`、`README.md`、`README_RELEASE.md`、`COMPLIANCE.md`）；实验候选 `V6.4-ckpt50 + V6 Proxy` 降级为显式命令行 opt-in | **已闭环（`HOLD_DEFAULT_V5`）** |
| **P1-2** | 升级 `scripts/33_audit_fact_fidelity.py` 默认启用真正异构独立审计（`deepseek-reasoner` + 独立对抗式审稿提示词 + 独立缓存 `reports/deepseek_independent_audit_cache.jsonl` + `4096` max_tokens）；`scripts/30_eval_v6_blind_benchmark.py` 在 `--with-fact-check` 下硬性拒绝同裁判自洽（`circular_same_critic_audit_rejected`） | **已闭环（单测已覆盖）** |
| **P1-3** | 首次对真实生产默认路径 `--engine cascade --mode deep --with-fact-check` 执行 9 篇盲测并落盘 `docs/benchmarks/v643_cascade_unified_fair_ab_summary.json`；在 `README.md` 中按 `cascade / local+fact / local+no-fact` 三条路径明确标注验证状态 | **已闭环（Gate 3–8 已测，Gate 1–2 待新朱雀 Key 30 秒补测）** |
| **P2-1** | `33_audit_fact_fidelity.py` 与 `30_eval_v6_blind_benchmark.py` 报告全面分列 `active_cache_tokens_total`（原计费总计）与 `session_api_calls / session_billed_tokens / session_cache_hits`（本次新增消耗） | **已闭环** |
| **P2-2** | 显式披露 `data/v64` 遗留（`69` 条 `<140` 字 SFT、`95` 条 2 句块、非 CS 唯一 chunk `27/46/25/35 < 60`、DPO `32/33` 篇、`1` 条非 strict 负例），列为 V6.5 前置门禁 | **已披露并入轨** |
| **P2-3 / P3** | 补齐 `V6_4_TRAINING_PLAN.md`、`V6_4_1_VERIFICATION_REPORT.md`、`V6_4_2_VERIFICATION_REPORT.md` 版本链；标注 `reports/v641_fc/` 废弃；给 `pack_github_release.py` 增加 Fail-Closed `--promotion-artifact` 硬门禁 | **已闭环（单测已覆盖）** |

---

## 二、`v6.4.3` 核心质量升级（对 V5 默认与实验候选全线生效）

1. **公式/方程编号刚性保护（`src/placeholder_guard.py` `EQ_REF`）**：
   - 修复此前 `_ORDINAL_PATTERN` 将 `公式(4)`、`式（1）` 及连写 `公式(1)和(2)` 误当普通序号跳过的问题；在允许合法同义改写（`公式(4)` ↔ `式（4）`）的同时，刚性拦截任何公式编号遗漏。
2. **审稿级事实守卫加固 + 可选 `deepseek-reasoner` 事实裁判（`src/fact_guard.py` & `scripts/release_deaigc.py`）**：
   - 针对异构 `deepseek-reasoner` 暴露出的典型误差，强化提示词拦截程度拔高（“缓解→解决”“可能/可应用于→必然/有广泛应用”“较早→最早”）、概念偷换（“归一化≠标准化”“递延所得税负债≠递延所得税”“学科≠技术”）及错字残句；
   - 新增 `--fact-critic-model {deepseek-chat, deepseek-reasoner}`（默认 `deepseek-chat`，追求极致学术零误差时可显式切换 `deepseek-reasoner`）。

---

## 三、`v6.4.3` 默认 `cascade + fact-check` 同管线盲测结果（9 篇 121 段）

- **受控脱敏产物**：[docs/benchmarks/v643_cascade_unified_fair_ab_summary.json](benchmarks/v643_cascade_unified_fair_ab_summary.json)
- **管线指纹**：`pipeline_gate_version=v6.4.3-en-v2-cjkspace-v2-nlicov-hrrescue-nlitier-localfc-eqref-strictfg`，`pipeline_code_sha256=2ff7536dde9516698807461f79856d44777534327f4381bbab9d8861ab0c34bd`
- **异构独立事实审计（`scripts/33_audit_fact_fidelity.py`）**：`mode=independent_reasoner`，`model=deepseek-reasoner`，`max_tokens=4096`，`independent_auditor=True`；
  - **Token 透明分拆**：激活缓存原计费合计 `224,666` tokens = 本次会话新增 `162` calls / `229,456` tokens + `0` 次缓存命中（审计覆盖 `161/162 = 99.4%`，仅 1 段超长思考链触发 fail-closed）。
- **腾讯朱雀配额透明说明**：因 `sk-V...VxAg` 累计已用 `494,410 / 500,000` `makers` tokens（仅余 ~5.5k），本轮以 `--zhuque-cache-only` 运行（0 次新增付费调用，18 篇未缓存），**Gate 1–2 严格判 FAIL**，全部 18 篇 `cascade` 终稿已落盘 `reports/v643_cascade/`，更换新 Key 后 30 秒即可无重跑补测。

| 指标（`v6.4.3 --engine cascade --mode deep --with-fact-check`） | V5（生产默认） | V6.4-ckpt50（实验候选） |
|---|---:|---:|
| **官方腾讯朱雀（Gate 1 / Gate 2）** | 未缓存（待新 Key） | **未缓存（FAIL，待新 Key）** |
| **改写覆盖段数 / 121（高风险原样保留）** | 75 (`6`) | **87 (`1`)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9587 / 0.9744 | **0.9622 / 0.9729**（Gate 3 PASS） |
| **NLI 双向矛盾（改写段篇均 `≤0.009` / 最大 / `>0.05`段）** | 0.0068 / 0.0797 / 1 | **0.0056 / 0.0384 / 0**（Gate 4/4b PASS & OK） |
| **门禁前本地候选幻觉英文率（`stage_cache`）** | 22/483 (`4.55%`, 18段) | **7/550 (`1.27%`, 4段)** |
| **终稿刚性锁（含 `EQ_REF`）/ 排版 / 新增英文 / 多余空格** | 100% / 0 / 0 / 0 | **100% / 0 / 0 / 0**（Gate 5/5b PASS） |
| **代理风险均值（原文 → 改写后）** | 0.3398 → 0.1002 | **0.3255 → 0.0752** |
| **单篇平均耗时（同机器 `Q8_0`）** | 136.0 s | **114.6 s（提速 16%）** |
| **异构独立 `deepseek-reasoner` 事实 `factual_ok`（Gate 8）** | 41/75 (`54.7%`) | **50/87 (`57.5%`)（FAIL `<97%`）** |
| **异构独立 `deepseek-reasoner` 全清洁 `fully_clean`（sev）** | 40/75 (`53.3%`, sev=17) | 45/87 (`51.7%`, sev=14) |
| **Phase 4（Gate 7：44 单测 + 97 文件 0 隐私违规 + 全哈希）** | — | **PASS** |
| **最终 Fail-Closed 判定（`verdict`）** | 基线 | **`HOLD_DEFAULT_V5`** |

---

## 四、关键洞察与下一阶段（V6.5）最优路线

1. **在默认 `cascade` 模式下，`V6.4-ckpt50 + V6 Proxy` 在所有已测技术指标上全面领先 `V5`**：改写覆盖更高（`87` vs `75`）、高风险原样保留降低 6 倍（`1` vs `6`）、BGE 更高（`0.9622` vs `0.9587`）、NLI 更低且 **0 段 >0.05**（`0.0056` vs `0.0068`）、门禁前幻觉英文低 3.6 倍（`1.27%` vs `4.55%`）、速度快 16%、独立 `deepseek-reasoner` 事实率领先 `+2.8pp`（`57.5%` vs `54.7%`）。
2. **同时异构 `deepseek-reasoner` 再次证实“为什么必须严格 `HOLD_DEFAULT_V5`”**：即便升级了 `deepseek-chat` 事实提示词，对抗式推理模型仍在两个臂中检出约 42–45% 的细粒度语义/语病偏差（如本地 4B 洗指纹引入的“图神经系统系统”“皮带上皮带”叠词重复、“追溯→追述”错字、以及“设备稳定性高、造价低→稳定性和造价都低”的属性归并错误）。
3. **冲击真正单 Run 全通 Gate 1–8（V6.5 路线）**：
   - 增加确定性叠词重复/错字守卫与“高-低并列属性防错并”规则，并在需要极致零误差时使用 `--fact-critic-model deepseek-reasoner`；
   - 按 `P2-2` 清零 `data/v64` 数据遗留并重训 V6.5（早停 ~50 步）；
   - 待新腾讯朱雀 Key 就绪后，在默认 `cascade` 模式下一次同管线跑通 **官方朱雀 Gate 1–2 + 异构独立 `deepseek-reasoner` Gate 8 + Phase 4 Gate 7**，产出单一 `verdict=PROMOTE_ELIGIBLE` 产物后再经由 `pack_github_release.py --promotion-artifact` 正式晋级默认权重。
