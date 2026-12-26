# Sinphony Paper v1.6.2 发布说明（V5 Clean 生产默认 + v6.7.1 保真加固 + Issues #1/#2 全量修复）

> 完整安装、模型下载、`llama.cpp` GGUF 加速配置、跨学科盲测与各模式验证边界说明请直接阅读根目录 [README.md](README.md)。
>
> **晋级治理说明（`HOLD_DEFAULT_V5`）**：本版本严格恪守 Fail-Closed 治理，开源 Release 仅分发并默认启用经过验证的 **`V5 Clean`** 生产权重（本地研发实验候选 `V6.5` / `V6.6` / `V7` 尚未在单一运行中同时通过全部 Gate 1–Gate 8，未随开源 Release 分发，亦未设为默认）。`v1.6.2` 完整集成 `v6.7.1` 两阶段 CoT-before-Verdict 事实与语法守卫、统计显著性词锁、Phase 4b 语法精修、确定性结巴/病句门禁、英文首次全称保护、缓存优先秒加载及 GitHub Issues #1/#2 全部修复，使默认 `V5 Clean` 权重开箱即享显著的保真与稳定性提升。

## 一键启动可视化界面

```powershell
# Windows
.\launch_sinphony.ps1

# Linux / macOS
./launch_sinphony.sh
```

打开浏览器访问 `http://127.0.0.1:7860`，在右上角 **「⚙ API 密钥配置」** 中填写您的 **DeepSeek API Key** 与 **腾讯朱雀 API Key** 后，即可直接拖入 `.docx` 或 `.pdf` 论文自动降 AI；若整篇腾讯朱雀 AIGC 率仍超过 `30%`（可调），将自动按朱雀标红窗口精准返工并单调防反弹校验。

## 命令行快速用法

```powershell
# 深度降 AI + 级联洗指纹（默认 V5 Clean，自动优先 llama.cpp GGUF 加速）+ 腾讯朱雀整篇对照
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine cascade -LocalBackend auto -ZhuqueEval merge -ZhuqueTargetPct 30 -ZhuqueMaxRounds 2

# 本地 8GB 显卡改写 + DeepSeek 在线只读事实守卫（不经 DeepSeek 改写，仅做事实与数据配对核查）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine local -LocalBackend auto -ZhuqueEval off

# 纯本地 8GB 显卡 100% 离线零 API 费用模式
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode balanced -Engine local -LocalBackend auto -ZhuqueEval off -NoFactCheck
```
