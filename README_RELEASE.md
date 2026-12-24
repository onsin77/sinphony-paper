# Sinphony Paper v1.6.1 发布说明（V5 Clean 生产默认 + v6.4.3 全链路保真加固 + Fail-Closed 门禁治理）

> 完整安装、模型下载、`llama.cpp` GGUF 加速配置、跨学科盲测与各模式验证边界说明请直接阅读根目录 [README.md](README.md)。
>
> **晋级治理说明（`HOLD_DEFAULT_V5`）**：依据独立审计，实验候选 `V6.4-ckpt50 + V6 Proxy` 虽在纯本地 `v6.4.1` 拿下 9/9 篇官方腾讯朱雀 `0.00%`，但尚未在单一运行中同时通过全部 Gate 1–Gate 8（含异构独立 `deepseek-reasoner` 事实审计与默认 `cascade` 模式官方朱雀复检）。`v1.6.1` 严格恪守 Fail-Closed 治理，将默认生产权重锁定为 **`V5 Clean`**（取代此前提前切默认的 `v1.6.0`），同时完整保留 `v6.4.1` 分层 NLI、`v6.4.2` 本地只读事实核查修复与 `v6.4.3` 公式编号刚性保护/审稿级事实守卫。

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
