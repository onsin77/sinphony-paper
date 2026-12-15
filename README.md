# 🌸 Sinphony Paper

> **面向中文学术论文的无反弹降 AIGC 与腾讯朱雀闭环检测工作台（v1.4 · V5 Clean）**
>
> 集成 **DeepSeek 多源语义重构**、**本地 `Qwen3-4B V5` 净版洗指纹模型**、**零标点作弊 / 刚性数据锁 / 严格事实核查** 与 **腾讯朱雀官方 API 闭环靶向再降（整篇超 30% 自动按标红窗口精准返工）**，并提供开箱即用的**简洁粉色系本地 Web 可视化界面**（RTX 5070 8GB 等 8GB 消费级显卡即可本地运行）。

---

## 核心特性

1. **简洁粉色系可视化工作台（零前端构建依赖）**
   - 一键启动本地 Web GUI（`.\launch_sinphony.ps1`），拖拽导入 `.docx` 或单栏中文学术 `.pdf` 论文；
   - 自动排除参考文献、图表题注与纯公式段落，保留原 Word 标题、表格与公式骨架；
   - 实时展示 5 阶段处理进度与日志，完成后直接返回 **腾讯朱雀降 AI 前后官方 AIGC 率对比**、本地 V5 双视角指标、内置**行内红绿 Diff / 左右对照审核器**，支持一键下载 `.docx`、静态 HTML 审核报告与 QA JSON。
2. **自带密钥（BYOK），隐私安全零泄漏**
   - 本仓库不包含任何第三方 API 密钥；用户在界面右上角 **「⚙ API 密钥配置」** 中填写自己的 **DeepSeek API Key（`DEEPSEEK_API_KEY`）** 与 **腾讯朱雀 API Key（`MAKERS_MODELS_KEY`）**；
   - 密钥仅写入您本机 `.env` 文件（已在 `.gitignore` 中排除），绝不上传至任何第三方服务器，支持界面内一键连通性测试。
3. **v1.3 无反弹五重架构**
   - **零标点/标签作弊（Anti-Reward-Hacking）**：全链路强制中文全角排版规范化，硬门禁禁止半角标点、英中逗号混用、残留 HTML/XML 标签与幻觉标题编号；
   - **刚性数据/缩写原子锁**：`PlaceholderGuard` 最长匹配原子保护 `GPT-3`/`ResNet-50`、`2024年9月`、`80多万元`、`4497元/亩`、统计量、公式与引文编号 `[1]`；
   - **多源重构 + 强制本地 V5 洗指纹**：DeepSeek 多源重构彻底打破原文骨架，随后强制送入由纯全角中文人类学术真迹微调的本地 `Qwen3-4B V5` 洗去通用大模型解码指纹；
   - **只读 DeepSeek 严格数据核查**：对高风险段与稠密数据段以 `temperature=0.0` 做 fail-closed 事实与数据配对核验，绝不对终稿做二次 API 润色，确保降 AI 零反弹；
   - **腾讯朱雀闭环靶向再降（v1.4 新增）**：整篇合并检测（`merge`）若 AIGC 率仍高于目标阈值（默认 `30%`，可自定义），自动解析朱雀返回的 `segment_labels` 标红区间并映射回具体段落，仅对标红段执行跨段节奏重构 → 本地 V5 洗指纹 → 严格数据核查，并以**单调防反弹回滚**保证只降不升（绿灯段锁死不动）。

---

## 跨学科盲测实测表现（零标点作弊 · 100% 刚性数据无损）

| 测试论文（学科领域） | 原稿 → V5 **腾讯朱雀整篇 AIGC 占比(`is_merge=true`)** | 原稿 → V5 **整篇人工特征占比** | 本地 V5 单段风险均值 | 两段滑窗 V5 均值 | 终稿事实准确率 | 排版/标签泄露 |
|---|---:|---:|---:|---:|---:|---:|
| **盲测 A《大语言模型综述》**（计算机，49 段） | 64.0% → **`0.0%`** | 36.0% → **`100.0%`** | 0.4145 → **0.1430** | **0.1032** | **100.0%** | `0` |
| **盲测 B《高州荔枝产业振兴》**（农经政策，30 段） | 83.2% → **`0.0%`** | 16.8% → **`100.0%`** | 0.2914 → **0.0912** | **0.0803** | **100.0%** | `0` |
| **盲测 C《脑机接口单指控制》**（神经工程 PDF，23 段） | 10.3% → **`0.0%`** | 89.7% → **`100.0%`** | 0.4408 → **0.1370** | **0.0692** | **100.0%** | `0` |
| **维普对照《Transformer 注意力机制》**（AI，45 段） | 66.9% → **`0.0%`** | 33.1% → **`100.0%`** | 0.4912 → **0.0891** | **0.0615** | **100.0%** | `0` |

---

## 快速开始（3 步启动）

### 第 1 步：克隆仓库并安装 Python 环境

需要 **Python 3.11–3.13**；推荐使用具备 **8GB+ 显存的 NVIDIA GPU**（如 RTX 4060 / 4070 / 5070，CUDA 12.x）以运行本地 `Qwen3-4B V5` 级联洗指纹模式。

```powershell
git clone https://github.com/Onsin77/sinphony-paper.git
cd sinphony-paper

# Windows 一键创建 .venv 并安装锁定依赖（使用 uv）
.\scripts\setup_windows_uv.ps1
```

> 或手动安装（Linux / macOS / 通用环境）：
> ```bash
> python -m venv .venv
> # 激活虚拟环境后：
> pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128
> ```

### 第 2 步：安装 V5 预训练模型权重

由于模型权重超过 Git 单文件 100 MB 限制，已独立打包发布在 **GitHub Releases** 中（共 2 个压缩包）：

| 压缩包 | 大小 | 解压目标路径 | 作用 |
|---|---:|---|---|
| `sinphony-paper-v1.4-lora-v5-clean.zip` | ~51.5 MB | `checkpoints/dpo_qwen3_4b_v5_clean/final_lora/` | 本地 `Qwen3-4B` V5 净版洗指纹 LoRA |
| `sinphony-paper-v1.4-proxy-v5-clean.zip` | ~944 MB | `checkpoints/vip_proxy_qwen05b_v5_clean/best/` | 本地 V5 双对齐检测裁判权重 |

下载 Releases 中的两个 `.zip` 与 `SHA256SUMS.txt` 到同一目录（例如 `downloads/`），运行安装脚本自动校验 SHA-256 并解压就位：

```powershell
# 方式 A：从本地下载目录安装并校验 SHA-256
.\.venv\Scripts\python.exe scripts\install_models.py --from-dir .\downloads

# 方式 B：直接从 GitHub Release URL 在线下载并安装
.\.venv\Scripts\python.exe scripts\install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.4.0

# 检查权重就绪状态
.\.venv\Scripts\python.exe scripts\install_models.py --check
```

> 注：首次运行时，底座模型（`Qwen/Qwen3-4B`、`BAAI/bge-large-zh-v1.5`、`IDEA-CCNL/Erlangshen-Roberta-110M-NLI`）将自动从 Hugging Face 下载并缓存在项目目录 `.cache/huggingface/` 下。国内环境可设置 `HF_ENDPOINT=https://hf-mirror.com`。

### 第 3 步：启动 Sinphony Paper 可视化界面并配置 API Key

```powershell
# Windows 一键启动并自动打开浏览器（http://127.0.0.1:7860）
.\launch_sinphony.ps1

# Linux / macOS
./launch_sinphony.sh
```

打开网页后：
1. 点击右上角 **「⚙ API 密钥配置」**，分别填入您的：
   - **DeepSeek API Key（`DEEPSEEK_API_KEY`）**：前往 [platform.deepseek.com](https://platform.deepseek.com) 申请；
   - **腾讯朱雀 API Key（`MAKERS_MODELS_KEY`）**：填入您自己的腾讯朱雀大模型检测 API 密钥。
   - 也可直接复制 `.env.example` 为 `.env` 手动填写。
2. 拖入 `.docx` 或 `.pdf` 论文，选择强度（推荐 **`深度 deep`** + **`级联 cascade`** + **`朱雀整篇对比 merge`**）。
3. 点击 **「✦ 开始自动降 AI 并检测」**，等待完成后即可查看朱雀前后 AIGC 率对照、逐段红绿 Diff 并下载降 AI 后的 Word 文档。

---

## 命令行（CLI）使用方式

如果你更偏好批处理或脚本调用，也可直接通过 CLI 运行：

```powershell
# Windows 快捷脚本（自动调用腾讯朱雀；若整篇 AIGC > 30% 自动按朱雀标红窗口靶向返工最多 2 轮）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine cascade -ZhuqueEval merge -ZhuqueTargetPct 30 -ZhuqueMaxRounds 2
.\run_deaigc.ps1 -InputFile "你的论文.pdf"  -Mode deep -Engine cascade -ZhuqueEval full  -ZhuqueTargetPct 25 -ZhuqueMaxRounds 2

# 纯本地 8GB 显卡离线零 API 费用模式（不消耗 DeepSeek 额度）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode balanced -Engine local -ZhuqueEval off

# 直接调用 Python CLI
.\.venv\Scripts\python.exe scripts\release_deaigc.py `
  --input "你的论文.docx" `
  --output "exports\你的论文_Sinphony.docx" `
  --mode deep --engine cascade --zhuque-eval merge --zhuque-target-pct 30 --zhuque-max-rounds 2
```

---

## 项目结构

```text
sinphony-paper/
├── app/
│   ├── sinphony_server.py        # 零依赖本地 HTTP 服务与 REST API
│   └── static/index.html         # Sinphony Paper 简洁粉色系 Web GUI
├── src/
│   ├── zhuque_eval.py            # 腾讯朱雀前后评估服务与 .env 安全密钥管理
│   ├── zhuque_client.py          # 腾讯朱雀 API 客户端（缓存 + 预算控制）
│   ├── deepseek_client.py        # DeepSeek API 客户端
│   ├── fact_guard.py             # 三层防反弹事实与学术语气守卫
│   ├── placeholder_guard.py      # 数据/公式/引文/缩写原子锁
│   ├── auto_deaigc_engine.py     # 全角标点规范化与反作弊排版门禁
│   ├── metrics.py                # V5 代理裁判 + BGE + 双向 NLI + PPL
│   └── runtime.py                # 本地隔离缓存与显存环境配置
├── scripts/
│   ├── release_deaigc.py         # Sinphony Paper v1.3 主降 AI 引擎
│   ├── pdf_to_clean_docx.py      # 中文学术 PDF -> Word 骨架还原器
│   ├── install_models.py         # GitHub Release 模型权重下载与 SHA-256 安装器
│   ├── pack_github_release.py    # 一键打包 GitHub 发布源码与模型压缩包
│   └── 01_~26_*.py               # 完整 V5 数据构造、SFT/DPO 训练与评测脚本
├── configs/
│   ├── base.yaml                 # 全局模型与门禁超参配置
│   └── protected_terms.txt       # 学术专名保护词表
├── tests/
│   └── test_pipeline.py          # 全链路自动化回归测试
├── launch_sinphony.ps1           # Windows 一键启动 Web UI
├── launch_sinphony.sh            # Linux/macOS 一键启动 Web UI
├── run_deaigc.ps1                # Windows CLI 快捷脚本
├── .env.example                  # API 密钥配置模板
├── COMPLIANCE.md                 # 学术合规与数据隐私声明
└── LICENSE                       # MIT License
```

---

## 合规与学术诚信说明

本工具定位于**消除中文学术论文中的机械化模板表达与降低 AIGC 检测误报**，核心设计强调**忠于作者原意、保护真实实验数据与引文、保留规范中文学术排版**。请勿用于学术造假或抄袭洗稿，详见 [COMPLIANCE.md](COMPLIANCE.md)。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
