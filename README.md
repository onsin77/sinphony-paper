# 🌸 Sinphony Paper

> **面向中文学术论文的无反弹降 AIGC 与腾讯朱雀闭环检测工作台（v1.4 · V5 Clean）**
>
> 集成 **DeepSeek 多源语义重构**、**本地 `Qwen3-4B V5` 净版洗指纹模型**、**零标点作弊 / 刚性数据锁 / 严格事实核查** 与 **腾讯朱雀官方 API 闭环靶向再降（整篇超 30% 自动按标红窗口精准返工）**，自带开箱即用的**简洁粉色系本地网页界面**，不需要懂代码也能拖入论文直接降 AI。

## 目录

- [一、安装前准备（先看这里！）](#一安装前准备先看这里)
- [二、Windows 小白保姆级安装教程（共 5 步）](#二windows-小白保姆级安装教程共-5-步)
- [三、Linux / macOS / WSL2 安装说明](#三linux--macos--wsl2-安装说明)
- [四、怎么使用：导入论文 → 自动降 AI → 查看朱雀结果](#四怎么使用导入论文--自动降-ai--查看朱雀结果)
- [五、小白常见问题排查（FAQ）](#五小白常见问题排查faq)
- [六、核心特性与跨学科实测效果](#六核心特性与跨学科实测效果)
- [七、进阶：命令行（CLI）批量运行](#七进阶命令行cli批量运行)
- [八、项目目录结构与合规声明](#八项目目录结构与合规声明)

---

## 一、安装前准备（先看这里！）

### 1. 电脑硬件与空间要求

| 项目 | 推荐配置（效果最好，支持本地洗指纹） | 最低配置（无独显可用，降 AI 强度略弱） |
|---|---|---|
| **操作系统** | Windows 10 / 11（64 位）或 Ubuntu Linux | Windows 10 / 11、Linux 或 macOS |
| **显卡（GPU）** | **NVIDIA 独立显卡 ≥ 8GB 显存**（如 RTX 3060 12G / 3070 / 4060 / 4070 / 5070 等，安装最新 NVIDIA 驱动） | 无 NVIDIA 显卡（需在界面将引擎切换为 **纯 API**，速度较慢） |
| **内存（RAM）** | 16 GB 及以上 | 16 GB |
| **可用硬盘空间** | **至少预留 15 GB**（建议把项目放在 **D 盘 / E 盘**，软件与模型缓存全部留在项目目录 `.cache/` 里，**绝不占 C 盘**） | 至少预留 8 GB |

> 💡 **如何查看自己有没有 NVIDIA 显卡？**
> 在 Windows 任务栏右键 → 打开 **任务管理器** → 点击左侧 **性能** → 看底部有没有 **GPU (NVIDIA GeForce ...)**，点开看 **专用 GPU 内存** 是否 ≥ `8.0 GB`。

### 2. 需要提前准备的 2 个 API Key（自带密钥，隐私安全）

本开源项目**不内置任何人的 API 密钥**，你在网页中填写的密钥**仅保存在你自己电脑的项目 `.env` 文件中**，绝不会上传给第三方：

1. **DeepSeek API Key（`DEEPSEEK_API_KEY`）** — *推荐配置（`级联推荐` / `纯 API` 模式必填；`纯本地离线` 模式可不填）*
   - **用途**：做多视角学术语义重构，以及对高风险数据段做严格事实核查，防止数字、年份、公式被改错。
   - **获取方式**：打开 [platform.deepseek.com](https://platform.deepseek.com) 注册登录 → 左侧 **API keys** → **创建 API key**（以 `sk-` 开头）并按需少量充值（单篇 5000–8000 字论文一般仅需几毛钱人民币）。
2. **腾讯朱雀 API Key（`MAKERS_MODELS_KEY`）** — *用于自动返回降 AI 前后官方 AIGC 率，并开启「超过 30% 自动再降」*
   - **用途**：降 AI 完成后自动调用腾讯朱雀大模型检测接口返回官方整篇 AIGC 占比；如果整篇仍高于 `30%`，自动针对朱雀标红段落精准返工。
   - **获取方式**：前往腾讯朱雀大模型文本检测 / EdgeOne Makers 开放接口申请您自己的 `MAKERS_MODELS_KEY`（如暂未申请，也可先选择 **「暂不检测」** 完成论文降 AI，日后填上 Key 随时补测）。

---

## 二、Windows 小白保姆级安装教程（共 5 步）

全程只需要复制粘贴命令，**不需要自己去官网下载 Python**，跟着下面 5 步走即可。

### 第 1 步：把项目下载到你电脑的非系统盘（例如 D 盘）

**方式 A：不会用 Git（最简单，推荐小白）**
1. 在本 GitHub 页面右上方点击绿色按钮 **`<> Code`** → 点击最下面的 **`Download ZIP`**。
2. 下载完成后，把压缩包解压到 **英文路径**（**非常重要：路径中不要带中文和空格！**），例如：
   `D:\sinphony-paper`
   > 确认打开 `D:\sinphony-paper` 后，里面直接能看到 `README.md`、`launch_sinphony.ps1`、`scripts` 等文件和文件夹（不要多套一层 `sinphony-paper-main\sinphony-paper-main`）。

**方式 B：已安装 Git 的用户**
打开终端运行：
```powershell
git clone https://github.com/Onsin77/sinphony-paper.git D:\sinphony-paper
```

---

### 第 2 步：在项目文件夹里打开 PowerShell，并安装极速工具 `uv`

1. 打开刚才解压好的文件夹 `D:\sinphony-paper`。
2. 在文件夹顶部的**路径地址栏**空白处点一下，输入 `powershell` 然后按 **回车键（Enter）**，会弹出一个蓝色或黑色的命令行窗口，开头显示 `PS D:\sinphony-paper>`。
3. **解除 Windows 脚本运行限制**（避免下一步报红字“禁止运行脚本”，只需执行一次）：
   ```powershell
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
   > 如果弹出提示问是否更改执行策略，输入 `Y` 回车即可。
4. **安装 `uv`**（它会自动帮我们下载 Python 3.12 并极速装好所有依赖）：
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   安装完成后，**关掉当前 PowerShell 窗口，再按上面第 2 条重新打开一次**，输入 `uv --version` 回车；只要显示出版本号（如 `uv 0.x.x`），就说明安装成功！

---

### 第 3 步：一键安装 Python 3.12 与所有依赖包

在刚重新打开的 `PS D:\sinphony-paper>` 窗口中，运行一键安装脚本：

```powershell
.\scripts\setup_windows_uv.ps1
```

- 这一步会自动创建独立虚拟环境 `.venv`，并安装 PyTorch（CUDA 12.8）和所有深度学习依赖，全程约需 **3～10 分钟**（取决于网速）。
- **怎么判断装成功了？**
  看到最后两行打印出类似下面内容，且没有红色报错，就说明完全成功：
  ```text
  CUDA: True (12, 0)   # 括号里数字随显卡型号不同（如 8,9 / 8,6 / 12,0），只要前面是 True 就行
  OK: ...
  ```

> ⚠️ **没有 NVIDIA 独立显卡的电脑看这里**：
> 上面一键脚本最后一步会验证 NVIDIA 显卡，无独显电脑会提示 `CUDA: False`。请改用下面两条命令安装 CPU 版依赖即可（安装后请在网页中选择 **纯 API** 引擎）：
> ```powershell
> uv venv .venv --python 3.12
> uv pip install --python .\.venv\Scripts\python.exe -r requirements-lock.txt
> ```

---

### 第 4 步：下载并安装 Sinphony V5 核心模型权重（约 1 GB）

因为模型权重超过 Git 单文件 100 MB 限制，已托管在 GitHub Releases 页面中（共 2 个压缩包，**必须安装，否则无法运行降 AI**）：

| 文件名 | 大小 | 作用 |
|---|---:|---|
| `sinphony-paper-v1.4-lora-v5-clean.zip` | ~51.5 MB | 本地 `Qwen3-4B` V5 净版洗指纹模型权重 |
| `sinphony-paper-v1.4-proxy-v5-clean.zip` | ~944 MB | 本地 V5 双对齐 AIGC 检测裁判权重 |
| `SHA256SUMS.txt` | <1 KB | 自动校验文件完整性的指纹清单 |

任选下面**一种方式**安装：

**方式 A：一条命令自动在线下载 + 校验 + 解压（网络畅通首选）**
```powershell
.\.venv\Scripts\python.exe scripts\install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.4.0
```

**方式 B：手动浏览器下载后本地安装（适合命令行下载慢 / 用浏览器加速器的用户）**
1. 打开发布页：[https://github.com/Onsin77/sinphony-paper/releases/tag/v1.4.0](https://github.com/Onsin77/sinphony-paper/releases/tag/v1.4.0)
2. 把 `sinphony-paper-v1.4-lora-v5-clean.zip`、`sinphony-paper-v1.4-proxy-v5-clean.zip` 和 `SHA256SUMS.txt` 这 3 个文件下载到项目里的 `downloads` 文件夹（例如 `D:\sinphony-paper\downloads\`）。
3. 在 PowerShell 中运行：
   ```powershell
   .\.venv\Scripts\python.exe scripts\install_models.py --from-dir .\downloads
   ```

**检查权重是否安装成功**：
```powershell
.\.venv\Scripts\python.exe scripts\install_models.py --check
```
只要看到两行都显示 **`[READY  ]`**，就说明模型权重全部就位！
```text
  [READY  ] lora   | checkpoints\dpo_qwen3_4b_v5_clean\final_lora\adapter_model.safetensors
  [READY  ] proxy  | checkpoints\vip_proxy_qwen05b_v5_clean\best\model.safetensors
```

---

### 第 5 步：启动粉色系可视化界面 & 配置你的 API Key

1. **（国内网络强烈推荐）开启 Hugging Face 国内镜像**
   第一次降 AI 时，程序会自动下载开源底座模型（`Qwen/Qwen3-4B`、`BAAI/bge-large-zh-v1.5` 等，共约 8–10 GB，**只下载一次**，保存在 `.cache/huggingface/`）。国内用户启动前请先执行这一行加速：
   ```powershell
   $env:HF_ENDPOINT = "https://hf-mirror.com"
   ```
2. **一键启动 Sinphony Paper 可视化界面**：
   ```powershell
   .\launch_sinphony.ps1
   ```
3. 看到终端提示 `🌸 Sinphony Paper (v1.4.0) is running at http://127.0.0.1:7860` 后，浏览器会自动打开粉色系工作台（若未自动弹出，手动在浏览器地址栏输入 `http://127.0.0.1:7860` 即可）。
4. **填入你的 API Key**：
   - 点击网页右上角的 **「⚙ API 密钥配置」** 按钮；
   - 分别粘贴您的 **DeepSeek API Key** 和 **腾讯朱雀 API Key**；
   - 点击各自旁边的 **「测试连接」**，看到绿色 `✓ 连接正常` 后点击 **「保存到本机 .env」** 即可！

> 🔒 **温馨提示**：运行论文期间**请不要关闭刚才那个黑色的 PowerShell 窗口**（它是后台服务进程）。用完后在窗口里按 `Ctrl + C` 或直接关掉窗口即可退出。下次再用时，直接双击或运行 `.\launch_sinphony.ps1` 就能秒开，**无需重新安装任何东西**！

---

## 三、Linux / macOS / WSL2 安装说明

```bash
# 1. 克隆仓库
git clone https://github.com/Onsin77/sinphony-paper.git
cd sinphony-paper

# 2. 创建 Python 3.12 虚拟环境并安装依赖（推荐先安装 uv: curl -LsSf https://astral.sh/uv/install.sh | sh）
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128

# 3. 下载并校验安装 V5 模型权重
.venv/bin/python scripts/install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.4.0

# 4. 启动可视化界面（国内环境可加 HF_ENDPOINT=https://hf-mirror.com）
HF_ENDPOINT=https://hf-mirror.com ./launch_sinphony.sh
```

---

## 四、怎么使用：导入论文 → 自动降 AI → 查看朱雀结果

进入 `http://127.0.0.1:7860` 后，只需要 3 下点击：

1. **拖入论文**：把你的 `.docx`（Word）或单栏中文学术 `.pdf` 拖进左侧粉色虚线框。
   - 程序会自动识别并**跳过**封面、各级标题、图表题注、公式、表格与参考文献，只改写正文学术段落。
2. **确认参数（新手直接用默认推荐即可）**：

   | 选项 | 新手推荐值 | 说明 |
   |---|---|---|
   | **降 AI 强度** | **深度 `deep`** | 降 AI 最彻底，同时开启严格数据核查不改错数字 |
   | **核心改写引擎** | **级联推荐 `cascade`** | DeepSeek 重构 + 本地 V5 洗指纹（无独显请选 `纯 API`；不想花 DeepSeek 费用请选 `纯本地离线`） |
   | **腾讯朱雀 API 复检** | **整篇对比 `merge`** | 原稿 + 终稿仅调用 2 次朱雀 API，最省额度且贴近整篇查重口径 |
   | **整篇超标自动靶向再降** | **开启（`≤ 30%`，最多 `2` 轮）** | 若整篇朱雀仍超过 `30%`，自动按朱雀标红报告只重做标红段，单调防反弹 |

3. **点击「✦ 开始自动降 AI 并检测」**：
   - **首次运行**需自动下载底座模型（约 8–10 GB，视网速需 5–15 分钟，之后永久缓存在本地 `.cache/`）；
   - **日常运行**一篇 30–50 段（约 6000–10000 字）论文通常需 **10～18 分钟**，右侧实时显示 5 阶段进度条与日志；
   - 完成后可直接看到 **腾讯朱雀原稿 → 降后 AIGC 占比对照**（含闭环精修轨迹）、**逐段红绿 Diff / 左右对照**，并一键下载：
     - ⬇ **降 AI 后 Word（`.docx`）**（完整保留原排版、插图、表格与公式）
     - 📄 **独立静态 HTML 红绿 Diff 审核报告**（可发给导师/同学在任意浏览器核对每一处修改）
     - 📊 **全段落质检 QA JSON**

---

## 五、小白常见问题排查（FAQ）

<details>
<summary><b>Q1：运行 <code>.\scripts\setup_windows_uv.ps1</code> 或 <code>.\launch_sinphony.ps1</code> 时报红字“在此系统上禁止运行脚本”？</b></summary>

这是 Windows PowerShell 的默认安全策略限制。在 PowerShell 里执行一次下面命令并输入 `Y` 确认即可：
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
或者直接绕过策略启动：
```powershell
powershell -ExecutionPolicy Bypass -File .\launch_sinphony.ps1
```
</details>

<details>
<summary><b>Q2：提示“无法将 uv 识别为 cmdlet、函数、脚本文件或可运行程序的名称”？</b></summary>

安装完 `uv` 后必须**关闭当前 PowerShell 窗口并重新打开**，新环境变量才会生效。如果重开仍提示找不到，运行：
```powershell
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
uv --version
```
</details>

<details>
<summary><b>Q3：第一次点“开始降 AI”后卡住很久，或者日志提示连接 Hugging Face 超时 / SSL 报错？</b></summary>

首次运行需要自动从 Hugging Face 下载底座模型（`Qwen/Qwen3-4B`、`BAAI/bge-large-zh-v1.5`、`IDEA-CCNL/Erlangshen-Roberta-110M-NLI`）。国内网络请先在终端设置国内镜像再启动：
```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
.\launch_sinphony.ps1
```
下载完成后全部保存在项目目录 `.cache/huggingface/` 内，以后离线也能直接加载。
</details>

<details>
<summary><b>Q4：提示 <code>CUDA: False</code> 或显存不足 <code>CUDA out of memory</code>？</b></summary>

1. 先确认电脑有 NVIDIA 独立显卡（≥ 8 GB 显存）并已安装最新 [NVIDIA 官方驱动](https://www.nvidia.cn/drivers/)；
2. 降 AI 时请先关闭占显存的游戏、剪辑软件或其它本地大模型（如 Ollama / ComfyUI），确保空余显存 ≥ 6.5 GB；
3. 如果电脑确实没有 NVIDIA 独显，请在界面把「核心改写引擎」改为 **`纯 API`** 即可正常使用。
</details>

<details>
<summary><b>Q5：右上角测试腾讯朱雀提示 <code>HTTP 402 额度已耗尽</code> 或 <code>HTTP 401/403</code>？</b></summary>

- `HTTP 401/403`：请检查朱雀 API Key 是否多复制了空格或换行；
- `HTTP 402`：当前朱雀 Key 的免费/账户额度已用完，更换新 Key 或充值后，在结果页点击 **「重新调用朱雀检测」** 即可补测，无需重新跑降 AI！
</details>

<details>
<summary><b>Q6：导入 PDF 后提示“未提取到正文段落”？</b></summary>

程序原生支持**可复制文字的单栏中文学术 PDF**。如果你的 PDF 是扫描件/纯图片 PDF（鼠标在 PDF 里选不中文字），请先用 WPS / Adobe Acrobat 等工具转为 `.docx` 后再导入。
</details>

<details>
<summary><b>Q7：为什么有极少数段落（如参考文献、纯公式、极低风险政策原话）没有被改写？</b></summary>

这是 Sinphony Paper 的**学术保真保护机制**：
- 参考文献、图注表注、纯数学公式、表格与封面会自动跳过，防止破坏论文格式；
- 原稿本身已经极低风险的政策/引文原话会自动保留，避免无谓改动；
- 所有高风险正文段落均会被强制改写并通过刚性数据锁与事实核查。
</details>

---

## 六、核心特性与跨学科实测效果

### 五重无反弹核心架构（v1.4）

1. **零标点/标签作弊（Anti-Reward-Hacking）**：全链路强制中文全角排版规范化，硬门禁禁止半角标点、英中逗号混用、残留 HTML/XML 标签与幻觉标题编号；
2. **刚性数据/缩写原子锁**：`PlaceholderGuard` 最长匹配原子保护 `GPT-3`/`ResNet-50`、`2024年9月`、`80多万元`、`4497元/亩`、统计量、公式与引文编号 `[1]`；
3. **多源重构 + 强制本地 V5 洗指纹**：DeepSeek 多源重构彻底打破原文骨架，随后强制送入由纯全角中文人类学术真迹微调的本地 `Qwen3-4B V5` 洗去通用大模型解码指纹；
4. **只读 DeepSeek 严格数据核查**：对高风险段与稠密数据段以 `temperature=0.0` 做 fail-closed 事实与数据配对核验，绝不对终稿做二次 API 润色，确保降 AI 零反弹；
5. **腾讯朱雀闭环靶向再降（v1.4 新增）**：整篇合并检测（`merge`）若 AIGC 率仍高于目标阈值（默认 `30%`，可自定义），自动解析朱雀返回的 `segment_labels` 标红区间并映射回具体段落，仅对标红段执行跨段节奏重构 → 本地 V5 洗指纹 → 严格数据核查，并以**单调防反弹回滚**保证只降不升（绿灯段锁死不动）。

### 跨学科盲测实测表现（零标点作弊 · 100% 刚性数据无损）

| 测试论文（学科领域） | 原稿 → V5 **腾讯朱雀整篇 AIGC 占比(`is_merge=true`)** | 原稿 → V5 **整篇人工特征占比** | 本地 V5 单段风险均值 | 两段滑窗 V5 均值 | 终稿事实准确率 | 排版/标签泄露 |
|---|---:|---:|---:|---:|---:|---:|
| **盲测 A《大语言模型综述》**（计算机，49 段） | 64.0% → **`0.0%`** | 36.0% → **`100.0%`** | 0.4145 → **0.1430** | **0.1032** | **100.0%** | `0` |
| **盲测 B《高州荔枝产业振兴》**（农经政策，30 段） | 83.2% → **`0.0%`** | 16.8% → **`100.0%`** | 0.2914 → **0.0912** | **0.0803** | **100.0%** | `0` |
| **盲测 C《脑机接口单指控制》**（神经工程 PDF，23 段） | 10.3% → **`0.0%`** | 89.7% → **`100.0%`** | 0.4408 → **0.1370** | **0.0692** | **100.0%** | `0` |
| **维普对照《Transformer 注意力机制》**（AI，45 段） | 66.9% → **`0.0%`** | 33.1% → **`100.0%`** | 0.4912 → **0.0891** | **0.0615** | **100.0%** | `0` |

---

## 七、进阶：命令行（CLI）批量运行

如果你更偏好批处理或脚本调用，也可直接通过 CLI 运行：

```powershell
# Windows 快捷脚本（自动调用腾讯朱雀；若整篇 AIGC > 30% 自动按朱雀标红窗口靶向返工最多 2 轮）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine cascade -ZhuqueEval merge -ZhuqueTargetPct 30 -ZhuqueMaxRounds 2
.\run_deaigc.ps1 -InputFile "你的论文.pdf"  -Mode deep -Engine cascade -ZhuqueEval full  -ZhuqueTargetPct 25 -ZhuqueMaxRounds 2

# 纯本地 8GB 显卡离线零 API 费用模式（不消耗 DeepSeek 额度）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode balanced -Engine local -ZhuqueEval off

# 直接调用 Python CLI 自定义输出路径
.\.venv\Scripts\python.exe scripts\release_deaigc.py `
  --input "你的论文.docx" `
  --output "exports\你的论文_Sinphony.docx" `
  --mode deep --engine cascade --zhuque-eval merge --zhuque-target-pct 30 --zhuque-max-rounds 2
```

---

## 八、项目目录结构与合规声明

```text
sinphony-paper/
├── app/
│   ├── sinphony_server.py        # 零依赖本地 HTTP 服务与 REST API
│   └── static/index.html         # Sinphony Paper 简洁粉色系 Web GUI
├── src/
│   ├── zhuque_eval.py            # 腾讯朱雀前后评估、标红区间映射与 .env 密钥管理
│   ├── zhuque_client.py          # 腾讯朱雀 API 客户端（缓存 + 预算控制）
│   ├── deepseek_client.py        # DeepSeek API 客户端
│   ├── fact_guard.py             # 三层防反弹事实与学术语气守卫
│   ├── placeholder_guard.py      # 数据/公式/引文/缩写原子锁
│   ├── auto_deaigc_engine.py     # 全角标点规范化与反作弊排版门禁
│   ├── metrics.py                # V5 代理裁判 + BGE + 双向 NLI + PPL
│   └── runtime.py                # 本地隔离缓存与显存环境配置
├── scripts/
│   ├── release_deaigc.py         # Sinphony Paper v1.4 主降 AI 与朱雀闭环引擎
│   ├── pdf_to_clean_docx.py      # 中文学术 PDF -> Word 骨架还原器
│   ├── install_models.py         # GitHub Release 模型权重下载与 SHA-256 安装器
│   ├── pack_github_release.py    # 一键打包 GitHub 发布源码与模型压缩包
│   ├── setup_windows_uv.ps1      # Windows 一键环境安装脚本
│   └── 01_~26_*.py               # 完整 V5 数据构造、SFT/DPO 训练与评测脚本
├── configs/
│   ├── default_config.yaml       # 全局模型与门禁超参配置
│   └── protected_terms.txt       # 学术专名保护词表
├── tests/
│   └── test_pipeline.py          # 全链路自动化回归测试（22/22）
├── launch_sinphony.ps1           # Windows 一键启动粉色 Web 界面
├── launch_sinphony.sh            # Linux/macOS 一键启动粉色 Web 界面
├── run_deaigc.ps1                # Windows CLI 快捷脚本
├── .env.example                  # API 密钥配置模板
├── COMPLIANCE.md                 # 学术合规与数据隐私声明
└── LICENSE                       # MIT License
```

### 合规与学术诚信说明

本工具定位于**消除中文学术论文中的机械化模板表达与降低 AIGC 检测误报**，核心设计强调**忠于作者原意、保护真实实验数据与引文、保留规范中文学术排版**。请勿用于学术造假或抄袭洗稿，详见 [COMPLIANCE.md](COMPLIANCE.md)。

### 开源协议

本项目基于 [MIT License](LICENSE) 开源。
