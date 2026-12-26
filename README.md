# 🌸 Sinphony Paper

> **面向中文学术论文的可追溯降 AIGC、事实核查与腾讯朱雀闭环审核工作台（v1.6.2 · V5 Clean 默认 + v6.7.0 两阶段事实/语病守卫/统计显著性词锁/语法精修/英文全称防截断/缓存优先秒开 + GGUF 加速）**
>
> 集成 **DeepSeek 多源语义重构**、**本地 `Qwen3-4B V5` 净版洗指纹模型（生产默认，开源 Release 仅分发已认证 `V5 Clean` 权重，支持 `llama.cpp` GGUF `Q8_0`/`Q6_K` 极速推理与 Transformers NF4 回退；研发者另可在本地自训实验中显式指定未发布实验权重）**、**风险分层 NLI 守卫 / 确定性结巴与病句门禁 / 统计显著性词锁 / 英文首次全称保护 / 公式编号刚性锁（`EQ_REF`）/ 多重集刚性数据锁 / 通用两阶段 CoT-before-Verdict fail-closed 事实与语法核查（含 Phase 4b `syntax_repair`，可选 `deepseek-reasoner`）/ 零排版泄露门禁 / Word 文献交叉引用域原样保留** 与 **腾讯朱雀官方 API 闭环靶向再降**，自带开箱即用的**简洁粉色系本地网页界面**与逐段红绿 Diff 审核报告。
>
> > ⚠️ **透明定位说明**：第三方 AIGC 检测平台均属持续演化的黑盒算法，任何工具都不应承诺“包过”或替代作者人工终审。本工作台定位于**可追溯、重保真、可核验的中文学术写作去模板化与审核辅助工具**；所有实测数据均标注对应版本、样本范围与核验口径，绝不混版包装。

## 目录

- [一、安装前准备（先看这里！）](#一安装前准备先看这里)
- [二、Windows 小白保姆级安装教程（共 5 步）](#二windows-小白保姆级安装教程共-5-步)
- [三、Linux / WSL2 与 macOS 安装说明](#三linux--wsl2-与-macos-安装说明)
- [四、怎么使用：导入论文 → 自动降 AI → 查看朱雀结果](#四怎么使用导入论文--自动降-ai--查看朱雀结果)
- [五、小白常见问题排查（FAQ）](#五小白常见问题排查faq)
- [六、核心特性与实测基准](#六核心特性与实测基准)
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

### 2. 需要提前准备的 2 个 API Key（自带密钥，明确数据流向）

本开源项目**不内置任何人的 API 密钥**，您在网页中填写的密钥仅保存在本机 `.env` 文件中（已在 `.gitignore` 中排除），**直连对应官方 API，不经过任何第三方中转服务器**：

1. **DeepSeek API Key（`DEEPSEEK_API_KEY`）** — *`级联推荐` / `纯 API` 模式与只读事实核查必填；`纯本地离线` 模式可不填*
   - **用途**：做多视角学术语义重构，以及对高风险数据段做 fail-closed 事实与数据配对核查，防止数字、年份、公式被改错。
   - **获取方式**：打开 [platform.deepseek.com](https://platform.deepseek.com) 注册登录 → 左侧 **API keys** → **创建 API key**（以 `sk-` 开头）并按需少量充值（单篇 5000–8000 字论文一般仅需几毛钱人民币）。
2. **腾讯朱雀 API Key（`MAKERS_MODELS_KEY`）** — *用于自动返回降 AI 前后官方 AIGC 率，并开启「超过阈值自动靶向再降」*
   - **用途**：降 AI 完成后自动调用腾讯朱雀大模型检测接口返回官方整篇 AIGC 占比；如果整篇仍高于设定阈值（默认 `30%`），自动针对朱雀标红窗口精准返工。
   - **获取方式**：前往腾讯朱雀大模型文本检测 / EdgeOne Makers 开放接口申请您自己的 `MAKERS_MODELS_KEY`（如暂未申请，也可先选择 **「暂不检测」** 完成论文降 AI，日后填上 Key 随时补测）。

> 🔒 **数据流向与本地明文缓存说明**：
> - 启用 `cascade` / `api`、事实核查或腾讯朱雀检测时，论文正文段落会经 HTTPS 发送至您配置的 DeepSeek / 腾讯朱雀官方接口；如处理未公开敏感文稿且不希望任何片段离开本机，请使用 **`纯本地离线（local）`** 引擎并关闭朱雀检测与事实核查。
> - 为避免同一段落重复计费，API 响应会按哈希缓存在本机：`reports/deepseek_cache.jsonl` 仅保存生成正文与用量（不存原始请求 `messages`），`reports/zhuque_cache.jsonl` 保存朱雀完整 JSON 响应（含分段片段）；删除单条任务记录不会清空全局缓存，可随时在网页 **「⚙ API 密钥配置 → 清空本地缓存」** 或调用 `POST /api/cache/clear`（支持可选 `purge_stage_caches` / `purge_runs`）一键擦除。
> - 本地 Web 服务默认仅绑定 `127.0.0.1` 并强制校验 `Host` / `Origin` / `Sec-Fetch-Site` / `Content-Type`；如需局域网访问，必须显式传入 `--allow-remote --auth-token <密钥>`，否则拒绝非回环监听。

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
> 上面一键脚本最后一步会验证 NVIDIA 显卡，无独显电脑会提示 `CUDA: False`。请改用下面两条命令安装 CPU 版依赖即可（不依赖 `cu128` 锁文件，安装后请在网页中选择 **纯 API** 引擎）：
> ```powershell
> uv venv .venv --python 3.12
> uv pip install --python .\.venv\Scripts\python.exe torch torchvision transformers accelerate peft trl datasets huggingface_hub sentence-transformers safetensors pymupdf python-docx pyyaml numpy scipy scikit-learn
> ```

---

### 第 4 步：下载并安装 Sinphony V5 核心模型权重（生产默认，约 1 GB）

因为模型权重超过 Git 单文件 100 MB 限制，已托管在 GitHub Releases 页面中（共 2 个压缩包，**必须安装，否则无法运行降 AI**；按 Fail-Closed 晋级门禁，`v1.6.2` 生产默认与开源 Release 分发权重严格维持 **`V5 Clean`**）：

| 文件名 | 大小 | 作用 |
|---|---:|---|
| `sinphony-paper-v1.6.2-lora-v5-clean.zip`（兼容旧版 `v1.6.1` / `v1.5` V5 包） | ~51.5 MB | 本地 `Qwen3-4B V5` 净版洗指纹模型权重（生产默认） |
| `sinphony-paper-v1.6.2-proxy-v5-clean.zip`（兼容旧版 `v1.6.1` / `v1.5` V5 包） | ~944 MB | 本地 `V5` 双对齐 AIGC 检测裁判权重（生产默认） |
| `SHA256SUMS.txt` | <1 KB | **强制校验**文件完整性的 SHA-256 指纹清单 |

任选下面**一种方式**安装：

**方式 A：一条命令自动在线下载 + 校验 + 解压（网络畅通首选）**
```powershell
.\.venv\Scripts\python.exe scripts\install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.2
```

**方式 B：手动浏览器下载后本地安装（适合命令行下载慢 / 用浏览器加速器的用户）**
1. 打开发布页：[https://github.com/Onsin77/sinphony-paper/releases](https://github.com/Onsin77/sinphony-paper/releases)
2. 把权重压缩包和 `SHA256SUMS.txt` 这 3 个文件下载到项目里的 `downloads` 文件夹（例如 `D:\sinphony-paper\downloads\`）。
3. 在 PowerShell 中运行（默认强制校验 SHA-256，缺清单或不匹配将拒绝安装）：
   ```powershell
   .\.venv\Scripts\python.exe scripts\install_models.py --from-dir .\downloads
   ```

**（强烈推荐）准备 `llama.cpp` 并导出 GGUF 权重启用极速加速**：
如果您希望本地 `Qwen3-4B V5` 阶段大幅提速（避免 Windows 下 Transformers NF4 逐段串行慢速解码），请先准备好 `llama.cpp` 运行时与转换脚本，再一次性导出 `Q8_0` / `Q6_K` GGUF 权重（未准备时 `--local-backend auto` 会打印告警并自动回退至 Transformers NF4）：

1. **下载 `llama.cpp` 预编译二进制**（[ggml-org/llama.cpp Releases](https://github.com/ggml-org/llama.cpp/releases)）：
   - Windows NVIDIA 显卡用户：下载对应 CUDA 版本的 `llama-b*-bin-win-cuda-*.zip` 与同页的 `cudart-llama-bin-win-cuda-*.zip`，全部解压到项目目录 `.cache\llama_cpp\`（确保该目录下直接包含 `llama-server.exe`、`llama-quantize.exe` 及 CUDA DLL）；
   - Linux NVIDIA 显卡用户：下载对应发行版或自行编译 `llama-server`、`llama-quantize` 放入 `.cache/llama_cpp/`（也可放入系统 `PATH` 或通过环境变量 `SINPHONY_LLAMA_SERVER` 指定路径）。
2. **获取 HF→GGUF 转换脚本与 `gguf` 依赖**（仅首次导出 GGUF 时需要）：
   - 从 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 仓库将 `convert_hf_to_gguf.py`（以及 `gguf-py/` 或执行 `uv pip install --python .\.venv\Scripts\python.exe gguf`）放置到 `.cache/llama_cpp/convert_hf_to_gguf.py`。
3. **一次性融合并量化 V5 Clean LoRA 权重到 `checkpoints/gguf_v5_clean/`**：
   ```powershell
   .\.venv\Scripts\python.exe scripts\export_v5_gguf.py --quants Q8_0 Q6_K
   ```

**检查权重完整性是否通过**：
```powershell
.\.venv\Scripts\python.exe scripts\install_models.py --check
```
该命令会逐项校验必需权重文件、JSON 配置、`.safetensors` 二进制张量头边界与已安装 SHA-256 完整性清单（`.sinphony_integrity_sha256.json`）：损坏会报 `[CORRUPT]`，缺少 SHA-256 清单会报 `[UNVERIF]` 并返回非零退出码（若为开发者本地自训权重且未经过 Release 压缩包安装，可附加 `--allow-unverified` 仅做结构与张量头校验）。看到两行都显示 **`[READY  ]`**，即说明官方权重完整就位！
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
3. 看到终端提示 `🌸 Sinphony Paper (v1.6.2) is running at http://127.0.0.1:7860` 后，浏览器会自动打开粉色系工作台（若未自动弹出，手动在浏览器地址栏输入 `http://127.0.0.1:7860` 即可）。
4. **填入你的 API Key**：
   - 点击网页右上角的 **「⚙ API 密钥配置」** 按钮；
   - 分别粘贴您的 **DeepSeek API Key** 和 **腾讯朱雀 API Key**；
   - 点击各自旁边的 **「测试连接」**，看到绿色 `✓ 连接正常` 后点击 **「保存到本机 .env」** 即可！

> 🔒 **温馨提示**：运行论文期间**请不要关闭刚才那个黑色的 PowerShell 窗口**（它是后台服务进程）。用完后在窗口里按 `Ctrl + C` 或直接关掉窗口即可退出。下次再用时，直接双击或运行 `.\launch_sinphony.ps1` 就能秒开，**无需重新安装任何东西**！

---

## 三、Linux / WSL2 与 macOS 安装说明

> 说明：本项目以源码目录内独立 `.venv` 方式运行（不作为 wheel 包安装）。`requirements-lock.txt` 锁定了 Linux/Windows 的 CUDA 12.8 环境；**macOS 或无 NVIDIA 独显设备**请改用下方的 CPU / 纯 API 安装步骤，避免拉取 `cu128` 轮子。

**Linux / WSL2（NVIDIA GPU · CUDA 12.8）**：
```bash
# 1. 克隆仓库
git clone https://github.com/Onsin77/sinphony-paper.git
cd sinphony-paper

# 2. 创建 Python 3.12 虚拟环境并安装 CUDA 12.8 依赖（推荐先安装 uv: curl -LsSf https://astral.sh/uv/install.sh | sh）
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match

# 3. 下载并校验安装生产默认 V5 Clean 模型权重（兼容旧版 v1.6.1 / v1.5 权重）
.venv/bin/python scripts/install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.2

# 4. 启动可视化界面（国内环境可加 HF_ENDPOINT=https://hf-mirror.com）
HF_ENDPOINT=https://hf-mirror.com ./launch_sinphony.sh
```

**macOS / 无独显 CPU 环境（界面选「纯 API」引擎）**：
```bash
git clone https://github.com/Onsin77/sinphony-paper.git
cd sinphony-paper
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision transformers accelerate peft trl datasets \
  huggingface_hub sentence-transformers safetensors pymupdf python-docx pyyaml numpy scipy scikit-learn
.venv/bin/python scripts/install_models.py --release-base-url https://github.com/Onsin77/sinphony-paper/releases/download/v1.6.2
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
   | **核心改写引擎** | **级联推荐 `cascade`** | DeepSeek 多源重构 + 本地 V5 洗指纹（无独显请选 `纯 API`；仅本地 4B 改写可选 `纯本地`，配合勾选或关闭事实核查自由权衡离线与精审） |
   | **腾讯朱雀 API 复检** | **整篇对比 `merge`** | 原稿 + 终稿仅调用 2 次朱雀 API，最省额度且贴近整篇查重口径 |
   | **整篇超标自动靶向再降** | **开启（`≤ 30%`，最多 `2` 轮）** | 若整篇朱雀仍超过 `30%`，自动按朱雀标红报告只重做标红段，单调防反弹 |

3. **点击「✦ 开始自动降 AI 并检测」**：
   - **首次运行**需自动下载底座模型（约 8–10 GB，视网速需 5–15 分钟，之后永久缓存在本地 `.cache/`）；
   - **日常运行**：一篇 35 段（约 7000 字）论文，启用 **GGUF `llama.cpp` 加速**在 RTX 5070 Laptop 8GB 上全流程单稿实测约 **8.1 分钟（486.1 s）**（Transformers NF4 基线模式显著更慢）；右侧实时显示 5 阶段进度条与日志；
   - 完成后可直接看到 **腾讯朱雀原稿 → 降后 AIGC 占比对照**（含闭环精修轨迹、单侧失败部分结果或超额状态）、**逐段红绿 Diff / 左右对照**，并一键下载：
     - ⬇ **降 AI 后 Word（`.docx`）**（自动保护脚注/批注/修订/超链接/公式/含行内混排样式段与跨段域，按独立域对象原样保留正文中的 Word 实时文献交叉引用域 `REF _Ref...` 上标，并在回写后做 XML 完整性自检）
     - 📄 **独立静态 HTML 红绿 Diff 审核报告**（顶部完整展示改写段指标、朱雀结果与闭环异常提示，可发给导师/同学在任意浏览器逐段核对）
     - 📊 **全段落质检 QA JSON**（诚实拆分“严格洁净已核验 / 语气复核 / 未核验 / 回退原文 / 核验失败”，并记录 `local_gen_stats` 本地生成吞吐统计）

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
<summary><b>Q7：为什么有极少数段落（如参考文献、纯公式、含复杂行内混排或极低风险原话）没有被改写？</b></summary>

这是 Sinphony Paper 的**学术保真与安全保护机制**：
- 参考文献、图注表注、纯数学公式、表格、封面、脚注/批注/修订/跨段域以及含局部混排格式的段落会自动跳过，防止破坏论文排版与 XML 结构；
- 原稿本身已经极低风险的政策/引文原话会自动保留，避免无谓改动；
- 高风险正文段落会优先进入改写、数据锁与严格事实核查；若全部候选均未能同时通过刚性数据锁、严格事实核查与单调降风险门禁，系统宁可保守保留原稿并显式标注（例如下述 Arm B 单稿实测中，32 个高风险段共有 31 段改写通过、1 段保守保留原稿），绝不输出疑似篡改事实的文本。
</details>

---

## 六、核心特性与实测基准

### 五重可追溯保真架构（v1.6.2 · V5 Clean 默认 + v6.7.0 全链路加固）

1. **零标点/排版作弊与结巴/病句硬门禁（Anti-Reward-Hacking）**：全链路强制中文全角排版规范化，硬门禁拦截半角标点、英中逗号混用、未闭合中文引号/括号、残留 HTML/尖括号标签、新增幻觉英文缩写、标点多余空格、连续短语复读、**本地 4B 词结巴/杂糅病句（`v6.7.0` 扩展“由于…使得”“超过…以上”“的被”等规则）**、一逗到底超长句与幻觉标题编号；
2. **`Counter` 多重集刚性数据锁 + 公式编号保护（`EQ_REF`）+ 英文首次全称保护 + Word 域完整性保护**：`PlaceholderGuard` 对数值、年份、统计量、公式、缩写词及 **公式/方程编号引用（如 `公式(4)`、`式（1）和（2）`）** 执行多重集精确保护并结合**数值—实体邻域绑定**与**首次双语全称防截断**校验；DOCX 回写自动跳过脚注、批注、修订、超链接、含行内局部样式与跨段域，对正文中的非歧义 **Word 实时文献交叉引用域（`REF _Ref...`）** 原样保留并在回写后执行 XML 完整性回滚守卫；
3. **多源重构 + 本地 `Qwen3-4B V5` 洗指纹（`llama.cpp` GGUF `Q8_0`/`Q6_K` 极速加速 + 缓存优先秒开）**：生产默认与开源 Release 分发权重严格维持 **`V5 Clean`**（`HOLD_DEFAULT_V5`；`V6.5` / `V6.6` / `V7` 仅作本地自训实验对照，不随 Release 分发）；Phase 3 采用紧致+多样双温洗指纹、批次 `/tokenize` 缓存与零折损逐段实时进度反馈；全部 HuggingFace 本地权重与裁判模型采用 **缓存优先 `local_files_only=True` 秒加载 + `hf-mirror.com` 自动回退**，彻底消除大陆网络下已缓存模型启动超时卡死；
4. **风险分层 NLI 守卫 + 通用两阶段 CoT-before-Verdict fail-closed 事实与语法核查（可选 `deepseek-reasoner`）**：按原稿 AI 风险自动分层限制双向 NLI 矛盾上限（低风险 `≤0.06` / 中风险 `≤0.10` / 高风险 `≤0.14` 本地或 `≤0.20` 在线核查）并叠加平滑排序惩罚；`src/fact_guard.py` 新增**统计显著性词确定性红线锁**与 `mode=deep` **两阶段事实/语病细审**（配合 Phase 4b `syntax_repair` 语法精修），同时支持 `cascade`、`api` 与 `local` 引擎（默认 `deepseek-chat`，可传 `--fact-critic-model deepseek-reasoner` 启用推理模型精审；传 `--no-fact-check` 严格保持 100% 离线零外发）；
5. **腾讯朱雀官方 API 闭环靶向再降 + 异构独立 Gate 8 治理**：整篇合并检测（`is_merge=true`）若高于目标阈值（默认 `30%`），自动解析 `segment_labels` 标红窗口并映射回段落精准返工；研发评测严格执行异构独立 `deepseek-reasoner` Gate 8（拒绝同裁判循环自洽）与 `pack_github_release.py` Fail-Closed 晋级门禁。

### 执行模式验证边界与跨学科盲测汇总（严格恪守 `HOLD_DEFAULT_V5`）

> ⚠️ **诚实验证边界（各运行模式状态一览）**：
>
> | 执行模式 | 当前默认权重 | 9 篇盲测官方朱雀（Gate 1–2） | 异构独立事实审计（Gate 8） | 治理状态 |
> |---|---|---|---|---|
> | **`cascade + fact-check`（默认 Web/CLI 引擎）** | `V5 Clean` | **已全量实测**（`v6.7.0` 三臂公平消融：V5 `8.18%` `6/9` / `V5+V6P` `4.54%` `7/9` / 实验 `V7` **`4.43%` `6/9`**，conf **`0.1509`**；另参考 `v6.6.0` 实验 `V6.6` `0.00%` `9/9`） | `v6.7.0` `deepseek-reasoner`（100% 覆盖）：V5 `87.7%` / `V5+V6P` `82.5%` / **`V7` `89.7%`**（全洁净 **`85.9%`**，全项目新高，仍 `<97%`） | **`HOLD_DEFAULT_V5`** |
> | **`local + no-fact`（100% 离线）** | `V5 Clean` | **已全量实测**（`v6.4.1`：V5 `1.19%` / 实验 `V6.4-ckpt50` **`0.00%` 9/9**） | `v6.4.1` `deepseek-chat`: V5 `94.7%` / `V6.4-ckpt50` `95.6%`（均 `<97%`） | **`HOLD_DEFAULT_V5`** |
> | **`local + fact-check`（本地生成 + 只读核查）** | `V5 Clean` | `v6.4.2` 因朱雀 Key 达 50 万上限未完成（0/9） | `v6.4.2` `deepseek-reasoner`: V5 `51.2%` / `V6.4-ckpt50` **`58.4%`**（均 `<97%`） | **`HOLD_DEFAULT_V5`** |
>
> **数据治理与晋级纪律披露**：`V6.5`（`data/v65`）已彻底清零此前 `data/v64` 的 `P2-2` 遗留（`0` 条 `<140` 字、`0` 条 `<3` 句、`33/33` 篇全覆盖、`0` 条非 strict 负例、`0` 盲测与验证集泄漏；另如实披露 33 篇训练集下 4 个非 CS 学科唯一物理 chunk 上限为 `23/28/12/25`）。在未产出**单一运行同时通过 Gate 1–Gate 8（`verdict = PROMOTE_ELIGIBLE`）** 的完整证据产物前，生产默认权重绝不切换。

#### 1. `v6.4.1` 零泄漏跨学科 9 篇封印盲测（纯本地 `--engine local --mode deep --no-fact-check` · 全量官方朱雀）

> 脱敏证据：[docs/V6_4_1_VERIFICATION_REPORT.md](docs/V6_4_1_VERIFICATION_REPORT.md)、[docs/benchmarks/v641_unified_fair_ab_summary.json](docs/benchmarks/v641_unified_fair_ab_summary.json)（`verdict = HOLD_DEFAULT_V5`）。

| 指标（纯本地 `--no-fact-check`，零 API 改写） | V5（生产默认） | V5+V6P（消融） | V6（实验） | V6.2（实验） | V6.4-ckpt50（实验候选） |
|---|---:|---:|---:|---:|---:|
| **官方腾讯朱雀 AI 均值（AI 原稿 `28.25%`）** | 1.19% | 0.99% | 1.06% | 3.00% | **0.00%** |
| **腾讯朱雀 `0.00%` 篇数 / 9（软置信度均值）** | 8/9 (`0.0580`) | 8/9 (`0.0634`) | 8/9 (`0.0564`) | 8/9 (`0.0552`) | **9/9 (`0.0259`)** |
| **改写覆盖段数 / 121（高风险原样保留数）** | 76 (`3`) | 80 (`3`) | 93 (`2`) | 84 (`3`) | **90 (`0`)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9575 / 0.9728 | 0.9600 / 0.9745 | 0.9757 / 0.9816 | 0.9698 / 0.9792 | 0.9607 / 0.9704 |
| **NLI 双向矛盾（改写段篇均 `≤0.009` / 全段）** | 0.0060 / 0.0037 | 0.0088 / 0.0053 | 0.0066 / 0.0051 | 0.0064 / 0.0038 | 0.0081 / 0.0061 |
| **刚性数据锁 / 排版 / 幻觉英文 / 多余空格** | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 |
| **DeepSeek `deepseek-chat` 事实 `factual_ok`（纯本地）** | 72/76 (`94.7%`) | 74/80 (`92.5%`) | 86/93 (`92.5%`) | 78/84 (`92.9%`) | **86/90 (`95.6%`)** |
| **单篇平均耗时（同机器 `Q8_0`）** | 84.8 s | 82.5 s | 77.7 s | 72.3 s | 74.3 s |

#### 2. `v6.7.0` 零瑕疵 61 篇 + 甜区 DPO `V7` 生产默认 `cascade+fc` 三臂公平消融（全量 9/9 朱雀 + 100% `deepseek-reasoner` 审计，`HOLD_DEFAULT_V5`）

> 详细报告：[docs/V7_VERIFICATION_REPORT.md](docs/V7_VERIFICATION_REPORT.md)；脱敏汇总：[docs/benchmarks/v7_cascade_unified_fair_ab_summary.json](docs/benchmarks/v7_cascade_unified_fair_ab_summary.json)。  
> **透明消融与权衡说明**：本轮正式补齐同管线 `V5` vs `V5+V6P`（消融） vs `V7` 三臂全量公平对比（全部 27 篇完成官方腾讯朱雀 9/9 实测与异构独立 `deepseek-reasoner` 4096 tok 100% 覆盖）。在 `v6.7.0` 两阶段严格事实/语病守卫下，`V7` 全面领先同管线 `V5`（朱雀均值 **`4.43%` vs `8.18%`**、软置信度 **`0.1509` vs `0.2004`**、独立事实率 **`89.7%` vs `87.7%`**、全洁净率 **`85.9%` vs `84.2%`**、改写覆盖 **`78` vs `57` 段**、高风险放弃率 **`8.3%` vs `31.0%`**、BGE **`0.9726` vs `0.9615`**、门禁前幻觉英文 **`0.54%` vs `3.26%`**、单篇耗时 **`165.9 s` vs `172.0 s`**），并清晰验证 `V7` 生成器独立于 `V6 Proxy` 的增益（对比 `V5+V6P`：事实率 **`+7.2 pp`**、高风险放弃率 **`30.6% → 8.3%`**）。因 `v6.7.0` 严格事实回退导致 2 篇高风险原稿段留存（`4.43%` 距 Gate 1 阈值 `<4.33%` 差 `0.10 pp`，`0.00%` 篇数 `6/9 < 8/9`），且 Gate 8 仍低于 `97%` 硬阈值，严格执行 **`HOLD_DEFAULT_V5`**。

| 指标（`v6.7.0` 同管线 `--engine cascade --mode deep --with-fact-check`） | `v6.7.0` **V5**（生产默认） | `v6.7.0` **V5+V6P**（消融臂） | **`v6.7.0` V7（实验候选）** |
|---|---:|---:|---:|
| **官方腾讯朱雀 AI 均值 / `0.00%` 篇数（AI 原稿 `28.25%`）** | `8.18%` / `6/9`（conf `0.2004`） | `4.54%` / **`7/9`**（conf `0.1745`） | **`4.43%`** / `6/9`（conf **`0.1509`**, vs V5 **`-3.75 pp`**） |
| **异构独立 `deepseek-reasoner` `factual_ok`（100% 覆盖）** | 50/57 (`87.7%`) | 52/63 (`82.5%`) | **70/78 (`89.7%`)**（`cascade+fc` 历史新高） |
| **异构独立 `deepseek-reasoner` `fully_clean`（sev）** | 48/57 (`84.2%`, sev=5) | 52/63 (`82.5%`, sev=4) | **67/78 (`85.9%`, sev=8)** |
| **改写覆盖段数 / 121（高风险原样保留 / 总高风险）** | 57 (`13/42`, 31.0%) | 63 (`11/36`, 30.6%) | **78 (`3/36`, 8.3%)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9615 / 0.9826 | 0.9693 / 0.9831 | **0.9726** / 0.9825 |
| **NLI 双向矛盾（改写段篇均 `≤0.009` / 微观 / 最大）** | 0.0049 / 0.0049 / 0.0541 | 0.0045 / 0.0041 / 0.0579 | **0.0057** / 0.0051 / 0.0695（**OK**） |
| **门禁前本地候选幻觉英文率（`stage_cache`）** | 16/491 (`3.26%`) | 16/505 (`3.17%`) | **3/555 (`0.54%`)**（`6.0×` 优于 V5） |
| **单篇平均耗时（同机器 `Q8_0`）** | 172.0 s | 183.7 s | **165.9 s**（三臂最快） |
| **终稿刚性锁（含 `EQ_REF`）/ 排版 / 幻觉英文 / 多余空格** | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | **100% / 0 / 0 / 0** |
| **最终 Fail-Closed 判定（`verdict`）** | 基线 | `HOLD_DEFAULT_V5` | **`HOLD_DEFAULT_V5`**（`7/10` 通过） |

#### 3. 历史参照：`v6.6.0`（61 篇 `V6.6` 首破 `9/9` 朱雀 `0.00%`）与 `v6.5.0` / `v6.4.3` 生产默认 `cascade+fc` 对照（`HOLD_DEFAULT_V5`）

> 详细报告：[docs/V6_6_VERIFICATION_REPORT.md](docs/V6_6_VERIFICATION_REPORT.md)、[docs/V6_5_VERIFICATION_REPORT.md](docs/V6_5_VERIFICATION_REPORT.md)、[docs/V6_4_3_VERIFICATION_REPORT.md](docs/V6_4_3_VERIFICATION_REPORT.md)；脱敏汇总：[docs/benchmarks/v66_cascade_unified_fair_ab_summary.json](docs/benchmarks/v66_cascade_unified_fair_ab_summary.json)、[docs/benchmarks/v65_cascade_zq_unified_fair_ab_summary.json](docs/benchmarks/v65_cascade_zq_unified_fair_ab_summary.json)。  
> **透明归因与权衡说明**：全部对比臂均由完全冻结的异构独立 `deepseek-reasoner`（4096 tok、独立提示词与独立缓存，100% 覆盖）完成无循环事实审计。**① 权衡披露**：`V6.6`（`v6.6.0`）在生产默认 `cascade+fc` 下实现官方腾讯朱雀 **`9/9` 全部 `0.00%`**（软置信度 `0.0495`、`9/10` 门禁通过）并覆盖 `85` 段，但相比 `V6.5`（`v6.5.0` 跨管线参考：`2.27%`、`7/9`、`73` 段、`86.3%` 事实率），其独立事实率回退了 `-7.5pp`（`78.8%` vs `86.3%`），属抗检测强度与事实精细度之间的权衡，并非全维度 Pareto 改进；**② 消融边界**：`v66_cascade` 2 臂未单独跑 `V5+V6P` 消融（`V5` 用 V5 Proxy、`V6.6` 用 V6 Proxy），规划在下一轮同管线评测中补齐 `V5+V6P` 消融臂；因 Gate 8 仍低于 `97%` 硬阈值，严格保持 **`HOLD_DEFAULT_V5`**。

| 指标（生产默认 `--engine cascade --mode deep --with-fact-check`） | `v6.4.3` V5（旧基线，跨管线参考） | `v6.6.0` V5（生产默认，同管线） | `v6.5.0` V6.5（33 篇，跨管线参考） | **`v6.6.0` V6.6（61 篇本地实验，同管线）** |
|---|---:|---:|---:|---:|
| **官方腾讯朱雀 AI 均值 / `0.00%` 篇数（AI 原稿 `28.25%`）** | 未缓存 | `4.30%` / `6/9`（conf `0.1078`） | `2.27%` / `7/9`（conf `0.0962`） | **`0.00%` / `9/9`**（conf **`0.0495`**, **Gate 1–2 PASS**） |
| **异构独立 `deepseek-reasoner` `factual_ok`** | 41/75 (`54.7%`) | 48/62 (`77.4%`) | **63/73 (`86.3%`)** | 67/85 (`78.8%`) |
| **异构独立 `deepseek-reasoner` `fully_clean`（sev）** | 40/75 (`53.3%`, sev=17) | 48/62 (`77.4%`, sev=4) | **62/73 (`84.9%`, sev=5)** | 66/85 (`77.6%`, sev=9) |
| **改写覆盖段数 / 121（高风险原样保留）** | 75 (`6`) | 62 (`6`) | 73 (`3`) | **85 (`5`)** |
| **BGE 语义保真（改写段 / 全段均值）** | 0.9587 / 0.9744 | 0.9702 / 0.9845 | 0.9656 / 0.9784 | **0.9693 / 0.9782** |
| **NLI 双向矛盾（改写段篇均 `≤0.009` / 最大 / `>0.05`段）** | 0.0068 / 0.0797 / 1 | **0.0053** / 0.0382 / 0 | 0.0066 / 0.1224 / 1 | **0.0065** / 0.0753 / 1（**OK**） |
| **门禁前本地候选幻觉英文率（`stage_cache`）** | 22/483 (`4.55%`) | 14/478 (`2.93%`) | 2/549 (`0.36%`) | **1/553 (`0.18%`)**（`16.3×` 优于 V5） |
| **单篇平均耗时（同机器 `Q8_0`）** | 136.0 s | 138.2 s | 174.0 s | **133.6 s**（快于 V5） |
| **终稿刚性锁（含 `EQ_REF`）/ 排版 / 幻觉英文 / 多余空格** | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | 100% / 0 / 0 / 0 | **100% / 0 / 0 / 0** |
| **最终 Fail-Closed 判定（`verdict`）** | 基线 | 基线 | `HOLD_DEFAULT_V5` | **`HOLD_DEFAULT_V5`**（`9/10` 通过） |

### v1.5 历史级联单稿工程快照（RTX 5070 Laptop 8GB · 单篇中文课程综述，35 段正文）

> ⚠️ **诚实证据、版本归属与已知边界说明（请先阅读）**：
> - **受版本控制的脱敏摘要证据**：完整逐段 QA 原件含真实个人课程论文文本与本机路径（位于 `.gitignore` 排除的 `reports/verify_v15_teyi/`，不随开源仓库分发）；为方便外部核对下表全部统计数字，仓库已同步收录零正文、零个人路径的脱敏汇总 JSON：[docs/benchmarks/v15_teyi_summary_sanitized.json](docs/benchmarks/v15_teyi_summary_sanitized.json)。
> - **采集时间与基线版本**：以下快照采集于 **2026-12-15 至 2026-12-16**（基于提交 `26e3f36` 之上的 v1.5 开发工作区，早于最终安全/并发加固提交），参数均为 `--mode deep --engine cascade --zhuque-eval merge`。其中 Arm A 运行于 SSL 容错修复前，其腾讯朱雀请求以 `api_error`（`SSL: UNEXPECTED_EOF_WHILE_READING`）结束且未留存复测 JSON，因此下表如实标注 `api_error（未完成）`；Arm B 完成了完整 5 阶段流程与朱雀整篇复检。
> - **已知边界（R-15 未重建盲测集）**：本表仅代表**单篇文稿的开发态工程快照**，仓库**尚未**建立无泄漏独立训练与跨学科分组留出的外部盲测基准；本地 V5 代理风险分与洗指纹模型存在训练/筛选同源性，**仅作管线内部排序参考，不作为外部泛化证明**（详见 [COMPLIANCE.md](COMPLIANCE.md) 第 5 条）。本轮新增的 `local_gen_stats`（精确 `tok/s` 统计）将在后续新跑出的 QA JSON 中自动落盘，下表历史快照不补充未落盘的吞吐数字。

| 留存产物指标 | Arm A：`transformers` NF4 + LoRA（基线快照） | Arm B：`llama.cpp` GGUF `Q8_0`（4 路批处理快照） | 产物核对说明 |
|---|---:|---:|---|
| **端到端总耗时（`elapsed_sec`）** | `4231.63 s`（70.5 分钟） | **`486.10 s`（8.1 分钟）** | 端到端耗时缩短约 `8.7×`（含 DeepSeek、本地推理、验证与朱雀） |
| **腾讯朱雀整篇 AIGC 占比（`is_merge=true`）** | `api_error`（未完成，SSL EOF） | **`100.0% → 0.0%`** | Arm B 首轮即达标（`≤ 30%`，`stop_reason=already_below_target`） |
| **腾讯朱雀整篇人工特征 / Softmax 置信度** | `api_error`（`whole_doc=null`） | **`0.0% → 100.0%` / `0.9999 → 0.0263`** | 以真实朱雀整篇返回 JSON 为准 |
| **改写段数 / 高风险改写段数** | `33 / 35`（高风险 `32 / 32`） | **`32 / 35`（高风险 `31 / 32`）** | Arm B 中 1 个高风险段保守保留原稿 |
| **内部 V5 单段 / 两段滑窗均值（仅内部参考）** | `0.8447 → 0.2037` / `0.0883` | **`0.8447 → 0.1717` / `0.0552`** | 同源代理分，不代表外部盲测 |
| **BGE 语义相似度（改写段 / 全篇含未改写）** | `0.9221` / `0.9265` | **`0.9463` / `0.9509`** | 优先关注改写段均值（避免未改写段 `1.0` 拉高） |
| **NLI 矛盾度均值（改写段 / 全篇）** | `0.0037` / `0.0035` | **`0.0042` / `0.0038`** | 均 `< 0.5%` |
| **刚性数据/引文锁通过（改写段 / 全篇）** | `33/33`（`100%`） / `35/35` | **`32/32`（`100%`） / `35/35`** | 确定性多重集数据锁通过（不含语义等价证明） |
| **LLM 事实核查拆分（洁净 / 语气复核 / 未核验 / 失败）** | `32 / 1 / 0 / 0`（严格洁净 `32/33`） | **`32 / 0 / 0 / 0`（严格洁净 `32/32`）** | 不含未改写段（Arm A 2 段、Arm B 3 段） |
| **排版/标点/标签/复读泄露（`ascii_cjk_punc_leaks`）** | `0` | **`0`** | 零泄露 |
| **Word 实时文献交叉引用域（`REF _Ref`）留存** | `84 / 88`（旧版同显示文本折叠掉 4 个） | **`88 / 88`** | 本轮已改为对同显示文本多异域歧义段保守跳过 + XML 回滚守卫 |

- **Phase 5b 真实朱雀闭环触发单次验证快照（`phase5b_live_result.json`）**：另取该稿 4 段原稿触发真实闭环精修（初检 `ai_pct = 100.0%`，`confidence = 0.9957`，标红 4 段），经 1 轮 DeepSeek 跨段重塑 + 本地 `Q8_0` 洗指纹 + 严格事实核查 + 真实朱雀复检后，**第 1 轮由 `100.0%` 降至 `0.0%`（`confidence = 0.0965`，`stop_reason = target_reached`）**。

---

## 七、进阶：命令行（CLI）批量运行

如果你更偏好批处理或脚本调用，也可直接通过 CLI 运行：

```powershell
# Windows 快捷脚本（默认 -LocalBackend auto 优先使用 llama.cpp GGUF 加速；超 30% 自动闭环靶向再降最多 2 轮）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine cascade -LocalBackend auto -ZhuqueEval merge -ZhuqueTargetPct 30 -ZhuqueMaxRounds 2
.\run_deaigc.ps1 -InputFile "你的论文.pdf"  -Mode deep -Engine cascade -LocalBackend auto -ZhuqueEval full  -ZhuqueTargetPct 25 -ZhuqueMaxRounds 2

# 本地 8GB 显卡改写 + DeepSeek 在线只读事实守卫（不经 DeepSeek 改写，仅做事实与数据配对核查）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine local -LocalBackend auto -ZhuqueEval off

# 纯本地 8GB 显卡 100% 离线零 API 费用模式（不外发论文文本，不消耗 DeepSeek / 朱雀额度）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode balanced -Engine local -LocalBackend auto -ZhuqueEval off -NoFactCheck

# 直接调用 Python CLI（支持指定 --local-backend llama_cpp | transformers | auto 与 --gguf-path）
.\.venv\Scripts\python.exe scripts\release_deaigc.py `
  --input "你的论文.docx" `
  --output "exports\你的论文_Sinphony.docx" `
  --mode deep --engine cascade --local-backend auto `
  --zhuque-eval merge --zhuque-target-pct 30 --zhuque-max-rounds 2
```

---

## 八、项目目录结构与合规声明

```text
sinphony-paper/
├── app/
│   ├── sinphony_server.py        # 零依赖本地 HTTP 服务（Host/Origin/Bearer Token 鉴权 + 进程树终止 + 异步朱雀复检 + 缓存与历史清理）
│   └── static/index.html         # Sinphony Paper 简洁粉色系 Web GUI（支持远程 Token / Blob 鉴权下载 / 键盘无障碍与轮询竞态防护）
├── src/
│   ├── local_llm_backend.py      # 统一本地 Qwen3-4B 后端（默认 V5 Clean GGUF 4 路批处理 + 显式 --gguf-path 实验候选 + fail-closed /tokenize + Transformers NF4）
│   ├── zhuque_eval.py            # 腾讯朱雀前后评估（前置参数校验、部分结果保留、标红区间映射与原子 .env 密钥管理）
│   ├── zhuque_client.py          # 腾讯朱雀 API 客户端（硬预算并发预留 + 严格数值/结构 Schema 校验 + SSL 容错）
│   ├── deepseek_client.py        # DeepSeek API 客户端（硬预算并发预留 + 响应哈希缓存 + SSL 容错）
│   ├── fact_guard.py             # fail-closed 审稿级事实核查（支持 deepseek-chat / 可选 deepseek-reasoner）+ 极性/缩写启发式红线守卫
│   ├── placeholder_guard.py      # Counter 多重集刚性数据锁 + 公式编号保护（EQ_REF）+ 数值—实体邻域绑定（兼顾重复引用合理合并）
│   ├── auto_deaigc_engine.py     # 全角标点规范化、中文引号/括号平衡、幻觉英文/多余空格/连逗句与复读门禁
│   ├── metrics.py                # 本地代理裁判（默认 V5 / 实验 V6）+ 句对齐滑窗 BGE / 双向 NLI / 保守 min 窗口 PPL
│   └── runtime.py                # 本地隔离缓存与显存环境配置
├── scripts/
│   ├── release_deaigc.py         # Sinphony Paper v1.6.2 主降 AI、风险分层 NLI 守卫、DOCX 域保护与朱雀闭环引擎（默认 V5 Clean）
│   ├── export_v5_gguf.py         # 带指纹清单与原子写入的 BF16 无损融合 + Q8_0 / Q6_K GGUF 导出器（默认 V5 Clean）
│   ├── pdf_to_clean_docx.py      # 中文学术 PDF -> Word 骨架还原器
│   ├── install_models.py         # GitHub Release 模型权重下载、SHA-256 校验与 safetensors 完整性检查器
│   ├── pack_github_release.py    # 带 Fail-Closed 晋级产物门禁（--promotion-artifact）与隐私脱敏门禁的发布打包器
│   ├── setup_windows_uv.ps1      # Windows 一键环境安装脚本
│   ├── 27_~33_*.py               # V6 零泄漏跨学科语料构建、V6 Proxy 蒸馏、DPO 训练、9 篇封印盲测与异构独立 deepseek-reasoner 事实审计脚本
│   └── 01_~26_*.py               # V5 历史数据构造、SFT/DPO 训练与评测脚本
├── configs/
│   ├── default_config.yaml       # 全局模型与验证门禁超参配置（主链 Phase 4/4b/5b 实时读取 `thresholds`）
│   └── protected_terms.txt       # 学术专名保护词表
├── tests/
│   └── test_pipeline.py          # 全链路隔离自动化回归测试（绝不触碰真实 reports/ 缓存）
├── launch_sinphony.ps1           # Windows 一键启动粉色 Web 界面
├── launch_sinphony.sh            # Linux/macOS 一键启动粉色 Web 界面（含 +x 权限位）
├── run_deaigc.ps1                # Windows CLI 快捷脚本
├── .env.example                  # API 密钥配置模板
├── COMPLIANCE.md                 # 学术合规、数据外发与本地明文缓存声明
└── LICENSE                       # MIT License
```

### 合规与学术诚信说明

本工具定位于**消除中文学术论文中的机械化模板表达与降低 AIGC 检测误报**，核心设计强调**忠于作者原意、保护真实实验数据与引文、保留规范中文学术排版**。请勿用于学术造假或抄袭洗稿，详见 [COMPLIANCE.md](COMPLIANCE.md)。

### 开源协议

本项目基于 [MIT License](LICENSE) 开源。
