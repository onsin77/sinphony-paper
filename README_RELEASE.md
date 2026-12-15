# Sinphony Paper v1.4 发布说明（V5 纯净加固 + 腾讯朱雀闭环靶向精修）

> 完整安装、模型下载与简洁粉色系可视化界面说明请直接阅读根目录 [README.md](README.md)。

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
# 深度降 AI + 级联洗指纹 + 腾讯朱雀整篇对照（>30% 自动闭环靶向再降，最多 2 轮）
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode deep -Engine cascade -ZhuqueEval merge -ZhuqueTargetPct 30 -ZhuqueMaxRounds 2
.\run_deaigc.ps1 -InputFile "你的论文.pdf"  -Mode deep -Engine cascade -ZhuqueEval merge -ZhuqueTargetPct 30 -ZhuqueMaxRounds 2

# 纯本地 8GB 显卡离线零 API 费用模式
.\run_deaigc.ps1 -InputFile "你的论文.docx" -Mode balanced -Engine local -ZhuqueEval off
```
