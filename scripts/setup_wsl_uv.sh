#!/usr/bin/env bash
# WSL2 (Ubuntu) + RTX 5070 Blackwell (sm_120) 环境安装与 Unsloth 加速配置脚本
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${1:-$(cd "$SCRIPT_DIR/.." && pwd)}"
cd "$PROJECT_ROOT"

export UV_CACHE_DIR="$PROJECT_ROOT/.cache/uv"
export HF_HOME="$PROJECT_ROOT/.cache/huggingface"
mkdir -p "$UV_CACHE_DIR" "$HF_HOME"

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv venv .venv_wsl --python 3.12 --seed
source .venv_wsl/bin/activate

# 先安装 CUDA 12.8 PyTorch（不要单独升级 triton）
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 安装 Unsloth 与精确匹配的依赖（避免旧版 [colab-new] 与 --no-deps 破坏版本兼容性）
uv pip install unsloth unsloth_zoo bitsandbytes transformers peft trl accelerate datasets sentence-transformers scikit-learn pyyaml safetensors huggingface_hub pytest python-docx

uv pip freeze > requirements-wsl-lock.txt

python -c "import torch, unsloth, trl; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_capability(0), 'TRL:', trl.__version__)"
