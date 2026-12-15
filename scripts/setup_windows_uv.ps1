# Windows 11 原生 uv 环境一键安装与版本锁定脚本（RTX 5070 / Blackwell sm_120）
param(
    [string]$ProjectRoot = "",
    [string]$UvExe = ""
)

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
if ([string]::IsNullOrWhiteSpace($UvExe)) {
    $DefaultUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $DefaultUv) { $UvExe = $DefaultUv }
}

$ErrorActionPreference = "Stop"
Set-Location $ProjectRoot

$env:UV_CACHE_DIR = Join-Path $ProjectRoot ".cache\uv"
$env:HF_HOME = Join-Path $ProjectRoot ".cache\huggingface"
$env:TEMP = Join-Path $ProjectRoot ".cache\tmp"
$env:TMP = Join-Path $ProjectRoot ".cache\tmp"

foreach ($d in @($env:UV_CACHE_DIR, $env:HF_HOME, $env:TEMP)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

if (-not (Test-Path $UvExe)) {
    $UvExe = (Get-Command uv -ErrorAction Stop).Source
}

Write-Host "[1/4] 创建 Python 3.12 虚拟环境..."
& $UvExe venv (Join-Path $ProjectRoot ".venv") --python 3.12

$Py = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host "[2/4] 安装 CUDA 12.8 预编译 PyTorch..."
& $UvExe pip install --python $Py torch torchvision --index-url https://download.pytorch.org/whl/cu128

Write-Host "[3/4] 安装 bitsandbytes / transformers / peft / trl 等核心依赖..."
if (Test-Path (Join-Path $ProjectRoot "requirements-lock.txt")) {
    Write-Host "检测到 requirements-lock.txt，按锁定版本安装..."
    & $UvExe pip install --python $Py -r (Join-Path $ProjectRoot "requirements-lock.txt") --extra-index-url https://download.pytorch.org/whl/cu128
} else {
    & $UvExe pip install --python $Py bitsandbytes transformers peft trl accelerate datasets sentence-transformers scikit-learn pyyaml safetensors huggingface_hub pytest python-docx
    & $UvExe pip freeze --python $Py | Out-File -FilePath (Join-Path $ProjectRoot "requirements-lock.txt") -Encoding UTF8
}

Write-Host "[4/4] 验证 RTX 5070 (sm_120) 与 bitsandbytes NF4..."
& $Py -c "import torch, bitsandbytes as bnb; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_capability(0)); l=bnb.nn.Linear4bit(64,64,compute_dtype=torch.bfloat16,quant_type='nf4').to('cuda:0'); x=torch.randn(2,64,device='cuda:0',dtype=torch.bfloat16); print('OK:', float(l(x).sum()))"
