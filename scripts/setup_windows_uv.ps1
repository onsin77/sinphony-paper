# Windows 11 原生 uv 环境一键安装与版本锁定脚本（兼容 PowerShell 5.1 与 PowerShell 7）
param(
    [string]$ProjectRoot = "",
    [string]$UvExe = ""
)

# PowerShell 5.1 treats native command stderr (such as `uv venv` info lines) as terminating errors
# when $ErrorActionPreference is "Stop". Use "Continue" + explicit $LASTEXITCODE checks instead.
$ErrorActionPreference = "Continue"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Invoke-Checked {
    param(
        [Parameter(Mandatory=$true)][string]$StepLabel,
        [Parameter(Mandatory=$true)][scriptblock]$Command
    )
    $global:LASTEXITCODE = 0
    & $Command
    $code = $LASTEXITCODE
    if ($null -ne $code -and $code -ne 0) {
        Write-Host "[ERROR] $StepLabel 失败（exit code=$code），已中止安装。" -ForegroundColor Red
        exit $code
    }
}

if ([string]::IsNullOrWhiteSpace($ProjectRoot)) {
    $ProjectRoot = Split-Path -Parent $PSScriptRoot
}
if ([string]::IsNullOrWhiteSpace($UvExe)) {
    $DefaultUv = Join-Path $env:USERPROFILE ".local\bin\uv.exe"
    if (Test-Path $DefaultUv) { $UvExe = $DefaultUv }
}

Set-Location $ProjectRoot

$env:UV_CACHE_DIR = Join-Path $ProjectRoot ".cache\uv"
$env:HF_HOME = Join-Path $ProjectRoot ".cache\huggingface"
$env:TEMP = Join-Path $ProjectRoot ".cache\tmp"
$env:TMP = Join-Path $ProjectRoot ".cache\tmp"

foreach ($d in @($env:UV_CACHE_DIR, $env:HF_HOME, $env:TEMP)) {
    New-Item -ItemType Directory -Force -Path $d | Out-Null
}

if ([string]::IsNullOrWhiteSpace($UvExe) -or -not (Test-Path $UvExe)) {
    $cmd = Get-Command uv -ErrorAction SilentlyContinue
    if (-not $cmd) {
        Write-Host "[ERROR] 未检测到 uv，请先执行: irm https://astral.sh/uv/install.ps1 | iex" -ForegroundColor Red
        exit 1
    }
    $UvExe = $cmd.Source
}

Write-Host "[1/4] 创建 Python 3.12 虚拟环境..."
Invoke-Checked "[1/4] uv venv" {
    & $UvExe venv (Join-Path $ProjectRoot ".venv") --python 3.12
}

$Py = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    Write-Host "[ERROR] 虚拟环境 Python 不存在: $Py" -ForegroundColor Red
    exit 1
}

Write-Host "[2/4] 安装 CUDA 12.8 预编译 PyTorch..."
Invoke-Checked "[2/4] PyTorch cu128 安装" {
    & $UvExe pip install --python $Py torch torchvision --index-url https://download.pytorch.org/whl/cu128
}

Write-Host "[3/4] 安装 bitsandbytes / transformers / peft / trl 等核心依赖..."
$LockFile = Join-Path $ProjectRoot "requirements-lock.txt"
if (Test-Path $LockFile) {
    Write-Host "检测到 requirements-lock.txt，按锁定版本安装（unsafe-best-match 兼容 PyTorch cu128 与 PyPI）..."
    Invoke-Checked "[3/4] requirements-lock.txt 安装" {
        & $UvExe pip install --python $Py -r $LockFile --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    }
} else {
    Invoke-Checked "[3/4] 核心依赖安装" {
        & $UvExe pip install --python $Py bitsandbytes transformers peft trl accelerate datasets sentence-transformers scikit-learn pyyaml safetensors huggingface_hub pytest python-docx pymupdf
    }
    Invoke-Checked "[3/4] 导出 requirements-lock.txt" {
        & $UvExe pip freeze --python $Py | Out-File -FilePath $LockFile -Encoding UTF8
    }
}

Write-Host "[4/4] 验证 CUDA 与 bitsandbytes NF4..."
Invoke-Checked "[4/4] CUDA & bitsandbytes NF4 校验" {
    & $Py -c "import torch, bitsandbytes as bnb; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None); l=bnb.nn.Linear4bit(64,64,compute_dtype=torch.bfloat16,quant_type='nf4').to('cuda:0'); x=torch.randn(2,64,device='cuda:0',dtype=torch.bfloat16); print('OK:', float(l(x).sum()))"
}

Write-Host "[OK] Sinphony Paper Windows uv 环境安装与校验全部通过！" -ForegroundColor Green
