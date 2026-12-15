param(
    [Parameter(Mandatory=$true)][Alias("InputFile")][string]$InputDocx,
    [string]$OutputDocx = "",
    [ValidateSet("conservative", "balanced", "deep")][string]$Mode = "deep",
    [ValidateSet("cascade", "local", "api")][string]$Engine = "cascade",
    [ValidateSet("off", "merge", "full")][string]$ZhuqueEval = "merge",
    [int]$ZhuqueBudget = 60000,
    [double]$ZhuqueTargetPct = 30.0,
    [int]$ZhuqueMaxRounds = 2,
    [switch]$NoFactCheck,
    [switch]$Resume
)

[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$Py = if (Test-Path $VenvPy) { $VenvPy } else { "python" }
$Script = Join-Path $Root "scripts\release_deaigc.py"

if ([string]::IsNullOrWhiteSpace($OutputDocx)) {
    $Base = [System.IO.Path]::GetFileNameWithoutExtension($InputDocx)
    $OutDir = Join-Path $Root "exports\sinphony_v14"
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
    $OutputDocx = Join-Path $OutDir "${Base}_Sinphony_${Mode}.docx"
}

Write-Host "[Sinphony Paper v1.4] Input : $InputDocx" -ForegroundColor Magenta
Write-Host "[Sinphony Paper v1.4] Output: $OutputDocx"
Write-Host "[Sinphony Paper v1.4] Mode  : $Mode | Engine: $Engine | Zhuque: $ZhuqueEval (target<=${ZhuqueTargetPct}%, maxRounds=$ZhuqueMaxRounds) | FactCheck: $(-not $NoFactCheck)"

$ExtraArgs = @(
    "--zhuque-eval", $ZhuqueEval,
    "--zhuque-budget", "$ZhuqueBudget",
    "--zhuque-target-pct", "$ZhuqueTargetPct",
    "--zhuque-max-rounds", "$ZhuqueMaxRounds"
)
if ($NoFactCheck) { $ExtraArgs += "--no-fact-check" }
if ($Resume) { $ExtraArgs += "--resume" }

& $Py $Script --input $InputDocx --output $OutputDocx --mode $Mode --engine $Engine @ExtraArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
Write-Host "[Sinphony Paper v1.4] Done! Open *_diff_report.html to inspect paragraph diffs & Tencent Zhuque closed-loop results." -ForegroundColor Green
