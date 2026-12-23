param(
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 7860,
    [switch]$NoBrowser,
    [switch]$AllowRemote,
    [string]$AuthToken = "",
    [string]$AllowedHosts = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
if (Test-Path $VenvPy) {
    $Py = $VenvPy
} else {
    $Py = "python"
}

$ArgsList = @((Join-Path $Root "app\sinphony_server.py"), "--host", $BindHost, "--port", "$Port")
if ($NoBrowser) {
    $ArgsList += "--no-browser"
}
if ($AllowRemote) {
    $ArgsList += "--allow-remote"
}
if ($AuthToken) {
    $ArgsList += @("--auth-token", $AuthToken)
}
if ($AllowedHosts) {
    $ArgsList += @("--allowed-hosts", $AllowedHosts)
}

Write-Host "Starting Sinphony Paper Web UI at http://${BindHost}:${Port} ..." -ForegroundColor Magenta
& $Py @ArgsList
exit $LASTEXITCODE
