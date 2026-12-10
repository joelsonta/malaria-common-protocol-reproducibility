param([switch]$Execute)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$python = Join-Path (Split-Path -Parent $root) '.venv\Scripts\python.exe'
$env:TORCH_HOME = Join-Path $root 'cache'
$script = Join-Path $here 'run_supervised_100.py'
$outputRoot = 'D:\resnet18_100pct_supervised_outputs'
if (-not (Test-Path -LiteralPath $python)) { throw "Missing venv: $python" }
if ((Get-FileHash -LiteralPath $script -Algorithm SHA256).Hash.ToLowerInvariant() -ne 'c689d558d7e309d5491c4752dca0901bad323a4356254fcec4281f36de087a46') { throw 'Training script SHA-256 mismatch' }
if ($Execute) {
    & $python -u $script --arch resnet --all
    if ($LASTEXITCODE -ne 0) { throw '100% preflight failed; training was not started' }
    New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
    Start-Transcript -Path (Join-Path $outputRoot 'training_transcript.txt') -Append | Out-Null
    try {
        & $python -u $script --arch resnet --all --execute
        if ($LASTEXITCODE -ne 0) { throw 'ResNet 100% campaign stopped' }
    } finally { Stop-Transcript | Out-Null }
} else {
    & $python -u $script --arch resnet --all
    if ($LASTEXITCODE -ne 0) { throw '100% preflight failed' }
}
