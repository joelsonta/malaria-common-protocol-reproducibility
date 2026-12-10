$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = Split-Path -Parent $root
$python = Join-Path $workspace '.venv\Scripts\python.exe'
$log = 'D:\resnet18_crossdomain_outputs\crossdomain_3_5_7_transcript.txt'

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw "Python absent: $python" }
$checks = Join-Path $root 'CROSSDOMAIN_ADDON_SHA256.txt'
foreach ($line in [IO.File]::ReadAllLines($checks)) {
    $parts = $line -split '  ', 2
    if ($parts.Count -ne 2) { throw "Invalid checksum line: $line" }
    $path = Join-Path $root $parts[1]
    if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or
        (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLowerInvariant() -ne $parts[0]) {
        throw "SHA-256 mismatch: $path"
    }
}
if (@(Get-ChildItem -LiteralPath (Join-Path $root 'audits') -Recurse -Filter '*.json').Count -ne 60) {
    throw 'Expected 60 validated training-pair audits before cross-domain evaluation'
}

Start-Transcript -Path $log -Append | Out-Null
try {
    Set-Location -LiteralPath $root
    & $python -c "import torch,numpy,scipy,sklearn; assert torch.cuda.is_available(); print('GPU:',torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { throw 'Python/CUDA preflight failed' }
    & $python -u (Join-Path $root 'crossdomain_mid.py') --check
    if ($LASTEXITCODE -ne 0) { throw 'Checkpoint preflight failed' }
    & $python -u (Join-Path $root 'crossdomain_mid.py') --seed 42 --source iml --target nih --budget 3 --arm fixmatch
    if ($LASTEXITCODE -ne 0) { throw 'Pilot cross-domain evaluation failed' }
    & $python -u (Join-Path $root 'crossdomain_mid.py')
    if ($LASTEXITCODE -ne 0) { throw 'Cross-domain evaluation stopped on an anomaly' }
    & $python -u (Join-Path $root 'crossdomain_analyse_mid.py')
    if ($LASTEXITCODE -ne 0) { throw 'Cross-domain analysis or ID pairing failed' }
    Write-Host 'DONE: 360/360 evaluations and paired analysis verified.'
} finally {
    Stop-Transcript | Out-Null
}
