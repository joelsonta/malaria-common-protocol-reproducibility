$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspace = Split-Path -Parent $root
$python = Join-Path $workspace '.venv\Scripts\python.exe'
$release = Join-Path $root 'reference_release_v1.0.0'
$datasets = @('iml', 'nih', 'bbbc041', 'plasmocount')
$seeds = @(42, 2024, 123, 314, 7)

if (-not (Test-Path -LiteralPath $python)) { throw "Python venv absent: $python" }
if (-not (Test-Path -LiteralPath (Join-Path $release 'MANIFEST_SHA256.txt'))) {
    throw "Reference release missing: $release"
}
Start-Transcript -Path (Join-Path $root 'run_transcript.txt') -Append | Out-Null
try {
    & $python -c "import sys,torch,torchvision,numpy,pandas,scipy,sklearn; assert sys.version_info[:2]==(3,12); assert torch.__version__=='2.5.1+cu121'; assert torchvision.__version__=='0.20.1+cu121'; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(sys.version.split()[0],torch.__version__,torch.cuda.get_device_name(0))"
    if ($LASTEXITCODE -ne 0) { throw 'Python/PyTorch/CUDA/BF16 preflight failed' }

    & $python (Join-Path $release 'scripts\verify_release.py')
    if ($LASTEXITCODE -ne 0) { throw 'v1.0.0 release verification failed' }

    foreach ($seed in $seeds) {
        foreach ($dataset in $datasets) {
            $images = Join-Path $root "data_images\$dataset\images"
            $link = Join-Path $root "workspaces\seed$seed\data_processed\$dataset\images"
            if (-not (Test-Path -LiteralPath $images -PathType Container)) {
                throw "Images missing: $images"
            }
            $existing = Get-Item -LiteralPath $link -Force -ErrorAction SilentlyContinue
            if ($null -eq $existing) {
                New-Item -ItemType Junction -Path $link -Target $images | Out-Null
            } elseif ($existing.LinkType -ne 'Junction' -or
                      [IO.Path]::GetFullPath([string]$existing.Target) -ne [IO.Path]::GetFullPath($images)) {
                throw "Unexpected existing image path: $link"
            }
        }
    }

    $runner = Join-Path $root 'run.py'
    & $python -u $runner --all
    if ($LASTEXITCODE -ne 0) { throw 'Split/image preflight failed; no training started' }
    & $python -u $runner --seed 42 --dataset iml --budget 3 --execute
    if ($LASTEXITCODE -ne 0) { throw 'First 3% pair failed; campaign stopped' }
    & $python -u $runner --all --execute
    if ($LASTEXITCODE -ne 0) { throw 'Training or pair verification stopped with an anomaly' }
    Write-Host '60/60 ResNet FixMatch-sham pairs verified.'
} finally {
    Stop-Transcript | Out-Null
}
