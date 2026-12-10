param([switch]$Execute)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent $here
$source = $root
$python = Join-Path (Split-Path -Parent $root) '.venv\Scripts\python.exe'
$env:TORCH_HOME = Join-Path $source 'cache'
$outputRoot = 'D:\resnet18_nih_weighted_rerun_outputs'
$workspaceLink = Join-Path $here 'workspaces'
$workspaceTarget = Join-Path $outputRoot 'workspaces'
$null = New-Item -ItemType Directory -Force -Path $workspaceTarget
if (Test-Path -LiteralPath $workspaceLink) {
    $existingLink = Get-Item -LiteralPath $workspaceLink -Force
    if ($existingLink.LinkType -ne 'Junction' -or
        [IO.Path]::GetFullPath([string]$existingLink.Target) -ne [IO.Path]::GetFullPath($workspaceTarget)) {
        throw "Unexpected workspace output path: $workspaceLink"
    }
} else {
    New-Item -ItemType Junction -Path $workspaceLink -Target $workspaceTarget | Out-Null
}
$seeds = @(42,2024,123,314,7)
$budgets = @(1,3,5,7,10)
if (-not (Test-Path $python)) { throw "Missing Python: $python" }
if (-not (Test-Path (Join-Path $source 'reference_release_v1.0.0\MANIFEST_SHA256.txt'))) { throw 'Frozen release missing' }
foreach ($seed in $seeds) {
    $old = Join-Path $source "workspaces\seed$seed"
    $new = Join-Path $here "workspaces\seed$seed"
    $newTraining = Join-Path $new 'training'
    $newData = Join-Path $new 'data_processed\nih'
    New-Item -ItemType Directory -Force -Path $newTraining,$newData | Out-Null
    foreach ($name in @('train_baseline.py','train_v2b.py','train_v2b_fixmatch.py','train_v2b_sham.py')) {
        $src = Join-Path $old "training\$name"
        $dst = Join-Path $newTraining $name
        if (-not (Test-Path $src)) { throw "Missing source script: $src" }
        if (-not (Test-Path $dst)) { Copy-Item -LiteralPath $src -Destination $dst }
    }
    $baseline = Join-Path $newTraining 'train_baseline.py'
    $text = [IO.File]::ReadAllText($baseline)
    $before = 'WEIGHTED_SAMPLER_DATASETS = {"iml", "bbbc041", "plasmocount"}'
    $after = 'WEIGHTED_SAMPLER_DATASETS = {"iml", "nih", "bbbc041", "plasmocount"}'
    if ($text.Contains($before)) { [IO.File]::WriteAllText($baseline,$text.Replace($before,$after)) }
    elseif (-not $text.Contains($after)) { throw "Unexpected sampler code: $baseline" }
    foreach ($name in @('train_v2b_fixmatch.py','train_v2b_sham.py')) {
        $trainingScript = Join-Path $newTraining $name
        $code = [IO.File]::ReadAllText($trainingScript)
        $code = [regex]::Replace($code, 'num_workers=\d+, pin_memory=True, persistent_workers=(?:True|False), prefetch_factor=2', 'num_workers=0, pin_memory=True, persistent_workers=False')
        if ($code -match 'prefetch_factor=2') { throw "Unpatched DataLoader settings: $trainingScript" }
        [IO.File]::WriteAllText($trainingScript,$code)
    }
    $csv = Join-Path $old 'data_processed\nih\annotations.csv'
    $dstCsv = Join-Path $newData 'annotations.csv'
    if (-not (Test-Path $dstCsv)) { Copy-Item -LiteralPath $csv -Destination $dstCsv }
    if ((Get-FileHash $csv -Algorithm SHA256).Hash -ne (Get-FileHash $dstCsv -Algorithm SHA256).Hash) { throw 'Split changed' }
    $images = Join-Path $old 'data_processed\nih\images'
    $link = Join-Path $newData 'images'
    if (-not (Test-Path $link)) { New-Item -ItemType Junction -Path $link -Target $images | Out-Null }
    if (-not (Test-Path $link)) { throw 'Images missing' }
    foreach ($budget in $budgets) {
        foreach ($arm in @('fixmatch','sham')) {
            $name = if ($arm -eq 'fixmatch') { 'train_v2b_fixmatch.py' } else { 'train_v2b_sham.py' }
            $directory = if ($arm -eq 'fixmatch') { 'runs_v2b_fixmatch' } else { 'runs_sham_fixmatch' }
            $out = Join-Path $newTraining "$directory\nih_$($budget)pct"
            if (Test-Path $out) {
                if (-not (Test-Path (Join-Path $out 'run_summary.json'))) { throw "Partial run; inspect: $out" }
                Write-Host "EXISTING $seed NIH $budget $arm"
                continue
            }
            Write-Host "READY $seed NIH $budget $arm"
            if ($Execute) {
                Push-Location $newTraining
                try { & $python -u $name nih $budget; if ($LASTEXITCODE -ne 0) { throw "Run failed: $seed NIH $budget $arm" } }
                finally { Pop-Location }
                if (-not (Test-Path (Join-Path $out 'run_summary.json'))) { throw "Summary missing: $out" }
            }
        }
        if ($Execute) {
            & $python -u (Join-Path $here 'verify_pair.py') $seed $budget
            if ($LASTEXITCODE -ne 0) { throw "Pair verification failed: $seed NIH $budget" }
        }
    }
}
