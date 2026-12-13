# Full pipeline for Windows (PowerShell). Same steps as run_all.sh; safe to re-run.
#   powershell -ExecutionPolicy Bypass -File .\run_all.ps1 -CQ "archive (1)" -KM "archive (2)\chest_xray" -Tier P0 -Seeds "0"
param(
    [Parameter(Mandatory = $true)][string]$CQ,     # COVID-QU-Ex folder
    [Parameter(Mandatory = $true)][string]$KM,     # Kermany chest_xray folder
    [string]$Tier = "P1",
    [string]$Seeds = "0 1 2",
    [string]$Extra = ""
)
$ErrorActionPreference = "Continue"   # native tools write progress to stderr; we check exit codes
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { Write-Host "Run setup_windows.ps1 first"; exit 1 }

function Run([string[]]$a) {
    & $py @a
    if ($LASTEXITCODE -ne 0) { throw "step failed: python $($a -join ' ')" }
}
$seedList = @($Seeds -split "\s+" | Where-Object { $_ -ne "" })
$extraList = @($Extra -split "\s+" | Where-Object { $_ -ne "" })

# 0) Kermany must use the patient-level split
Run @("-m", "halo.verify_data")

# 1) data caches
if (-not (Test-Path "data_cache\covidqu\index.csv")) {
    Run @("-m", "halo.data_prep", "--dataset", "covidqu", "--root", $CQ, "--out", "data_cache/covidqu") }
if (-not (Test-Path "data_cache\kermany\index.csv")) {
    Run @("-m", "halo.data_prep", "--dataset", "kermany", "--root", $KM, "--out", "data_cache/kermany", "--kermany-split", "grouped") }

# 2) lung segmenter -> pseudo lung masks for Kermany
if (-not (Test-Path "runs\segmenter\metrics.json")) {
    Run @("-m", "halo.segmenter", "train", "--covidqu", "data_cache/covidqu", "--out", "runs/segmenter") }
if (-not (Test-Path "data_cache\kermany\pseudo_mask_report.json")) {
    Run @("-m", "halo.segmenter", "predict", "--ckpt", "runs/segmenter/unet.pt", "--target", "data_cache/kermany") }

# 3) leak check of the official Kermany split (once; failure is not fatal)
if (-not (Test-Path "results\kermany_leak_check.json")) {
    & $py -m halo.check_leak --root $KM
}

# 4) model check + speed estimate
Run @("-m", "halo.check_models", "--tier", $Tier)
if (-not (Test-Path "runs\bench.json")) {
    Run @("-m", "halo.bench", "--tier", $Tier, "--seeds", "$($seedList.Count)") }

# 5) experiments (Windows sleep is blocked by halo.run_experiments while it runs; keep the charger in)
Run (@("-m", "halo.run_experiments", "--tier", "P0", "--seeds") + $seedList + @("--") + $extraList)
if ($Tier -ne "P0") {
    Run (@("-m", "halo.run_experiments", "--tier", $Tier, "--seeds") + $seedList + @("--") + $extraList)
}

# 6) one zip for the analysis
Run @("-m", "halo.collect", "--zip")
Write-Host "Done. Upload the newest results_bundle_*.zip file for analysis."
