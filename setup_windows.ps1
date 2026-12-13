# One-time setup on Windows (PowerShell). Creates .venv and installs dependencies.
# With an NVIDIA GPU it installs the CUDA build of PyTorch (picked from the driver's CUDA version).
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
$ErrorActionPreference = "Continue"   # native tools write progress to stderr; we check exit codes
Set-Location $PSScriptRoot

# ---- find Python 3.10-3.12 via the "py" launcher
$pyver = $null
foreach ($v in @("3.12", "3.11", "3.10")) {
    try { & py "-$v" --version *> $null; if ($LASTEXITCODE -eq 0) { $pyver = $v; break } } catch {}
}
if (-not $pyver) {
    Write-Host "Python 3.10-3.12 tidak ditemukan."
    Write-Host "Install Python 3.12 dari https://www.python.org/downloads/windows/ (centang 'Add python.exe to PATH'), lalu jalankan lagi."
    exit 1
}
Write-Host "using Python $pyver"
if (-not (Test-Path .venv)) { & py "-$pyver" -m venv .venv }
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $py -m pip install --upgrade pip

# ---- PyTorch: CUDA build if an NVIDIA GPU is present
$cuda = $null
try {
    $smi = & nvidia-smi 2>$null
    if ($LASTEXITCODE -eq 0) {
        $m = [regex]::Match(($smi -join "`n"), "CUDA Version:\s*([0-9]+)\.([0-9]+)")
        if ($m.Success) { $cuda = [double]("{0}.{1}" -f $m.Groups[1].Value, $m.Groups[2].Value) }
    }
} catch {}
if ($cuda) {
    Write-Host "NVIDIA GPU found, driver supports CUDA $cuda"
    $tags = @()
    if ($cuda -ge 13.0) { $tags += "cu130" }
    if ($cuda -ge 12.8) { $tags += "cu128" }
    if ($cuda -ge 12.6) { $tags += "cu126" }
    if ($cuda -ge 12.4) { $tags += "cu124" }
    if ($cuda -ge 12.1) { $tags += "cu121" }
    $tags += "cu118"
    $ok = $false
    foreach ($t in $tags) {
        Write-Host "trying PyTorch $t ..."
        & $py -m pip install torch torchvision --index-url "https://download.pytorch.org/whl/$t"
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
    }
    if (-not $ok) { Write-Host "CUDA PyTorch install failed; falling back to CPU build" }
} else {
    Write-Host "No NVIDIA GPU detected -> CPU PyTorch (training will be VERY slow; a Mac with Apple silicon or an NVIDIA GPU is recommended)"
}
& $py -m pip install -r requirements.txt
& $py -c "import torch; c=torch.cuda.is_available(); print('torch', torch.__version__, '| CUDA available:', c, '|', torch.cuda.get_device_name(0) if c else 'no GPU')"
Write-Host ""
Write-Host "setup done. Next:  .\.venv\Scripts\python.exe -m halo.selftest"
