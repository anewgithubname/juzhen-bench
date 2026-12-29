# One-line launcher for juzhen-bench on Windows (PowerShell).
# Auto-detects NVIDIA GPU (CUDA 12) or CPU.
# Uses `uvx` directly if available (no pip/Python required); otherwise creates an
# isolated cached venv under %LOCALAPPDATA%\juzhen-bench.
#
# Usage:
#   irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex
#   $env:JUZHEN_BENCH_DEVICE="cpu"; irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex
#   $env:JUZHEN_BENCH_BACKEND="rocm"; irm https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.ps1 | iex

$ErrorActionPreference = "Stop"

$BenchSrc = if ($env:JUZHEN_BENCH_SRC) { $env:JUZHEN_BENCH_SRC } else { "" }
$CacheRoot = Join-Path $env:LOCALAPPDATA "juzhen-bench"
$ReqDevice = if ($env:JUZHEN_BENCH_DEVICE) { $env:JUZHEN_BENCH_DEVICE } else { "auto" }
$ReqBackend = if ($env:JUZHEN_BENCH_BACKEND) { $env:JUZHEN_BENCH_BACKEND } else { "auto" }
$ExtraArgs = if ($env:JUZHEN_BENCH_ARGS) { $env:JUZHEN_BENCH_ARGS -split "\s+" } else { @() }

$HasNvidia = $false
if (Get-Command "nvidia-smi" -ErrorAction SilentlyContinue) {
    try {
        & nvidia-smi *> $null
        if ($LASTEXITCODE -eq 0) { $HasNvidia = $true }
    } catch {}
}

if ($ReqDevice -eq "cpu") {
    $JzPkg = "pyjuzhen"
    $Extra = "cpu"
    $TargetDevice = "cpu"
} elseif ($ReqBackend -eq "rocm") {
    $JzPkg = "pyjuzhen-rocm7"
    $Extra = "rocm7"
    $TargetDevice = "gpu"
} elseif ($HasNvidia) {
    $JzPkg = "pyjuzhen-cu12"
    $Extra = "cu12"
    $TargetDevice = "gpu"
} elseif ($ReqDevice -eq "gpu") {
    throw "GPU requested, but no NVIDIA GPU was detected. For AMD GPUs on Windows, set `$env:JUZHEN_BENCH_BACKEND='rocm'."
} else {
    $JzPkg = "pyjuzhen"
    $Extra = "cpu"
    $TargetDevice = "cpu"
}

# Fast path: use `uvx` directly from PyPI when available (for cpu/cu12)
if ((-not $BenchSrc) -and ($Extra -ne "rocm7") -and (Get-Command "uvx" -ErrorAction SilentlyContinue)) {
    & uvx --from "juzhen-bench[$Extra]" juzhen-bench --device $TargetDevice @ExtraArgs
    return
}

$PythonCmd = $null
foreach ($cand in @("python", "python3", "py")) {
    if (Get-Command $cand -ErrorAction SilentlyContinue) {
        $PythonCmd = $cand
        break
    }
}
if (-not $PythonCmd) {
    throw "Neither uvx nor Python 3.9+ was found. Install uv (https://docs.astral.sh/uv/) or Python from https://www.python.org/downloads/."
}

$PkgSpec = if ($BenchSrc) { $BenchSrc } else { "juzhen-bench" }
$VenvDir = Join-Path $CacheRoot "venv-$JzPkg"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
$VenvPip = Join-Path $VenvDir "Scripts\pip.exe"
$VenvBin = Join-Path $VenvDir "Scripts\juzhen-bench.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Host "[juzhen-bench] Creating isolated environment in $VenvDir ..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $CacheRoot | Out-Null
    & $PythonCmd -m venv $VenvDir
}

& $VenvPy -c "import juzhen" *> $null
if ($LASTEXITCODE -ne 0) {
    if ($JzPkg -eq "pyjuzhen-rocm7") {
        Write-Host "[juzhen-bench] Installing AMD ROCm 7.2.1 runtime libraries (~1.1 GB) ..." -ForegroundColor Cyan
        & $VenvPip install -q `
            "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_core-7.2.1-py3-none-win_amd64.whl" `
            "https://repo.radeon.com/rocm/windows/rocm-rel-7.2.1/rocm_sdk_libraries_custom-7.2.1-py3-none-win_amd64.whl"
    }
    Write-Host "[juzhen-bench] Installing $JzPkg ..." -ForegroundColor Cyan
    & $VenvPip install -q -U $JzPkg
}

if ((-not (Test-Path $VenvBin)) -or ($env:JUZHEN_BENCH_UPDATE -eq "1")) {
    Write-Host "[juzhen-bench] Installing $PkgSpec ..." -ForegroundColor Cyan
    & $VenvPip install -q -U $PkgSpec
}

& $VenvBin --device $TargetDevice @ExtraArgs
