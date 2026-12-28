<#
.SYNOPSIS
    Set up and run TrustCheck on Windows (PowerShell 5.1+ or PowerShell 7).

.DESCRIPTION
    Creates .venv, installs CPU-only PyTorch and the full requirements,
    optionally builds the Next.js UI, then starts the API with uvicorn.
    The UI is served at http://127.0.0.1:<port>/ui/ once frontend\out exists.

.EXAMPLE
    .\run.ps1                    # set up (first run) and start on port 8000
    .\run.ps1 -Frontend          # also build the UI (needs Node.js 20+)
    .\run.ps1 -Dev               # also install test/lint tooling
    .\run.ps1 -SkipInstall       # just start the server
    .\run.ps1 -Port 8080 -NoReload
    .\run.ps1 -RecreateVenv

.NOTES
    If scripts are blocked:  Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
#>
[CmdletBinding()]
param(
    [switch]$RecreateVenv,
    [switch]$SkipInstall,
    [switch]$Frontend,
    [switch]$Dev,
    [switch]$Slim,           # API only: no PyTorch / librosa
    [switch]$InstallExtras,  # optional heavy audio models (pyannote.audio, resemblyzer)
    [switch]$NoReload,
    [string]$BindHost = "127.0.0.1",
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

$VenvPath = Join-Path $PSScriptRoot ".venv"
$Python = Join-Path $VenvPath "Scripts\python.exe"
$TorchIndex = "https://download.pytorch.org/whl/cpu"
$TorchSpec = @("torch>=2.13,<3", "torchvision>=0.28,<1")

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

function Find-BasePython {
    foreach ($candidate in @(@("py", "-3.12"), @("py", "-3.11"), @("python"))) {
        $exe = $candidate[0]
        $extra = @($candidate | Select-Object -Skip 1)
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $version = (& $exe @extra -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null | Out-String).Trim()
        } catch {
            continue  # e.g. `py -3.12` when that version is not installed
        }
        if ($LASTEXITCODE -eq 0 -and $version -match '^\d+\.\d+$' -and [version]$version -ge [version]"3.11") {
            # Leading comma keeps the array intact when returned from the function.
            return , @($candidate)
        }
    }
    throw "Python 3.11+ not found. Install it from https://www.python.org/downloads/ (tick 'Add to PATH')."
}

function Initialize-Venv {
    if ($RecreateVenv -and (Test-Path $VenvPath)) {
        Write-Host "Removing existing virtual environment..."
        Remove-Item -Recurse -Force $VenvPath
    }
    if (-not (Test-Path $Python)) {
        $base = Find-BasePython
        Write-Host "Creating virtual environment in .venv ..."
        Invoke-Checked $base[0] (@($base | Select-Object -Skip 1) + @("-m", "venv", $VenvPath))
    }
}

function Install-Dependencies {
    Write-Host "Installing Python dependencies (first run downloads ~1 GB)..."
    Invoke-Checked $Python @("-m", "pip", "install", "--upgrade", "pip")
    if ($Slim) {
        Invoke-Checked $Python @("-m", "pip", "install", "-r", "requirements-core.txt")
    } else {
        Invoke-Checked $Python (@("-m", "pip", "install") + $TorchSpec + @("--index-url", $TorchIndex))
        Invoke-Checked $Python @("-m", "pip", "install", "-r", "requirements.txt")
    }
    if ($Dev) {
        Invoke-Checked $Python @("-m", "pip", "install", "-r", "requirements-dev.txt")
    }
    if ($InstallExtras) {
        Write-Host "Installing optional audio extras (pyannote.audio, resemblyzer)."
        Write-Host "resemblyzer needs 'Microsoft C++ Build Tools'; pyannote models need a Hugging Face token."
        Invoke-Checked $Python @("-m", "pip", "install", "pyannote.audio", "resemblyzer")
    }
}

function Build-Frontend {
    if (-not (Get-Command npm -ErrorAction SilentlyContinue)) {
        throw "npm not found. Install Node.js 20+ from https://nodejs.org/ or run without -Frontend."
    }
    Push-Location (Join-Path $PSScriptRoot "frontend")
    try {
        Invoke-Checked "npm" @("ci", "--no-audit", "--no-fund")
        Invoke-Checked "npm" @("run", "build")
    } finally {
        Pop-Location
    }
}

function Test-PortAvailable {
    param([string]$Address, [int]$PortNumber)
    $listener = $null
    try {
        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Parse($Address), $PortNumber)
        $listener.Start()
        return $true
    } catch {
        return $false
    } finally {
        if ($listener) { $listener.Stop() }
    }
}

function Resolve-Port {
    # Ports in Windows' excluded ranges (Hyper-V/WSL) fail with WinError 10013.
    foreach ($candidate in @($Port, 8001, 8080, 8888)) {
        if (Test-PortAvailable -Address $BindHost -PortNumber $candidate) { return $candidate }
        Write-Warning "Port $candidate is in use or reserved; trying the next one."
    }
    throw "No free port found. Pass one explicitly with -Port."
}

# ── Main ─────────────────────────────────────────────────────
Initialize-Venv
if (-not $SkipInstall) { Install-Dependencies }
if ($Frontend) { Build-Frontend }

if (-not (Test-Path ".env") -and (Test-Path ".env.example")) {
    Copy-Item ".env.example" ".env"
    Write-Host "Created .env from .env.example - add your API keys there (all optional)."
}
if (-not (Test-Path "frontend\out\index.html")) {
    Write-Warning "UI not built yet (frontend\out missing). Run .\run.ps1 -Frontend to build it; the API still works."
}

$ResolvedPort = Resolve-Port
$UvicornArgs = @("-m", "uvicorn", "app:app", "--host", $BindHost, "--port", "$ResolvedPort")
if (-not $NoReload) { $UvicornArgs += "--reload" }

Write-Host ""
Write-Host "TrustCheck API : http://${BindHost}:$ResolvedPort/docs"
Write-Host "TrustCheck UI  : http://${BindHost}:$ResolvedPort/ui/"
Write-Host "Press Ctrl+C to stop."
& $Python @UvicornArgs
