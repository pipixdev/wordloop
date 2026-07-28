$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"

if (-not (Test-Path $Python)) {
    $Uv = Get-Command uv -ErrorAction SilentlyContinue
    if ($Uv) {
        & $Uv.Source venv --seed $Venv
    }
    else {
        & python -m venv $Venv
    }

    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Python)) {
        throw "Unable to create a Python virtual environment. Install Python or uv first."
    }
}

& $Python -m pip install --disable-pip-version-check -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

Write-Host "Environment installed at $Venv"
Write-Host "Run: .\wordloop.cmd"
