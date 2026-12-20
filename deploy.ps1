<#
.SYNOPSIS
    Deploy Tolu (Local Offline AI Voice Companion) to Raspberry Pi over SSH/SCP from Windows PowerShell.

.EXAMPLE
    .\deploy.ps1 -RemoteTarget "pi@raspberrypi.local" -RemoteDir "~/tolu"
#>
param(
    [Parameter(Mandatory = $false)]
    [string]$RemoteTarget = "pi@raspberrypi.local",

    [Parameter(Mandatory = $false)]
    [string]$RemoteDir = "~/tolu",

    [Parameter(Mandatory = $false)]
    [int]$SshPort = 22
)

$ErrorActionPreference = "Stop"

$SshOpts = @("-p", "$SshPort", "-o", "StrictHostKeyChecking=accept-new")
$ScpOpts = @("-P", "$SshPort", "-o", "StrictHostKeyChecking=accept-new")

Write-Host "==> [1/3] Preparing remote directory on ${RemoteTarget}:${RemoteDir} ..."
& ssh @SshOpts $RemoteTarget "mkdir -p ${RemoteDir}/tolu ${RemoteDir}/ui ${RemoteDir}/prompts ${RemoteDir}/scripts ${RemoteDir}/systemd ${RemoteDir}/tests ${RemoteDir}/models/piper"
if ($LASTEXITCODE -ne 0) {
    throw "SSH connection to $RemoteTarget failed (exit code $LASTEXITCODE)."
}

Write-Host "==> [2/3] Copying Tolu files via scp to ${RemoteTarget}:${RemoteDir} ..."
& scp @ScpOpts pyproject.toml config.yaml README.md deploy.sh "${RemoteTarget}:${RemoteDir}/"
if ($LASTEXITCODE -ne 0) { throw "scp failed copying root files." }

foreach ($dir in @("tolu", "ui", "prompts", "scripts", "systemd", "tests")) {
    & scp @ScpOpts -r $dir "${RemoteTarget}:${RemoteDir}/"
    if ($LASTEXITCODE -ne 0) { throw "scp failed copying $dir/" }
}

if (Test-Path ".env") {
    & scp @ScpOpts .env "${RemoteTarget}:${RemoteDir}/.env"
    & ssh @SshOpts $RemoteTarget "chmod 600 ${RemoteDir}/.env"
}

Write-Host "==> [3/3] Setting up virtual environment and starting Tolu on ${RemoteTarget} ..."
$RemoteCmd = @"
set -euo pipefail
cd ${RemoteDir}
chmod +x scripts/*.sh scripts/*.py deploy.sh || true
if [ ! -d .venv ]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -e .
pkill -f 'python.*-m tolu.app' 2>/dev/null || true
export DISPLAY="`${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="`${XDG_RUNTIME_DIR:-/run/user/`$(id -u)}"
export PIPEWIRE_RUNTIME_DIR="`${PIPEWIRE_RUNTIME_DIR:-`${XDG_RUNTIME_DIR}}"
nohup .venv/bin/python -m tolu.app --config config.yaml > tolu.log 2>&1 < /dev/null &
echo "Tolu backend started (PID: `$!). Logs: ${RemoteDir}/tolu.log"
"@ -replace "`r`n", "`n"

& ssh @SshOpts $RemoteTarget $RemoteCmd
if ($LASTEXITCODE -ne 0) { throw "Failed to start Tolu on $RemoteTarget." }
