#!/usr/bin/env bash
# ==============================================================================
# deploy.sh — Deploy Tolu (Local Offline AI Companion) to Raspberry Pi over SSH
# ==============================================================================
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <user@pi-host> [remote_dir]"
    echo "Example: $0 pi@raspberrypi.local ~/tolu"
    exit 1
fi

REMOTE_TARGET="$1"
REMOTE_DIR="${2:-~/tolu}"
SSH_PORT="${SSH_PORT:-22}"
SSH_OPTS=(-p "${SSH_PORT}" -o StrictHostKeyChecking=accept-new)
SCP_OPTS=(-P "${SSH_PORT}" -o StrictHostKeyChecking=accept-new)

echo "==> [1/3] Preparing remote directory on ${REMOTE_TARGET}:${REMOTE_DIR} ..."
ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" \
  "mkdir -p ${REMOTE_DIR}/{tolu,ui,prompts,scripts,systemd,tests,models/piper}"

echo "==> [2/3] Copying Tolu files over SSH ..."
if command -v rsync >/dev/null 2>&1; then
    rsync -az --delete \
        --exclude '.venv/' \
        --exclude '__pycache__/' \
        --exclude '.pytest_cache/' \
        --exclude 'models/' \
        -e "ssh ${SSH_OPTS[*]}" \
        ./ "${REMOTE_TARGET}:${REMOTE_DIR}/"
else
    scp "${SCP_OPTS[@]}" pyproject.toml config.yaml README.md "${REMOTE_TARGET}:${REMOTE_DIR}/"
    scp -r "${SCP_OPTS[@]}" tolu ui prompts scripts systemd tests "${REMOTE_TARGET}:${REMOTE_DIR}/"
fi

if [[ -f .env ]]; then
    scp "${SCP_OPTS[@]}" .env "${REMOTE_TARGET}:${REMOTE_DIR}/.env"
    ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" "chmod 600 ${REMOTE_DIR}/.env"
fi

echo "==> [3/3] Starting Tolu backend on ${REMOTE_TARGET} ..."
ssh "${SSH_OPTS[@]}" "${REMOTE_TARGET}" "bash -s" <<EOF
set -euo pipefail
cd ${REMOTE_DIR}
chmod +x scripts/*.sh scripts/*.py || true
if [[ ! -d .venv ]]; then
    python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip >/dev/null
.venv/bin/pip install -e .
pkill -f "python.*-m tolu.app" 2>/dev/null || true
export DISPLAY="\${DISPLAY:-:0}"
export XDG_RUNTIME_DIR="\${XDG_RUNTIME_DIR:-/run/user/\$(id -u)}"
export PIPEWIRE_RUNTIME_DIR="\${PIPEWIRE_RUNTIME_DIR:-\${XDG_RUNTIME_DIR}}"
nohup .venv/bin/python -m tolu.app --config config.yaml > tolu.log 2>&1 < /dev/null &
echo "Tolu started (PID: \$!). Logs: ${REMOTE_DIR}/tolu.log"
EOF
