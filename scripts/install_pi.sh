#!/usr/bin/env bash
# ==============================================================================
# install_pi.sh — Automated Offline Setup for Tolu on Raspberry Pi 5 (Debian/Bookworm)
# ==============================================================================
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

echo "==> [1/6] Installing system audio & display packages ..."
sudo apt-get update
sudo apt-get install -y \
  python3-venv python3-pip python3-dev \
  pipewire pipewire-audio-client-libraries alsa-utils libportaudio2 \
  chromium-browser unclutter curl

echo "==> [2/6] Setting up Python virtual environment (.venv) ..."
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -e ".[pi]"

echo "==> [3/6] Downloading openWakeWord built-in models (for offline placeholder use) ..."
.venv/bin/python -c "import openwakeword; openwakeword.utils.download_models()"

echo "==> [4/6] Downloading Piper TTS warm female voice model (en_US-amy-medium) ..."
mkdir -p models/piper
PIPER_BASE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium"
if [[ ! -f models/piper/en_US-amy-medium.onnx ]]; then
  curl -L "${PIPER_BASE}/en_US-amy-medium.onnx" -o models/piper/en_US-amy-medium.onnx
  curl -L "${PIPER_BASE}/en_US-amy-medium.onnx.json" -o models/piper/en_US-amy-medium.onnx.json
fi

echo "==> [5/6] Ensuring local Ollama server and pulling default LLM (llama3.2:3b) ..."
if ! command -v ollama >/dev/null 2>&1; then
  curl -fsSL https://ollama.com/install.sh | sh
fi
sudo systemctl enable --now ollama || true
ollama pull llama3.2:3b

echo "==> [6/6] Installing systemd services (tolu-assistant & tolu-kiosk) ..."
sed "s|__REPO_DIR__|${REPO_DIR}|g; s|__USER__|$(whoami)|g; s|__UID__|$(id -u)|g" \
  systemd/tolu-assistant.service | sudo tee /etc/systemd/system/tolu-assistant.service >/dev/null

sed "s|__REPO_DIR__|${REPO_DIR}|g; s|__USER__|$(whoami)|g; s|__UID__|$(id -u)|g" \
  systemd/tolu-kiosk.service | sudo tee /etc/systemd/system/tolu-kiosk.service >/dev/null

chmod +x scripts/start_kiosk.sh scripts/train_wake_word.py
sudo systemctl daemon-reload
sudo systemctl enable tolu-assistant.service tolu-kiosk.service

echo ""
echo "Tolu installation complete!"
echo "Start Tolu now with:"
echo "  sudo systemctl start tolu-assistant.service tolu-kiosk.service"
