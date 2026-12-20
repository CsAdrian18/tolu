#!/usr/bin/env bash
# ==============================================================================
# start_kiosk.sh — Launch Tolu's Full-Screen Visual UI in Chromium Kiosk Mode
# ==============================================================================
set -euo pipefail

UI_URL="${TOLU_UI_URL:-http://127.0.0.1:8080}"
export DISPLAY="${DISPLAY:-:0}"

# Hide mouse cursor when idle and disable screen blanking
if command -v xset >/dev/null 2>&1; then
  xset s off || true
  xset -dpms || true
  xset s noblank || true
fi

if command -v unclutter >/dev/null 2>&1; then
  unclutter -idle 0.5 -root &
fi

# Wait briefly for Tolu's local HTTP server to accept connections
for _ in {1..20}; do
  if curl -fsS "${UI_URL}" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

CHROMIUM_BIN="chromium-browser"
if ! command -v "${CHROMIUM_BIN}" >/dev/null 2>&1; then
  CHROMIUM_BIN="chromium"
fi

exec "${CHROMIUM_BIN}" \
  --kiosk \
  --app="${UI_URL}" \
  --noerrdialogs \
  --disable-infobars \
  --disable-session-crashed-bubble \
  --autoplay-policy=no-user-gesture-required \
  --check-for-update-interval=31536000
