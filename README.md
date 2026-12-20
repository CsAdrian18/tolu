# Tolu — Local Raspberry Pi Voice Assistant

[![CI](https://github.com/CsAdrian18/tolu/actions/workflows/ci.yml/badge.svg)](https://github.com/CsAdrian18/tolu/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-334155.svg)](./LICENSE)

Local-first voice assistant for Raspberry Pi 4 (and Windows/Linux desktops) combining a custom `openWakeWord` model (`"Hey Tolu"`), `faster-whisper` speech recognition, a deterministic `<50ms` intent router, a home-server Ollama LLM "brain" over the LAN, neural TTS, and a 6-state WebSocket face UI — with zero cloud audio uploads.

> **Repository privacy & hygiene:** No voice recordings (`*.wav`), trained model binaries (`*.onnx`), personal SQLite/JSON stores (`data/`), or credentials (`.env`) are tracked in Git. All hardware hostnames and coordinates use generic defaults configurable via `config.yaml` and `.env`.

---

## Kiosk Face UI & Voice Pipeline

<p align="center">
  <img src="./docs/screenshots/tolu-pipeline-and-ui.svg" alt="Tolu 6-state WebSocket kiosk face UI and 5-stage local voice pipeline" width="100%" />
</p>

---

## Why I Built It

Commercial smart speakers send wake-triggered room audio to third-party servers and feel laggy or rigid when you want to wire in your own local tools. Running a full conversational pipeline directly on a 4 GB Raspberry Pi 4, however, hits real hardware constraints: if every "turn off the lights" or "set a 10-minute timer" wakes up a multi-billion-parameter LLM on ARM CPU cores, latency climbs to several seconds.

I built **Tolu** around two practical compromises that make local voice feel snappy on small hardware:
1. **Deterministic fast-path first (`<50ms`):** Everyday commands (lights, timers, SQLite reminders, to-do list, morning brief, math/conversions, media volume) resolve locally without touching the LLM.
2. **Edge ear/mouth + Home-server brain:** The Raspberry Pi handles wake-word detection, Silero VAD, `int8` Whisper transcription, and sentence-streamed Piper TTS at the desk, while open-ended conversational prompts stream over the home LAN to an Ollama instance running on my home server (with automatic `tinyllama` fallback and pre-cached spoken thinking fillers if generation takes `>2.5s`).

---

## Hardware Setup

| Role | Hardware | Notes |
| :--- | :--- | :--- |
| **Edge Voice Node** | Raspberry Pi 4 Model B (4 GB RAM) | Runs `openWakeWord`, `Silero VAD`, `faster-whisper (tiny.en int8)`, fast router, `Piper TTS`, and WebSocket kiosk UI |
| **Microphone** | USB omnidirectional conference/lavalier mic | `16 kHz` mono PCM capture (`sounddevice` / PipeWire) |
| **Audio Output** | 3.5 mm / USB desktop speaker | PipeWire `pw-play` sentence streaming with RMS mouth-sync envelope |
| **Optional Display** | Small HDMI / DSI desk screen (kiosk mode) | Renders `ui/` 6-state animated face (`idle`, `listening`, `thinking`, `speaking`, `happy`, `error`) |
| **Home-Server "Brain"** | Compact Linux home server on LAN *(or local PC)* | Hosts `Ollama` (`llama3.2:1b` primary, `tinyllama` fallback) over local HTTP (`:11434`) |
| **Smart Home Target** | Hubspace Wi-Fi smart bulb/lamp *(optional)* | Controlled locally/LAN via `aioafero` using `.env` credentials |

---

## Architecture

```mermaid
flowchart TD
    MIC["USB Mic (16 kHz PCM)\nor Spacebar Push-to-Talk"] --> WAKE["1. openWakeWord\nmodels/hey_tolu.onnx (fallback: hey_jarvis)"]
    WAKE --> VAD["2. Silero VAD + RMS Recorder\nStops capture after ~1.5s silence"]
    VAD --> STT["3. faster-whisper (tiny.en · CPU int8)\n+ phonetic wake-name alias cleanup"]
    STT --> ROUTER{"4. Fast Intent Router\n(<50ms deterministic match?)"}

    ROUTER -->|"Matched (11 skills)"| SKILLS["Timers · SQLite Reminders · Daily Brief\nTo-Do JSON · Hubspace Lights · Weather · Math"]
    ROUTER -->|"Open conversation"| BRAIN["5. Home-Server Ollama LLM (LAN :11434)\nllama3.2:1b -> tinyllama fallback\n6-turn window + data/memory.json"]

    SKILLS --> TTS["6. Sentence-Streamed TTS\nPiper (Pi 4) / Kokoro-82M (Desktop)"]
    BRAIN -->|"Streams sentence-by-sentence\n(>2.5s plays cached filler)"| TTS
    TTS --> SPK["Speaker Output + WebSocket Face UI\n(127.0.0.1:8080 / :8765)"]
```

---

## Tech Stack

- **Language & Runtime:** Python 3.10+, `asyncio`, `websockets`, `httpx`, `pyyaml`, `python-dotenv`, `systemd` service unit
- **Wake Word & Audio:** `openwakeword` (custom ONNX model trained via isolated Kaggle/Colab pipeline in [`scripts/wakeword/`](./scripts/wakeword/README.md)), `silero-vad`, `sounddevice`, `numpy`
- **Speech-to-Text:** `faster-whisper` (`tiny.en`, `int8` CPU quantization)
- **LLM Inference:** `Ollama` (`llama3.2:1b` + `tinyllama` fallback, `<think>` tag stripping, hot-reloaded persona prompt)
- **Text-to-Speech:** `piper-tts` (default on Raspberry Pi 4) and `kokoro-onnx` (`Kokoro-82M`, default on desktop)
- **Local Persistence & IoT:** `sqlite3` (reminders & timers), JSON stores (`data/memory.json`, `data/todo.json`), `aioafero` (Hubspace smart lighting), Open-Meteo (API-key-free weather)
- **Testing:** `pytest` + `pytest-asyncio` (22 unit and end-to-end pipeline tests with mocked audio frames and WebSocket assertions)

---

## Setup & Running

### 1. Local Desktop / Dev Setup

```bash
git clone https://github.com/CsAdrian18/tolu.git
cd tolu

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Core + full voice pipeline:
pip install -e ".[voice,dev]"
```

### 2. Configure `config.yaml` & Optional `.env`

Copy `.env.example` to `.env` if you use optional Hubspace smart lights or a private iCal feed for the spoken Daily Brief:

```bash
cp .env.example .env
```

In [`config.yaml`](./config.yaml), point `llm.host` to `http://localhost:11434` (single-machine) or your home server's LAN Ollama endpoint (e.g. `http://<homelab-host>:11434`), and set `router.weather` to your city/coordinates.

### 3. Run Hardware Diagnostics & Start Tolu

```bash
# Pre-flight check (mic, speaker, STT, TTS voice, wake-word model, RAM, Ollama reachability)
python -m tolu.app --check

# Launch Tolu + local WebSocket face UI (http://127.0.0.1:8080)
python -m tolu.app --config config.yaml
```

*(Until you drop your trained `hey_tolu.onnx` into `models/hey_tolu.onnx`, Tolu logs a startup notice and loads the built-in `hey_jarvis` wake model + `SPACEBAR` push-to-talk so everything runs out of the box. Full custom wake-word training guide: [`scripts/wakeword/README.md`](./scripts/wakeword/README.md).)*

### 4. Deploy to Raspberry Pi Over SSH

```bash
# From Linux / macOS:
./deploy.sh pi@raspberrypi.local ~/tolu

# From Windows PowerShell:
.\deploy.ps1 -RemoteTarget "pi@raspberrypi.local" -RemoteDir "~/tolu"
```

### 5. Run the Test Suite

```bash
pytest -v
```

---

## Project Status

**Status:** **Working Prototype (Active on Desk Hardware)**
- End-to-end wake-word -> VAD -> `faster-whisper` -> fast intent router -> LAN Ollama -> streaming Piper/Kokoro TTS -> 6-state WebSocket face UI is working on Windows and Raspberry Pi 4 (4 GB), backed by unit/integration tests.
- Custom `"Hey Tolu"` wake-word training notebook (`scripts/wakeword/train_hey_tolu_kaggle.ipynb`) runs in an isolated Python 3.10 `uv` environment on Kaggle T4 GPUs.

## What I Learned & Next Steps

- **What I learned:**
  - **Perceived voice latency is mostly sentence buffering, not raw tokens/sec:** Streaming Ollama output into a sentence splitter so Piper synthesizes sentence 1 while sentence 2 is still generating cut time-to-first-audio dramatically — and pre-synthesizing 4 non-repeating filler phrases (`"One sec."`, `"Let me think."`) for `>2.5s` turns eliminated awkward dead air.
  - **Whisper mis-hears custom wake names predictably:** `tiny.en` often transcribed `"Tolu"` as `"Tulu"`, `"Cholu"`, or `"Toolu"`, so normalizing phonetic aliases right after STT made downstream intent routing reliable without needing a heavier Whisper model on the Pi.
  - **Wake-word training dependency drift:** Upstream `openWakeWord` training breaks on modern Python 3.12+/NumPy 2.x/PyTorch 2.6+ hosts; isolating training inside an ephemeral `/tmp` Python 3.10 `uv` venv solved Kaggle quota and ABI conflicts cleanly.
- **Next steps:**
  - Record a short 30-second desk hardware demo clip showing wake-word trigger, face UI transitions, and LAN smart-light control.
  - Add hardware GPIO button support on the Pi 4 for physical microphone mute / push-to-talk.
  - Add Home Assistant local webhook integration alongside Hubspace.

---

## License

Released under the [MIT License](./LICENSE).
