# Tolu — Local-First AI Voice Companion (Raspberry Pi 4 & Windows)

**Tolu** (she/her) is a warm, confident, playful, local-first AI voice assistant that runs **100% locally** on a **4GB Raspberry Pi 4** (and Windows for development)—with no cloud LLM dependency, no API rate limits, and a smooth, modern, feminine animated face UI.

---

## Architecture & Pipeline

```text
[USB Mic / Backup Spacebar Push-to-Talk]
   │ 16kHz PCM stream
   ▼
1. openWakeWord ("Hey Tolu" custom model, or pre-trained "hey_jarvis" placeholder)
   │ Triggers wake -> plays cheerful 3-note chime
   ▼
2. Silero VAD + RMS Recorder (Stops recording after ~1.5s of silence)
   │ WAV buffer
   ▼
3. faster-whisper ("tiny.en" int8 on CPU + normalizes "Tulu"/"Cholu"/"Toolu"/"Tolo" -> "Tolu")
   │ Recognized transcript
   ▼
4. FAST INTENT ROUTER (<50ms, ZERO LLM call for common commands!)
   ├─► Hubspace Smart Light via aioafero ("Tolu, lights off", "set lights to 50%", "make lights coral")
   ├─► Timers & Alarms ("set a timer for 10 minutes", "set an alarm for 7:30 am")
   ├─► Reminders in SQLite ("remind me at 6 to call mom", "what are my reminders")
   ├─► Notes / To-Do List in SQLite ("add eggs to my list", "what's on my list")
   ├─► Time & Date ("what time is it", "what's today's date")
   ├─► Weather via Open-Meteo ("what's the weather", "weather in Tokyo")
   ├─► Volume & Media ("volume up", "set volume to 50%", "stop", "pause")
   ├─► Local Music ("play music", "next song", "stop music")
   └─► Math & Unit Conversions ("what is 25 times 14", "convert 10 miles to km")
   │
   │ (Unmatched conversational questions continue to Step 5)
   ▼
5. Streaming Local Ollama LLM (Default: llama3.2:1b, automatic fallback: tinyllama)
   │ Streams sentence-by-sentence (6-exchange sliding memory window)
   ▼
6. Streaming Piper TTS (en_US-amy-medium starts speaking at the first full sentence!)
```

---

## Animated Face UI (`ui/`)

Tolu's full-screen visual face (`http://127.0.0.1:8080`) renders a smooth, modern, minimal feminine face on an HTML5 Canvas with **6 distinct expressions**:
- **`idle`**: Slow graceful blink, delicate arched brows and outer eyelash wings, rose-coral breathing glow (`#FF6B8B`), serene smile.
- **`listening`**: Attentive widened eyes, lifted brows, electric teal (`#00F5D4`) sound-reactive concentric rings that scale with live mic volume.
- **`thinking`**: Thoughtful upward gaze, swirling iris-violet (`#A66CFF`) orbital rings.
- **`speaking`**: Expressive eyes and smooth vocal mouth/lip animation synced in real time to Piper TTS audio volume (`#FF8E72`).
- **`happy`**: Joyful upward crescent arc eyes (`^ ^`), golden-rose blush glow (`#FFD166`), and radiant smile.
- **`error`**: Sympathetic tilted brows, soft crimson-amber pulse (`#FF4D6D`), and polite spoken explanation.

Press **`D`** in the browser at any time to open the developer toolbar and preview all 6 expressions or trigger Push-to-Talk.

---

## Setup Guide

### 1. Raspberry Pi 4 (4GB) Automated Setup

```bash
chmod +x scripts/install_pi.sh
./scripts/install_pi.sh
```

This script:
1. Installs PipeWire, ALSA, PortAudio, and Chromium for kiosk mode.
2. Creates `.venv` and installs Tolu with `openwakeword`, `faster-whisper`, `piper-tts`, `silero-vad`, and `aioafero`.
3. Downloads the `openWakeWord` built-in models.
4. Downloads the `en_US-amy-medium` natural female Piper TTS voice.
5. Installs Ollama and pulls both **`llama3.2:1b`** (default) and **`tinyllama`** (fallback).
6. Installs and enables `tolu.service` and `tolu-kiosk.service` in `/etc/systemd/system/` plus the desktop shortcut `~/.local/share/applications/tolu.desktop`.

### 2. Windows Quick Start

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Run system diagnostics
python -m tolu.app --check

# 3. Chat with Tolu in terminal text mode (tests Fast Intent Router, Smart Lights, & Ollama)
python -m tolu.app --text

# 4. Run full voice mode + visual UI (open http://127.0.0.1:8080 in your browser)
python -m tolu.app
```

### 3. RAM Management on a 4GB Raspberry Pi 4
Tolu preloads her models once at startup (`assistant.preload_models: true` in `config.yaml`), keeps conversation memory trimmed to the last **6 exchanges**, and logs her exact process RSS and system RAM footprint right after startup:
```text
[RAM] Tolu RSS: ... MB | System RAM: .../... MB used (... MB free, ...%)
```

---

## Hubspace Smart Light Setup (`.env`)

Tolu controls Hubspace smart lights using the unofficial `aioafero` library. Your Hubspace credentials live **only in a `.env` file** in the project root (never in `config.yaml` and never committed to Git):

```ini
HUBSPACE_USERNAME=your_hubspace_email@example.com
HUBSPACE_PASSWORD=your_hubspace_password
# Optional: target a specific light by name substring (leave blank to control all lights)
HUBSPACE_LIGHT_NAME=Bedroom
```

Supported voice commands:
- **On / Off**: *"Tolu, lights off"*, *"Tolu, turn on the lights"*, *"turn the bedroom light off"*
- **Brightness**: *"Tolu, set the lights to 50 percent"*, *"dim the lights"*, *"brighten the lights"*
- **Color & Temperature**: *"Tolu, make the lights coral"*, *"set the lights to warm white"*, *"change the lights to blue"*

If the light is offline or `.env` is not configured, Tolu transitions to her `error` expression and politely tells you the light is unreachable.

---

## Training the Custom `"Hey Tolu"` Wake Word

Until `models/hey_tolu.onnx` exists, Tolu uses the pre-trained `"hey_jarvis"` model as a placeholder (plus **`SPACEBAR`** as a backup push-to-talk key).

### Synthetic-Data Method (Piper-Generated `"hey tolu"` Samples)

1. **Synthesize positive `"hey tolu"` WAV variations using Piper TTS**:
   ```bash
   python scripts/train_wake_word.py --generate-piper-samples 50 --positive-dir data/wake_word/positive
   ```
2. **Generate the `openWakeWord` training configuration YAML**:
   ```bash
   python scripts/train_wake_word.py --generate-config models/hey_tolu_training.yaml --phrase "hey Tolu"
   ```
3. **Train the full ONNX model (or train a lightweight on-device verifier)**:
   - Full ONNX pipeline with `openWakeWord`:
     ```bash
     git clone https://github.com/dscripka/openWakeWord
     git clone https://github.com/rhasspy/piper-sample-generator
     python openWakeWord/openwakeword/train.py --training_config models/hey_tolu_training.yaml --generate_clips
     python openWakeWord/openwakeword/train.py --training_config models/hey_tolu_training.yaml --augment_clips
     python openWakeWord/openwakeword/train.py --training_config models/hey_tolu_training.yaml --train_model
     cp models/hey_tolu_training/hey_tolu.onnx models/hey_tolu.onnx
     ```
   - Or train an on-device verifier directly from `data/wake_word/positive/*.wav` and `data/wake_word/negative/*.wav`:
     ```bash
     python scripts/train_wake_word.py --train-verifier \
       --positive-dir data/wake_word/positive \
       --negative-dir data/wake_word/negative \
       --output models/hey_tolu_verifier.pkl
     ```
4. **Verify your model against a 16 kHz mono WAV recording**:
   ```bash
   python scripts/train_wake_word.py --test-wav sample_hey_tolu.wav
   ```

---

## Switching Models, Voices & Pointing the Brain at Another Machine

All model, voice, and host settings live in [`config.yaml`](config.yaml):

### 1. Switching LLM Models
```yaml
llm:
  host: "http://localhost:11434"
  model: "llama3.2:1b"          # Default fast model for Pi 4 (4GB)
  fallback_host: "http://localhost:11434"
  fallback_model: "tinyllama"   # Automatic fallback if primary model is unavailable
```
To switch to another model, run `ollama pull <model_name>` and update `llm.model` in `config.yaml`.

### 2. Pointing the Brain at Another Machine Later (e.g., ZimaBoard or Home Server)
When you want the Raspberry Pi 4 to act as the body and a remote server (such as a ZimaBoard running Ollama on port `11434`) to act as the brain, simply update `llm.host` and `llm.model` in `config.yaml`:

```yaml
llm:
  host: "http://zimaos.local:11434"     # Or "http://192.168.0.71:11434"
  model: "llama3.2:3b"                  # Or "qwen3:4b" (thinking output is automatically stripped)
  fallback_host: "http://localhost:11434"
  fallback_model: "tinyllama"           # Automatically used if the remote server is offline!
```

### 3. Switching Piper Female Voices
Two natural female English voices work great with Piper:
- **`en_US-amy-medium`** (warm, friendly — default)
- **`en_US-lessac-medium`** (clear, expressive)

To switch to `en_US-lessac-medium`:
```bash
curl -L https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx \
  -o models/piper/en_US-lessac-medium.onnx
curl -L https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json \
  -o models/piper/en_US-lessac-medium.onnx.json
```
Then update `tts.voice`, `tts.model_path`, and `tts.config_path` in [`config.yaml`](config.yaml).
