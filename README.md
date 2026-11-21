# Tolu — Fast Local-First AI Voice Assistant (Windows & Raspberry Pi 5)

**Tolu** is a fast, warm, upbeat female AI voice assistant that runs **100% locally** on both your **Windows PC** (for development & daily desktop use) and a **Raspberry Pi 5** (dedicated device)—with zero paid APIs or rate limits.

---

## Key Features & Architecture

```text
[Mic / Spacebar Push-to-Talk]
   │ 16kHz PCM stream
   ▼
1. openWakeWord ("hey Tolu" custom model, placeholder wake word, or Spacebar PTT)
   │ Triggers wake -> plays cheerful 3-note chime
   ▼
2. Silero VAD + RMS Recorder (Stops listening immediately as soon as you stop talking)
   │ WAV buffer
   ▼
3. faster-whisper (int8 CPU-friendly STT + normalizes "Tulu"/"Cholu"/"Toolu"/"Tolo" -> "Tolu")
   │ Recognized transcript
   ▼
4. FAST INTENT ROUTER (<50ms, ZERO LLM call for common commands!)
   ├─► Timers & Alarms ("set a timer for 10 minutes", "set an alarm for 7:30 am")
   ├─► Reminders in SQLite ("remind me at 6 to call mom", "what are my reminders")
   ├─► Notes / To-Do List in SQLite ("add eggs to my list", "what's on my list")
   ├─► Time & Date ("what time is it", "what's today's date")
   ├─► Weather via Open-Meteo ("what's the weather", "weather in Tokyo" — free, no key)
   ├─► Volume & Media ("volume up", "set volume to 50%", "stop", "pause")
   ├─► Local Music ("play music", "next song", "stop music")
   ├─► Math & Unit Conversions ("what is 25 times 14", "convert 10 miles to km", "72 F in C")
   └─► Help ("what can you do?")
   │
   │ (Only unmatched open-ended questions continue to Step 5)
   ▼
5. Streaming Local Ollama LLM (llama3.2:3b kept warm in RAM via keep_alive="30m")
   │ Streams sentence-by-sentence
   ▼
6. Streaming Piper TTS (en_US-amy-medium starts speaking Sentence 1 while Sentence 2 generates!)
```

---

## Windows Quick Start

Run Tolu on your Windows PC right now:

```powershell
# 1. Activate the virtual environment
cd C:\KipHero
.\.venv\Scripts\Activate.ps1

# 2. Run diagnostics to check your mic, speaker, Ollama, Piper voice, and wake word
python -m tolu.app --check

# 3. Chat with Tolu in the terminal immediately (no mic required! Tests the Fast Intent Router & LLM)
python -m tolu.app --text

# 4. Run full voice mode + lively WebSocket UI (open http://127.0.0.1:8080 in your browser)
#    Press SPACEBAR in the terminal or browser at any time for Push-to-Talk!
python -m tolu.app
```

### Selecting Your Windows Microphone / Speaker
Run `python -m tolu.app --check` to see your default input/output devices. To pick a specific device in [`config.yaml`](config.yaml), set `audio.input_device` or `audio.output_device` to either the integer device index or any substring of the device name (e.g., `"USB Microphone"`).

---

## Raspberry Pi 5 Setup

### Hardware Needed
- **Raspberry Pi 5** (4 GB or 8 GB RAM) running Raspberry Pi OS (64-bit Bookworm)
- **USB Microphone**
- **Speaker** (Bluetooth, USB, or 3.5mm/DAC via PipeWire/ALSA)
- **Screen** (5-inch or 7-inch display for full-screen kiosk UI)

### Automated Pi Installation
```bash
chmod +x scripts/install_pi.sh
./scripts/install_pi.sh
```
This installs PipeWire/PortAudio, sets up `.venv`, downloads the `openWakeWord` models, downloads the `en_US-amy-medium` Piper voice, installs Ollama + `llama3.2:3b`, and enables the `tolu-assistant` and `tolu-kiosk` systemd services on boot.

---

## Adding New Skills to the Fast Intent Router

Adding a new instant skill to [`tolu/router.py`](tolu/router.py) takes just a few lines using `router.register_skill(name, regex_pattern, handler)`:

```python
from tolu.router import RouterResult

def handle_coin_flip(text: str, match) -> RouterResult:
    import random
    side = random.choice(["heads", "tails"])
    return RouterResult(
        handled=True,
        skill="coin_flip",
        reply=f"I flipped a coin and it landed on {side}!",
    )

# Register on your FastIntentRouter instance:
assistant.router.register_skill(
    name="coin_flip",
    pattern=r"\b(flip\s+a\s+coin|heads\s+or\s+tails)\b",
    handler=handle_coin_flip,
)
```

Custom skills are evaluated **first** before built-in skills and before Ollama, executing in under 5 milliseconds.

---

## Training the Custom `"hey Tolu"` Wake Word

Until `models/hey_tolu.onnx` is present, Tolu automatically uses the built-in placeholder (`"hey jarvis"`) plus **Spacebar Push-to-Talk**.

1. Generate the openWakeWord training config:
   ```bash
   python scripts/train_wake_word.py --generate-config models/hey_tolu_training.yaml --phrase "hey Tolu"
   ```
2. Run openWakeWord's synthetic training pipeline (or train an on-device verifier from 5–10 WAV clips):
   ```bash
   python scripts/train_wake_word.py --train-verifier \
     --positive-dir data/wake_word/positive \
     --negative-dir data/wake_word/negative \
     --output models/hey_tolu_verifier.pkl
   ```
3. Place the exported `hey_tolu.onnx` at `models/hey_tolu.onnx` and test it with:
   ```bash
   python scripts/train_wake_word.py --test-wav sample_hey_tolu.wav
   ```

---

## Editing Tolu's Personality

Edit [`prompts/tolu_system_prompt.txt`](prompts/tolu_system_prompt.txt) in any text editor. Tolu hot-reloads this file on every turn—no restart required.
