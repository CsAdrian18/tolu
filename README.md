# Tolu — Local-First AI Voice Companion (Windows & Raspberry Pi 4)

**Tolu** (she/her) is Adrian's warm, playful, witty, local-first AI voice friend. She runs **100% locally** on your PC and Raspberry Pi 4 (4GB)—with zero cloud LLM dependencies, no API limits, natural **Kokoro-82M** & **Piper TTS** voices, persistent local memory, Hubspace smart light control, and a smooth 6-expression animated face UI.

---

## Architecture & Pipeline

```text
[USB Mic / Backup Spacebar Push-to-Talk]
   │ 16kHz PCM stream
   ▼
1. openWakeWord ("Hey Tolu" custom model at models/hey_tolu.onnx, or "hey_jarvis" placeholder)
   │ Triggers wake -> plays cheerful 3-note chime
   ▼
2. Silero VAD + RMS Recorder (Stops recording after ~1.5s of silence)
   │ WAV buffer
   ▼
3. faster-whisper ("tiny.en" int8 on CPU + normalizes "Tulu"/"Cholu"/"Toolu"/"Tolo" -> "Tolu")
   │ Recognized transcript
   ▼
4. FAST INTENT ROUTER (<50ms, ZERO LLM call for common commands!)
   ├─► Persistent Memory in data/memory.json ("remember that...", "what do you remember about me?")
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
5. Streaming Local Ollama LLM (llama3.2:1b + tinyllama fallback + data/memory.json facts)
   │ Speaks quick acknowledgment ("Mm, let me think.") if reply takes > 2 seconds
   │ Streams sentence-by-sentence (6-exchange sliding memory window)
   ▼
6. Streaming Kokoro-82M / Piper TTS (Starts speaking at the first full sentence!)
```

---

## Voices: Kokoro-82M vs. Piper TTS (`samples/`)

Tolu supports two 100% local CPU TTS engines in [`tolu/tts.py`](tolu/tts.py), switchable in [`config.yaml`](config.yaml):

1. **Kokoro-82M (`engine: "kokoro"`, default on PC)**:
   - Ultra-natural, expressive human prosody powered by `kokoro-onnx` (`models/kokoro/kokoro-v1.0.int8.onnx` + `models/kokoro/voices-v1.0.bin`).
   - Built-in natural female voices: **`af_heart`** (default — warm, expressive), **`af_bella`**, **`af_nicole`**.
2. **Piper TTS (`engine: "piper"`, automatic fallback & Raspberry Pi 4 default)**:
   - Ultra-fast, low-memory neural TTS (`auto_piper_on_pi: true` automatically selects Piper on a 4GB ARM Raspberry Pi 4 so replies stay instant).
   - Tested female voices in `models/piper/`: `en_US-amy-medium`, `en_US-hfc_female-medium`, `en_US-kristin-medium`, `en_GB-cori-high`, `en_US-lessac-high`.

Compare all generated voice comparison files side-by-side in the local `samples/` folder:
- `samples/kokoro_af_heart.wav` *(Default)*
- `samples/kokoro_af_bella.wav`
- `samples/kokoro_af_nicole.wav`
- `samples/piper_en_US-hfc_female-medium.wav`
- `samples/piper_en_US-kristin-medium.wav`
- `samples/piper_en_GB-cori-high.wav`
- `samples/piper_en_US-lessac-high.wav`

To switch voices in [`config.yaml`](config.yaml):
```yaml
tts:
  engine: "kokoro"          # Or "piper"
  auto_piper_on_pi: true    # Automatically use Piper when running on Raspberry Pi ARM
  kokoro_voice: "af_heart"  # Try "af_heart", "af_bella", or "af_nicole"
  voice: "en_US-kristin-medium"
  model_path: "models/piper/en_US-kristin-medium.onnx"
  config_path: "models/piper/en_US-kristin-medium.onnx.json"
```

---

## Personality & Persistent Memory (`data/memory.json`)

- **Friend-Style Persona ([`prompts/tolu_system_prompt.txt`](prompts/tolu_system_prompt.txt))**:
  - Tolu calls you **Adrian**, uses natural contractions, reacts to what you say (*"Ooh, nice!"*, *"Wait, seriously?"*), asks occasional follow-up questions, and never says *"As an AI"*.
- **Persistent Local Facts (`data/memory.json`)**:
  - Tell her: *"Tolu, remember that my favorite coffee is an iced cortado"* or *"remember that my server IP ends in 71"*.
  - Ask her: *"Tolu, what do you remember about me?"* or *"forget that my favorite coffee is an iced cortado"*.
  - All remembered facts are stored locally in `data/memory.json` (excluded from Git via `.gitignore`) and automatically injected into her system prompt on every conversation turn.
- **>2s Thinking Acknowledgment**:
  - If a complex question takes Ollama more than 2 seconds (`thinking_ack_delay_sec: 2.0`), Tolu speaks a quick *"Mm, let me think."* before her answer so there's never awkward silence.

---

## Training the `"Hey Tolu"` Wake Word (Official Google Colab Notebook)

Because training `openWakeWord` neural networks requires Linux dependencies (`piper-sample-generator` + GPU augmentation), the easiest and fastest way to produce `models/hey_tolu.onnx` is the official **openWakeWord Google Colab Notebook**:

### Step-by-Step Google Colab Instructions

1. **Open the Official openWakeWord Google Colab Notebook**:
   - Go to: `https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb`
   - (Or open the notebook link from the [openWakeWord GitHub README](https://github.com/dscripka/openWakeWord#training-new-models)).
2. **Select a GPU Runtime in Colab**:
   - In the top menu, click **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU** and click **Save**.
3. **Enter the Exact `"hey tolu"` Settings in Cell 1 / Parameters**:
   - **`target_word`**:
     ```text
     hey_tolu
     ```
     *(Tip: in the full training notebook where multiple phonetic spellings are accepted, use `["hey tolu", "hay tolu", "hey too loo"]`; in the basic single-word Colab field, enter `hey_tolu` or `hey tolu`.)*
   - **`number_of_examples`**: `5000` (or `10000` for higher robustness)
   - **`number_of_training_steps`**: `15000` (or `50000` in full mode)
   - **`false_activation_penalty`**: `1500`
4. **Run All Cells**:
   - Click **Runtime $\rightarrow$ Run all**.
   - First, click the "Test Target Word" audio player in Cell 1 to confirm the synthetic voice pronounces `"hey tolu"` clearly.
   - Wait ~15–25 minutes while Colab generates synthetic Piper clips, augments them with room impulse responses and background noise, and exports the ONNX model.
5. **Download & Install `hey_tolu.onnx`**:
   - At the end of the Colab notebook, `hey_tolu.onnx` (and `hey_tolu.tflite`) will download automatically to your computer.
   - Place `hey_tolu.onnx` inside this project's `models/` folder:
     ```text
     models/hey_tolu.onnx
     ```
6. **Automatic Activation**:
   - Tolu checks for `models/hey_tolu.onnx` on startup ([`tolu/wake_word.py`](tolu/wake_word.py)). The moment `models/hey_tolu.onnx` is present, she automatically switches from the `"hey_jarvis"` placeholder to **`"hey Tolu"`**—no code changes needed!
   - You can also test your downloaded model against a recorded 16 kHz mono WAV file using:
     ```bash
     python scripts/train_wake_word.py --test-wav my_hey_tolu_recording.wav
     ```

---

## Setup & Running Tolu

### Windows Quick Start
```powershell
.\.venv\Scripts\Activate.ps1
python -m tolu.app --check
python -m tolu.app --text
python -m tolu.app
```

### Raspberry Pi 4 (4GB) Automated Setup
```bash
chmod +x scripts/install_pi.sh
./scripts/install_pi.sh
```

### Pointing the Brain at Another Machine Later
Edit `llm.host` and `llm.model` in [`config.yaml`](config.yaml) to point at any remote Ollama server on your home network while keeping the Pi's local `tinyllama` as an automatic fallback:
```yaml
llm:
  host: "http://remote-host.local:11434"
  model: "llama3.2:3b"
  fallback_host: "http://localhost:11434"
  fallback_model: "tinyllama"
```
