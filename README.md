# Tolu — Local-First AI Voice Companion (Windows & Raspberry Pi 4)

**Tolu** (she/her) is Adrian's calm, sharp, direct, local-first AI voice friend. She runs **100% locally** on your PC and Raspberry Pi 4 (4GB)—with zero cloud LLM dependencies, no API limits, natural **Kokoro-82M** & **Piper TTS** voices, a spoken **Daily Brief**, persistent local memory (`data/memory.json`), a local JSON to-do list (`data/todo.json`), Hubspace smart light control, and a smooth 6-expression animated face UI.

---

## Architecture & Pipeline

```text
[USB Mic / Backup Spacebar Push-to-Talk]
   │ 16kHz PCM stream
   ▼
1. openWakeWord ("Hey Tolu" custom model at models/hey_tolu.onnx, or "hey_jarvis" placeholder)
   │ Logs clearly at startup which wake model is loaded + adjustable detection_threshold
   │ Triggers wake -> plays cheerful 3-note chime
   ▼
2. Silero VAD + RMS Recorder (Stops recording after ~1.5s of silence)
   │ WAV buffer
   ▼
3. faster-whisper ("tiny.en" int8 on CPU + normalizes "Tulu"/"Cholu"/"Toolu"/"Tolo" -> "Tolu")
   │ Recognized transcript
   ▼
4. FAST INTENT ROUTER (<50ms, ZERO LLM call for common commands)
   ├─► Daily Brief ("good morning", "daily brief" -> Tallahassee weather + .env iCal + data/todo.json)
   ├─► To-Do List in data/todo.json ("add post TikTok to my to-do list for tomorrow", "mark post TikTok done")
   ├─► Persistent Memory in data/memory.json ("remember that...", "what do you remember about me?")
   ├─► Hubspace Smart Light via aioafero ("Tolu, lights off", "set lights to 50%", "make lights coral")
   ├─► Timers & Alarms ("set a timer for 10 minutes", "set an alarm for 7:30 am")
   ├─► Reminders in SQLite ("remind me at 6 to call mom", "what are my reminders")
   ├─► Time & Date ("what time is it", "what's today's date")
   ├─► Weather via Open-Meteo ("what's the weather", "weather in Tokyo")
   ├─► Volume & Media ("volume up", "set volume to 50%", "stop", "pause")
   ├─► Local Music ("play music", "next song", "stop music")
   └─► Math & Unit Conversions ("what is 25 times 14", "convert 10 miles to km")
   │
   │ (Unmatched conversational questions continue to Step 5)
   ▼
5. Streaming Local Ollama LLM (llama3.2:1b + tinyllama fallback + data/memory.json facts)
   │ Plays 1 pre-generated natural filler ("One sec.", "Let me think.", "Good question.",
   │ "Okay, give me a second.") if reply takes > 2.5s (never repeats twice in a row)
   │ Streams sentence-by-sentence (6-exchange sliding memory window)
   ▼
6. Streaming Kokoro-82M / Piper TTS (Starts speaking at the first full sentence)
```

---

## Daily Brief (`"Good morning"` / `"Daily brief"`)

Say ***"Good morning"*** or ***"Daily brief"*** and Tolu gives a calm, conversational spoken brief (under 30 seconds):
1. **Tallahassee Weather (Open-Meteo, free, no API key)**:
   - Current temperature, condition, today's high and low, and rain chance.
2. **Today's Calendar Events (`CALENDAR_ICS_URL` in `.env`)**:
   - Reads your private iCal (`.ics`) URL **only from `.env`**:
     ```ini
     CALENDAR_ICS_URL=https://calendar.google.com/calendar/ical/.../basic.ics
     ```
   - If `CALENDAR_ICS_URL` is not set in `.env`, Tolu skips the calendar section cleanly.
3. **Local To-Do List (`data/todo.json`)**:
   - Reads out tasks **due today** and anything **overdue**.
   - Voice commands:
     - *"Hey Tolu, add post TikTok to my to-do list for tomorrow"*
     - *"Add pay rent to my to-do list for today"*
     - *"Mark post TikTok done"*
     - *"What's on my list?"*

---

## Training `"Hey Tolu"` in Google Colab & Tuning Detection Threshold

At startup, Tolu checks if `models/hey_tolu.onnx` exists and logs clearly which wake word model is active:
- Until `models/hey_tolu.onnx` exists, Tolu logs that the custom model still needs training and loads the built-in **`hey_jarvis`** placeholder (so saying *"hey jarvis"* or pressing **`SPACEBAR`** triggers her).
- Once `models/hey_tolu.onnx` is placed in `models/`, she automatically switches to **`"hey Tolu"`**.

### Google Colab Step-by-Step Instructions

1. **Open the Official openWakeWord Google Colab Training Notebook**:
   - `https://colab.research.google.com/drive/1q1oe2zOyZp7UsB3jJiQ1IFn8z5YfjwEb`
2. **Select a GPU Runtime**:
   - Click **Runtime $\rightarrow$ Change runtime type $\rightarrow$ T4 GPU $\rightarrow$ Save**.
3. **Enter These Exact Settings for `"hey tolu"`**:
   - **Phrase spelling (`target_word`)**: `hey_tolu` *(or `hey tolu` — in the full multi-spelling notebook use `["hey tolu", "hay tolu", "hey too loo"]`)*
   - **Number of samples (`number_of_examples`)**: `5000` (or `10000` for full training)
   - **Training steps (`number_of_training_steps`)**: `15000` (or `50000` in full mode)
   - **False activation penalty (`false_activation_penalty`)**: `1500`
4. **Run All Cells**:
   - Click **Runtime $\rightarrow$ Run all**. At completion, `hey_tolu.onnx` downloads automatically.
5. **Install the Model**:
   - Move the downloaded file to:
     ```text
     C:\KipHero\models\hey_tolu.onnx
     ```
6. **Tune Detection Threshold in [`config.yaml`](config.yaml)**:
   ```yaml
   wake_word:
     custom_model_path: "models/hey_tolu.onnx"
     placeholder_model: "hey_jarvis"
     detection_threshold: 0.45   # Lower (e.g. 0.32 - 0.40) = more sensitive; Higher (0.55+) = stricter
   ```

---

## Voices: Kokoro-82M vs. Piper TTS (`samples/`)

Compare all 7 generated voice samples in `samples/`:
- `samples/kokoro_af_heart.wav` *(Default on PC)*
- `samples/kokoro_af_bella.wav`
- `samples/kokoro_af_nicole.wav`
- `samples/piper_en_US-hfc_female-medium.wav`
- `samples/piper_en_US-kristin-medium.wav`
- `samples/piper_en_GB-cori-high.wav`
- `samples/piper_en_US-lessac-high.wav`

---

## Hubspace Smart Light & Calendar `.env` Template

Create a `.env` file in the project root (ignored by Git via [`.gitignore`](.gitignore)):
```ini
# Optional: Hubspace Smart Light Login (for "Tolu, lights off")
HUBSPACE_USERNAME=your_hubspace_email@example.com
HUBSPACE_PASSWORD=your_hubspace_password
HUBSPACE_LIGHT_NAME=Bedroom

# Optional: Private iCal (.ics) URL for Daily Brief
CALENDAR_ICS_URL=https://your-calendar-provider.example.com/private/basic.ics
```
