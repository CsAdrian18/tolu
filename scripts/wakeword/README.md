# Training the Custom `"Hey Tolu"` Wake Word in Google Colab

This folder contains everything needed to train a custom **`hey_tolu.onnx`** (and **`hey_tolu.tflite`**) model for **openWakeWord** using Google Colab's free T4 GPU—with zero local NVIDIA GPU required.

### Files in `scripts/wakeword/`
- **[`train_hey_tolu_colab.ipynb`](train_hey_tolu_colab.ipynb)**: Ready-to-run 2026 Google Colab notebook with `"hey tolu"` pre-filled (`MODEL_NAME = "hey_tolu"`), the `piper-phonemize` Python 3.11/3.12 fix pre-applied, an optional cell to upload ~20 real voice recordings, and export to both `.onnx` and `.tflite`.
- **[`record_samples.py`](record_samples.py)**: Optional local microphone helper to record ~20 clips of your voice saying `"hey tolu"` in under a minute so you can upload them into Step 4 of the Colab notebook.

---

## Click-by-Click Google Colab Steps

1. **Open the Notebook in Google Colab**:
   - Go to [https://colab.research.google.com/](https://colab.research.google.com/)
   - Click **File $\rightarrow$ Upload notebook** and select:
     ```text
     C:\KipHero\scripts\wakeword\train_hey_tolu_colab.ipynb
     ```
2. **Enable the Free T4 GPU**:
   - In the top menu, click **Runtime $\rightarrow$ Change runtime type**.
   - Under **Hardware accelerator**, select **T4 GPU** and click **Save**.
3. *(Optional)* **Record ~20 Clips of Your Own Voice**:
   - If you want even higher accuracy for your voice, run this locally in PowerShell before running Step 4 in Colab:
     ```powershell
     cd C:\KipHero
     .\.venv\Scripts\python.exe scripts\wakeword\record_samples.py --positive-only --positive-count 20
     ```
   - In **Step 4** of the Colab notebook, check the box `UPLOAD_MY_VOICE_CLIPS = True` and upload the 20 `.wav` files from `C:\KipHero\data\wake_word\real_positive\`.
4. **Click "Run all"**:
   - In the top menu, click **Runtime $\rightarrow$ Run all**.
   - Wait ~15–20 minutes while Colab generates synthetic samples, trains the DNN on the T4 GPU, and exports `hey_tolu.onnx` and `hey_tolu.tflite`.
5. **Download & Drop into `C:\KipHero\models\`**:
   - Step 6 will automatically download **`hey_tolu.onnx`** (and **`hey_tolu.tflite`**) to your browser's `Downloads` folder.
   - Move `hey_tolu.onnx` to:
     ```text
     C:\KipHero\models\hey_tolu.onnx
     ```

---

## Automatic Activation & Tuning Threshold in `config.yaml`

When you start Tolu (`python -m tolu.app`), [`tolu/wake_word.py`](../../tolu/wake_word.py) automatically checks for `models/hey_tolu.onnx` and logs:
```text
[WAKE WORD] Loaded CUSTOM wake model: 'hey_tolu' from C:\KipHero\models\hey_tolu.onnx (say 'hey Tolu', threshold=0.45).
```

To adjust sensitivity, edit `wake_word.detection_threshold` in [`config.yaml`](../../config.yaml):
```yaml
wake_word:
  custom_model_path: "models/hey_tolu.onnx"
  placeholder_model: "hey_jarvis"
  detection_threshold: 0.45   # Lower (e.g. 0.32 - 0.40) = easier to trigger; Higher (0.55+) = stricter
```

---

## Copying `hey_tolu.onnx` to Your Raspberry Pi or ZimaBoard Later

Once `C:\KipHero\models\hey_tolu.onnx` is in place, copy it to your Raspberry Pi or ZimaBoard over SSH with a single `scp` command from Windows PowerShell:

```powershell
# Copy to Raspberry Pi:
scp C:\KipHero\models\hey_tolu.onnx aw@adrian-pi.local:~/tolu/models/hey_tolu.onnx

# Copy to ZimaBoard (if running Tolu there):
scp C:\KipHero\models\hey_tolu.onnx root@zimaos.local:~/tolu/models/hey_tolu.onnx
```
Then restart the service on the device (`sudo systemctl restart tolu.service`).
