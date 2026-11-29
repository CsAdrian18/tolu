# Training the Custom `"Hey Tolu"` Wake Word in Google Colab

This folder contains the ready-to-run Google Colab notebook and local recording helper to train **`hey_tolu.onnx`** and **`hey_tolu.tflite`** on a fresh **Colab T4 GPU** runtime (Python 3.13, PyTorch 2.6+).

### Baked-In Fixes in [`train_hey_tolu_colab.ipynb`](train_hey_tolu_colab.ipynb)
1. **Single Settings Cell at the Top (Step 1)**:
   - `MODEL_NAME = "hey_tolu"`
   - `TARGET_PHRASES = ["hey tolu", "hay tolu", "hey too loo"]`
   - `CUSTOM_NEGATIVE_PHRASES = ["hey there", "hello", "hey totally", "hey tony", "hey tallulah", "told you", "tolu"]`
   - `N_SAMPLES = 3000`, `N_SAMPLES_VAL = 1000`, `TRAINING_STEPS = 10000`, `LAYER_SIZE = 32`, `MAX_NEGATIVE_WEIGHT = 1500`, `TARGET_FALSE_POSITIVES_PER_HOUR = 0.2`.
2. **PyTorch 2.6+ `weights_only` Fix**:
   - Sets `os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"` across the notebook and child `train.py` processes so `deep-phonemizer` checkpoints load cleanly.
3. **Training Dependencies**:
   - Installs `torchinfo torchmetrics "speechbrain<1.0" audiomentations torch-audiomentations acoustics mutagen pronouncing datasets deep-phonemizer`.
4. **Modern `piper-sample-generator` Shim**:
   - Downloads `/content/piper-sample-generator/models/en_US-libritts_r-medium.pt` and writes `/content/piper-sample-generator/generate_samples.py` importing `generate_samples` / `generate_samples_onnx` from `piper_sample_generator.__main__` with `model` defaulted to `models/en_US-libritts_r-medium.pt`.
5. **Direct openWakeWord v0.5.1 Backbone Download**:
   - Downloads `melspectrogram.onnx` and `embedding_model.onnx` (plus `.tflite` and `silero_vad.onnx`) directly from the `v0.5.1` GitHub release into `/content/openwakeword/openwakeword/resources/models/` without calling `download_models()` from `/content`.
6. **Idempotent 17GB Feature Download**:
   - Automatically skips downloading `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` if it already exists on the instance.
7. **Clear `[PASS]` / `[FAIL]` After Every Stage**:
   - Halts immediately with a clear `[FAIL]` message if any step or artifact check fails.
8. **Exports & Auto-Downloads Both `.onnx` and `.tflite`**.

---

## Click-by-Click Steps

1. Go to **[https://colab.research.google.com/](https://colab.research.google.com/)** $\rightarrow$ **File $\rightarrow$ Upload notebook** $\rightarrow$ select `C:\KipHero\scripts\wakeword\train_hey_tolu_colab.ipynb`.
2. Click **Runtime $\rightarrow$ Change runtime type** $\rightarrow$ select **T4 GPU** $\rightarrow$ click **Save**.
3. Click **Runtime $\rightarrow$ Run all**.
4. When finished, your browser automatically downloads **`hey_tolu.onnx`** and **`hey_tolu.tflite`**.
5. Move `hey_tolu.onnx` to:
   ```text
   C:\KipHero\models\hey_tolu.onnx
   ```
