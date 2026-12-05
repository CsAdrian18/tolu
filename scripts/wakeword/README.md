# Training the Custom `"Hey Tolu"` Wake Word (Kaggle or Google Colab)

This folder contains ready-to-run notebooks for both **Kaggle** and **Google Colab**, plus a local microphone recording helper, to train **`hey_tolu.onnx`** and **`hey_tolu.tflite`** on a free cloud T4 GPU (Python 3.10–3.13, PyTorch 2.6+).

### Files in `scripts/wakeword/`
- **[`train_hey_tolu_kaggle.ipynb`](train_hey_tolu_kaggle.ipynb)**: Ready-to-run **Kaggle** notebook using `/kaggle/working`, optional voice clips from `/kaggle/input/hey-tolu-clips/*.wav`, and saving `hey_tolu.onnx` + `hey_tolu.tflite` directly to `/kaggle/working` for download from the **Output** tab.
- **[`train_hey_tolu_colab.ipynb`](train_hey_tolu_colab.ipynb)**: Ready-to-run **Google Colab** notebook using `/content` and browser auto-download.
- **[`record_samples.py`](record_samples.py)**: Optional local microphone helper to record ~20 clips of your voice saying `"hey tolu"` into `data/wake_word/real_positive/` (gitignored).

---

## Option A: Kaggle GPU Instructions (`train_hey_tolu_kaggle.ipynb`)

### 1. (Optional) Upload Your Voice Clips as a Private Kaggle Dataset
1. Record ~20 `.wav` clips locally on Windows:
   ```powershell
   cd C:\KipHero
   .\.venv\Scripts\python.exe scripts\wakeword\record_samples.py --positive-count 20
   ```
2. Go to **[https://www.kaggle.com/datasets](https://www.kaggle.com/datasets)** $\rightarrow$ click **+ New Dataset**.
3. Set the dataset title to **`hey-tolu-clips`** (so Kaggle mounts it at `/kaggle/input/hey-tolu-clips`).
4. Drag and drop the `.wav` files from `C:\KipHero\data\wake_word\real_positive\`, keep visibility **Private**, and click **Create**.

### 2. Run the Kaggle Notebook & Download from Output
1. Go to **[https://www.kaggle.com/code](https://www.kaggle.com/code)** $\rightarrow$ **+ New Notebook** $\rightarrow$ **File $\rightarrow$ Import Notebook** and upload `C:\KipHero\scripts\wakeword\train_hey_tolu_kaggle.ipynb`.
2. In the right-hand **Notebook Options / Settings** sidebar:
   - **Accelerator**: Select **GPU T4 x2** (or **GPU P100**).
   - **Internet**: Toggle **On**.
   - **Input** *(if you created the dataset above)*: Click **+ Add Input** and attach your private **`hey-tolu-clips`** dataset.
3. Click **Run All** at the top of the notebook.
4. Once Step 6 prints `[PASS]`, open the right sidebar **Output (`/kaggle/working`)** section (or click the inline download links printed by Step 6) and download **`hey_tolu.onnx`** and **`hey_tolu.tflite`**.
5. Move `hey_tolu.onnx` to:
   ```text
   C:\KipHero\models\hey_tolu.onnx
   ```

---

## Option B: Google Colab Instructions (`train_hey_tolu_colab.ipynb`)

1. Go to **[https://colab.research.google.com/](https://colab.research.google.com/)** $\rightarrow$ **File $\rightarrow$ Upload notebook** $\rightarrow$ select `C:\KipHero\scripts\wakeword\train_hey_tolu_colab.ipynb`.
2. Click **Runtime $\rightarrow$ Change runtime type** $\rightarrow$ select **T4 GPU** $\rightarrow$ click **Save**.
3. Click **Runtime $\rightarrow$ Run all**.
4. Move the downloaded `hey_tolu.onnx` to `C:\KipHero\models\hey_tolu.onnx`.

---

## Baked-In Fixes in Both Notebooks
1. **Single Settings Cell at the Top (Step 1)**:
   - `MODEL_NAME = "hey_tolu"`, `TARGET_PHRASES = ["hey tolu", "hay tolu", "hey too loo"]`, `CUSTOM_NEGATIVE_PHRASES = ["hey there", "hello", "hey totally", "hey tony", "hey tallulah", "told you", "tolu"]`, `N_SAMPLES = 3000`, `N_SAMPLES_VAL = 1000`, `TRAINING_STEPS = 10000`, `LAYER_SIZE = 32`, `MAX_NEGATIVE_WEIGHT = 1500`, `TARGET_FALSE_POSITIVES_PER_HOUR = 0.2`.
2. **PyTorch 2.6+ `weights_only` Fix**: Sets `os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"` across the notebook and child `train.py` processes.
3. **Training Dependencies**: Installs `torchinfo torchmetrics "speechbrain<1.0" audiomentations torch-audiomentations acoustics mutagen pronouncing datasets deep-phonemizer`.
4. **Modern `piper-sample-generator` Shim**: Downloads `models/en_US-libritts_r-medium.pt` and writes `generate_samples.py` importing `generate_samples` / `generate_samples_onnx` from `piper_sample_generator.__main__` with `model` defaulted to `models/en_US-libritts_r-medium.pt`.
5. **Direct openWakeWord `v0.5.1` Backbone Download**: Downloads `melspectrogram.onnx` and `embedding_model.onnx` directly into `openwakeword/openwakeword/resources/models/` without calling `download_models()` from the working directory.
6. **Idempotent 17GB Feature Download**: Skips downloading `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` if already present.
7. **Single-Session `numpy` ABI Protection (Kaggle Commit Mode)**: Steps 1–2 defer all `torch`/`numpy`/`scipy` imports until Step 3 and pin Kaggle's preinstalled `numpy` version in `/kaggle/working/constraints.txt` (`-c /kaggle/working/constraints.txt` on every `pip install`, with automatic `--no-deps` fallback reporting) so `Save & Run All` never mixes `numpy` versions in memory.
8. **Clear `[PASS]` / `[FAIL]` Checks After Every Stage** and **Exports Both `.onnx` and `.tflite`**.
