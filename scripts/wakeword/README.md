# Training the Custom `"Hey Tolu"` Wake Word (`hey_tolu.onnx`)

This folder contains the **Kaggle** notebook (recommended), **Google Colab** notebook, and optional local microphone recording script for training Tolu's custom **`hey_tolu.onnx`** (+ optional **`hey_tolu.tflite`**) wake-word model.

### Files in `scripts/wakeword/`
- **[`train_hey_tolu_kaggle.ipynb`](train_hey_tolu_kaggle.ipynb)**: Isolated **Python 3.10 (`uv`)** Kaggle notebook that never modifies Kaggle's system Python/NumPy/PyTorch, stores the 17 GB dataset in `/tmp`, runs a fast `<15 min` smoke test first (`SMOKE_TEST = True`), and writes only `hey_tolu.onnx` (+ `hey_tolu.tflite` if exported) and `hey_tolu_training_summary.txt` to `/kaggle/working`.
- **[`train_hey_tolu_colab.ipynb`](train_hey_tolu_colab.ipynb)**: Alternative Google Colab T4 notebook.
- **[`record_samples.py`](record_samples.py)**: Optional helper to record ~20 `.wav` clips of your real voice saying `"hey tolu"` into `data/wake_word/real_positive/` (gitignored).

---

## Kaggle Step-by-Step Instructions (`train_hey_tolu_kaggle.ipynb`)

### 1. Prerequisite: Kaggle Phone Verification
- Confirm your Kaggle account is **phone-verified** at **[https://www.kaggle.com/settings](https://www.kaggle.com/settings)** (Kaggle hides GPU accelerators and disables notebook Internet until phone verification is complete).

### 2. (Optional) Upload ~20 Real Clips of Your Voice as a Private Dataset
*(Skip this if you want 100% synthetic training — Step 4 skips cleanly if not attached.)*
1. Record ~20 clips locally:
   ```powershell
   cd C:\KipHero
   .\.venv\Scripts\python.exe scripts\wakeword\record_samples.py --positive-count 20
   ```
2. Go to **[https://www.kaggle.com/datasets](https://www.kaggle.com/datasets)** -> **+ New Dataset**, title it **`hey-tolu-clips`**, upload the `.wav` files from `C:\KipHero\data\wake_word\real_positive\`, keep it **Private**, and click **Create**.

### 3. Import Notebook & Configure Kaggle Settings
1. Go to **[https://www.kaggle.com/code](https://www.kaggle.com/code)** -> **+ New Notebook** -> **File -> Import Notebook** and select `C:\KipHero\scripts\wakeword\train_hey_tolu_kaggle.ipynb`.
2. Open the right-hand **Notebook Options / Settings** sidebar and set:
   - **Accelerator**: **GPU T4 x2** *(or GPU P100)*
   - **Internet**: **ON**
   - **Input** *(optional)*: Click **+ Add Input** and attach your private **`hey-tolu-clips`** dataset (`/kaggle/input/hey-tolu-clips`).

### 4. Run Smoke Test First (`SMOKE_TEST = True`, <15 min)
1. Leave `SMOKE_TEST = True` at the top of **Step 1** (`N_SAMPLES = 100`, `TRAINING_STEPS = 200`).
2. Click **Run All** interactively.
3. Confirm Steps 1–6 each print **`[PASS]`** and Step 6 confirms `/kaggle/working/hey_tolu.onnx` loads cleanly in `openwakeword.Model()`.

### 5. Run Full Production Training (`SMOKE_TEST = False` + Save & Run All Commit)
1. Edit **Step 1** and change:
   ```python
   SMOKE_TEST = False
   ```
   *(Switches to `N_SAMPLES = 3000`, `N_SAMPLES_VAL = 1000`, `TRAINING_STEPS = 10000`.)*
2. Click **Save Version** (top right) -> select **Save & Run All (Commit)** -> click **Save**.
3. When the background commit finishes, open the version's **Output (`/kaggle/working`)** tab and download **`hey_tolu.onnx`** (and `hey_tolu.tflite` if needed).
4. Copy `hey_tolu.onnx` to:
   ```text
   C:\KipHero\models\hey_tolu.onnx
   ```
   *(For Raspberry Pi / ZimaBoard deployment, copy `hey_tolu.onnx` into `<tolu-repo>/models/hey_tolu.onnx`.)*

---

## Architecture & Reliability Guarantees
- **Strict Python 3.10 Isolation (`/tmp/oww-venv`)**: Installs standalone `uv` into `/tmp/bin` and creates an isolated Python 3.10 venv with `numpy==1.26.4` (`<2`), `scipy==1.11.4`, `torch==2.2.2+cu121`, `torchaudio==2.2.2+cu121`, `speechbrain==0.5.14`, `audiomentations==0.33.0`, `torch-audiomentations==0.11.0`, `mutagen==1.47.0`, `torchinfo==1.8.0`, `torchmetrics==1.2.0`, `onnx==1.16.1`, and `onnxruntime-gpu==1.18.1`. Kaggle's host Python 3.13 / PyTorch 2.11 / NumPy 2.x is never touched.
- **Fast Pre-Flight Checks (Cell 1)**: Uses only Python stdlib (`nvidia-smi` + `curl` + `shutil.disk_usage`) with zero `torch`/`numpy` imports and plain-English fix hints.
- **Zero Namespace Clash & `/kaggle/working` Quota Safety**: Clones repos into `/tmp/oww_src/`, runs subprocesses from `/tmp` (never inside a folder named `openwakeword`), and stores the 17.3 GB ACAV100M dataset + generated clips in `/tmp` so `/kaggle/working` stays under `<5 MB` (well below Kaggle's ~20 GB Output limit).
- **Upstream Training Fixes**: Downloads `melspectrogram.onnx`, `embedding_model.onnx`, and `silero_vad.onnx` from the official `openWakeWord` `v0.5.1` release, shims modern `piper-sample-generator` (`en_US-libritts_r-medium.pt`), sets `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`, guards legacy `onnx_tf` at the end of `train.py`, and isolates optional `onnx2tf` TFLite conversion in `/tmp/tflite-venv`.

---

## Sources Checked
1. **openWakeWord Official Automated Training Notebook & Source (`dscripka/openWakeWord`)**:
   - `notebooks/automatic_model_training.ipynb` & `openwakeword/train.py`, `openwakeword/data.py`, `openwakeword/utils.py`, `openwakeword/__init__.py` — https://github.com/dscripka/openWakeWord/blob/main/notebooks/automatic_model_training.ipynb
   - Official `v0.5.1` backbone model release (`melspectrogram.onnx`, `embedding_model.onnx`, `silero_vad.onnx`) — https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1
   - Community training compatibility issues & PRs (`torchaudio.info` / `torchcodec` removals, Python 3.12+ / NumPy 2.x drift, `onnx_tf` deprecation, PR `#326`, PR `#359`) — https://github.com/dscripka/openWakeWord/pulls and https://github.com/dscripka/openWakeWord/issues
2. **Piper Sample Generator (`rhasspy/piper-sample-generator`)**:
   - Package layout (`piper_sample_generator/__main__.py`), `generate_samples` / `generate_samples_onnx` API (`model` parameter), and `piper-tts` transition — https://github.com/rhasspy/piper-sample-generator
   - Multi-speaker LibriTTS-R PyTorch generator release (`v2.0.0`, `en_US-libritts_r-medium.pt`) — https://github.com/rhasspy/piper-sample-generator/releases/tag/v2.0.0
3. **openWakeWord Training & Validation Feature Datasets (Hugging Face)**:
   - `openwakeword_features_ACAV100M_2000_hrs_16bit.npy` & `validation_set_features.npy` — https://huggingface.co/datasets/davidscripka/openwakeword_features
   - `MIT_environmental_impulse_responses` — https://huggingface.co/datasets/davidscripka/MIT_environmental_impulse_responses
4. **Kaggle Notebook Environment & Storage Documentation**:
   - Kaggle Notebooks documentation (`/kaggle/working` ~20 GB persistent Output limit vs `/tmp` ephemeral scratch storage, Save & Run All fresh container commit execution, GPU & Internet phone verification) — https://www.kaggle.com/docs/notebooks and https://github.com/Kaggle/docker-python
