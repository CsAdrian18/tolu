#!/usr/bin/env python3
"""Train or verify a custom 'Hey Tolu' wake word model for openWakeWord using Piper synthetic data.

Modes:
1. `--generate-piper-samples <COUNT>`: Synthesizes `<COUNT>` diverse 16kHz WAV variations of "hey tolu"
   using local Piper TTS (varying speaking rate `length_scale` and prosody noise `noise_scale`/`noise_w`)
   into `data/wake_word/positive/` for openWakeWord synthetic training.
2. `--generate-config <YAML_PATH>`: Generates a complete openWakeWord synthetic training configuration YAML
   (`models/hey_tolu_training.yaml`) for training `models/hey_tolu.onnx`.
3. `--train-verifier`: Trains an openWakeWord verifier model from `data/wake_word/positive/*.wav` and
   `data/wake_word/negative/*.wav`.
4. `--test-wav <WAV_PATH>`: Tests `WakeWordDetector` against a 16kHz mono WAV file.
"""

from __future__ import annotations

import argparse
import glob
import io
import struct
import sys
import wave
from pathlib import Path
from typing import List

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tolu.config import load_config
from tolu.tts import PiperTTS
from tolu.wake_word import WakeWordDetector


def _resample_to_16khz_mono(wav_bytes: bytes) -> bytes:
    """Ensure WAV bytes are 16kHz 16-bit mono PCM for openWakeWord training."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sw != 2 or n_frames == 0:
        return wav_bytes

    total_samples = len(raw) // 2
    samples = list(struct.unpack(f"<{total_samples}h", raw[: total_samples * 2]))
    if ch > 1:
        samples = samples[0::ch]

    if sr != 16000 and len(samples) > 1:
        ratio = 16000.0 / float(sr)
        out_len = max(1, int(len(samples) * ratio))
        resampled: List[int] = []
        for i in range(out_len):
            src_idx = min(len(samples) - 1, int(i / ratio))
            resampled.append(samples[src_idx])
        samples = resampled

    out = io.BytesIO()
    with wave.open(out, "wb") as wf_out:
        wf_out.setnchannels(1)
        wf_out.setsampwidth(2)
        wf_out.setframerate(16000)
        wf_out.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return out.getvalue()


def generate_piper_synthetic_samples(
    output_dir: Path,
    count: int = 20,
    config_path: Path = Path("config.yaml"),
) -> List[Path]:
    """Use Piper TTS with varied prosody/cadence parameters to synthesize 16kHz 'hey tolu' WAV samples."""
    cfg = load_config(config_path)
    tts = PiperTTS(cfg)
    output_dir.mkdir(parents=True, exist_ok=True)

    phrases = [
        "Hey Tolu",
        "hey tolu.",
        "Hey, Tolu!",
        "hey Tolu?",
    ]
    length_scales = [0.82, 0.90, 0.95, 1.02, 1.12]
    noise_scales = [0.50, 0.667, 0.80, 0.90]

    created: List[Path] = []
    for idx in range(max(1, count)):
        phrase = phrases[idx % len(phrases)]
        cfg.tts.length_scale = length_scales[idx % len(length_scales)]
        cfg.tts.noise_scale = noise_scales[idx % len(noise_scales)]
        wav_bytes = tts.synthesize(phrase)
        if not wav_bytes:
            continue
        wav_16k = _resample_to_16khz_mono(wav_bytes)
        out_file = output_dir / f"hey_tolu_synth_{idx + 1:04d}.wav"
        out_file.write_bytes(wav_16k)
        created.append(out_file)

    return created


def generate_training_yaml(output_path: Path, target_phrase: str = "hey Tolu") -> Path:
    """Write a complete openWakeWord synthetic-data model training configuration YAML."""
    training_cfg = {
        "model_name": "hey_tolu",
        "target_phrase": [target_phrase, "hey tolu", "hay tolu"],
        "custom_negative_phrases": [
            "hey there",
            "hello",
            "hey totally",
            "hey tony",
            "hey tallulah",
            "told you",
        ],
        "n_samples": 10000,
        "n_samples_val": 2000,
        "tts_batch_size": 50,
        "augmentation_batch_size": 16,
        "piper_sample_generator_path": "./piper-sample-generator",
        "output_dir": "./models/hey_tolu_training",
        "rir_paths": ["./data/mit_rirs"],
        "background_paths": ["./data/audioset_16k", "./data/fma"],
        "background_paths_duplication_rate": [1, 1],
        "false_positive_validation_data_path": "./data/validation_set_features.npy",
        "augmentation_rounds": 1,
        "feature_data_files": {
            "ACAV100M_sample": "./data/openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
        },
        "batch_n_per_class": {
            "ACAV100M_sample": 1024,
            "adversarial_negative": 50,
            "positive": 50,
        },
        "model_type": "dnn",
        "layer_size": 32,
        "steps": 50000,
        "max_negative_weight": 1500,
        "target_false_positives_per_hour": 0.2,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(training_cfg, f, sort_keys=False)
    return output_path


def train_custom_verifier(
    positive_dir: Path,
    negative_dir: Path,
    output_model_path: Path,
    base_model: str = "hey_jarvis",
) -> Path:
    """Train a custom openWakeWord speaker/phrase verifier from positive & negative 16kHz WAV clips."""
    pos_wavs: List[str] = sorted(glob.glob(str(positive_dir / "*.wav")))
    neg_wavs: List[str] = sorted(glob.glob(str(negative_dir / "*.wav")))

    if len(pos_wavs) < 3 or len(neg_wavs) < 3:
        raise ValueError(
            f"Need at least 3 positive WAVs in {positive_dir} (found {len(pos_wavs)}) "
            f"and 3 negative WAVs in {negative_dir} (found {len(neg_wavs)})."
        )

    try:
        import openwakeword  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError("openwakeword is required: pip install openwakeword scikit-learn scipy") from exc

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    openwakeword.train_custom_verifier(
        positive_reference_clips=pos_wavs,
        negative_reference_clips=neg_wavs,
        output_path=str(output_model_path),
        model_name=base_model,
    )
    return output_model_path


def test_wav_file(wav_path: Path, config_path: Path) -> tuple[bool, float]:
    """Run WakeWordDetector over a 16kHz mono 16-bit WAV file and report detection status & peak score."""
    cfg = load_config(config_path)
    detector = WakeWordDetector(cfg)

    with wave.open(str(wav_path), "rb") as wf:
        if wf.getframerate() != 16000 or wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"{wav_path} must be 16kHz, mono, 16-bit PCM WAV "
                f"(got {wf.getframerate()}Hz, {wf.getnchannels()}ch, {wf.getsampwidth()*8}-bit)."
            )
        frame_bytes = cfg.audio.frame_samples * 2
        peak_score = 0.0
        triggered_any = False

        while True:
            chunk = wf.readframes(cfg.audio.frame_samples)
            if not chunk or len(chunk) < frame_bytes:
                break
            triggered, score = detector.process_frame(chunk)
            peak_score = max(peak_score, score)
            if triggered:
                triggered_any = True

    return triggered_any, peak_score


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and verify the 'Hey Tolu' openWakeWord model")
    parser.add_argument(
        "--generate-piper-samples",
        type=int,
        metavar="COUNT",
        help="Synthesize COUNT 16kHz 'hey tolu' WAV samples using local Piper TTS into --positive-dir",
    )
    parser.add_argument(
        "--generate-config",
        metavar="YAML_PATH",
        help="Generate openWakeWord synthetic training YAML config (e.g. models/hey_tolu_training.yaml)",
    )
    parser.add_argument(
        "--phrase",
        default="hey Tolu",
        help="Target wake word phrase (default: 'hey Tolu')",
    )
    parser.add_argument(
        "--train-verifier",
        action="store_true",
        help="Train a custom openWakeWord verifier from positive/negative WAV folders",
    )
    parser.add_argument(
        "--positive-dir",
        default="data/wake_word/positive",
        help="Directory of 16kHz WAV recordings saying 'hey Tolu'",
    )
    parser.add_argument(
        "--negative-dir",
        default="data/wake_word/negative",
        help="Directory of 16kHz WAV recordings of background speech/noise",
    )
    parser.add_argument(
        "--output",
        default="models/hey_tolu_verifier.pkl",
        help="Output path for trained verifier model",
    )
    parser.add_argument(
        "--test-wav",
        metavar="WAV_PATH",
        help="Test current wake word configuration against a 16kHz mono WAV file",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to Tolu config.yaml (default: config.yaml)",
    )

    args = parser.parse_args()

    if args.generate_piper_samples:
        files = generate_piper_synthetic_samples(
            output_dir=Path(args.positive_dir),
            count=args.generate_piper_samples,
            config_path=Path(args.config),
        )
        print(f"Synthesized {len(files)} Piper 'hey tolu' WAV samples in {args.positive_dir}")
        return

    if args.generate_config:
        out = generate_training_yaml(Path(args.generate_config), target_phrase=args.phrase)
        print(f"Generated openWakeWord training config at: {out}")
        print(
            "Next steps to train the full ONNX model via Piper synthetic samples:\n"
            "  1. Clone openWakeWord & piper-sample-generator:\n"
            "       git clone https://github.com/dscripka/openWakeWord\n"
            "       git clone https://github.com/rhasspy/piper-sample-generator\n"
            f"  2. Generate synthetic clips: python openWakeWord/openwakeword/train.py --training_config {out} --generate_clips\n"
            f"  3. Augment clips:            python openWakeWord/openwakeword/train.py --training_config {out} --augment_clips\n"
            f"  4. Train ONNX model:         python openWakeWord/openwakeword/train.py --training_config {out} --train_model\n"
            "  5. Copy models/hey_tolu_training/hey_tolu.onnx to models/hey_tolu.onnx"
        )
        return

    if args.train_verifier:
        out = train_custom_verifier(
            positive_dir=Path(args.positive_dir),
            negative_dir=Path(args.negative_dir),
            output_model_path=Path(args.output),
        )
        print(f"Trained custom 'hey Tolu' verifier model at: {out}")
        return

    if args.test_wav:
        triggered, peak = test_wav_file(Path(args.test_wav), Path(args.config))
        print(f"WAV: {args.test_wav} | Triggered: {triggered} | Peak score: {peak:.4f}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
