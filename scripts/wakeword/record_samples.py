#!/usr/bin/env python3
"""Optional local microphone recorder for custom 'hey tolu' wake-word training.

Records ~20 real 2.0-second clips of you saying 'hey tolu' into `data/wake_word/real_positive/`
so you can upload them into Step 4 of `scripts/wakeword/train_hey_tolu_colab.ipynb`.
All recordings in `data/` are excluded from git via `.gitignore`.
"""

from __future__ import annotations

import argparse
import sys
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from tolu.audio import compute_rms_level, resolve_device_id
from tolu.config import load_config

SAMPLE_RATE = 16000
CLIP_DURATION_SEC = 2.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_DURATION_SEC)


def _save_pcm16_wav(path: Path, samples_i16: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples_i16.astype(np.int16).tobytes())


def record_positive_clips(
    output_dir: Path,
    num_clips: int = 20,
    device_id: int | None = None,
) -> int:
    """Prompt the user to say 'hey tolu' `num_clips` times and save 2-second 16kHz WAVs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("real_hey_tolu_*.wav"))
    start_idx = len(existing) + 1

    print("=" * 72)
    print(f"  RECORDING {num_clips} REAL 'HEY TOLU' CLIPS (2.0s each @ 16kHz)")
    print("  Tip: Vary your distance, tone, and cadence slightly across clips.")
    print("  Press ENTER before each clip (or type 'q' + ENTER to finish early).")
    print("=" * 72)

    recorded = 0
    for i in range(num_clips):
        clip_num = start_idx + i
        try:
            ans = input(f"\n[Clip {i + 1}/{num_clips}] Press ENTER, then say 'Hey Tolu' (or 'q' to finish): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nStopping recording.")
            break
        if ans.lower() == "q":
            break

        print("  Recording NOW (2.0s) — say 'Hey Tolu'...")
        audio = sd.rec(
            CLIP_SAMPLES,
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            device=device_id,
        )
        sd.wait()
        flat = audio.flatten()
        rms, _ = compute_rms_level(flat.tobytes())
        out_path = output_dir / f"real_hey_tolu_{clip_num:04d}.wav"
        _save_pcm16_wav(out_path, flat)
        recorded += 1
        print(f"  Saved {out_path.name} (RMS volume: {rms:.0f})")

    print(f"\nSaved {recorded} clips in: {output_dir}")
    return recorded


def main() -> None:
    parser = argparse.ArgumentParser(description="Record ~20 real 'hey tolu' clips for Google Colab training")
    parser.add_argument("--positive-count", type=int, default=20, help="Number of 'hey tolu' clips to record (default: 20)")
    parser.add_argument("--positive-only", action="store_true", help="Record positive clips only (default behavior)")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    dev_id = resolve_device_id(cfg.audio.input_device, kind="input")
    pos_dir = cfg.resolve_path("data/wake_word/real_positive")
    record_positive_clips(pos_dir, num_clips=args.positive_count, device_id=dev_id)


if __name__ == "__main__":
    main()
