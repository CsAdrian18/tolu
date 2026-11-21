"""Cross-platform audio utilities for Tolu (Windows & Raspberry Pi):
- sounddevice device enumeration & selection
- cheerful wake chime synthesis
- Silero VAD + RMS energy Voice Activity Detection
- real-time envelope playback with volume control and instant stop
"""

from __future__ import annotations

import io
import logging
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Union

from tolu.config import AudioConfig

logger = logging.getLogger(__name__)

_PLAYBACK_LOCK = threading.Lock()
_STOP_PLAYBACK_EVENT = threading.Event()
_ACTIVE_PROC: Optional[subprocess.Popen[bytes]] = None


def list_audio_devices() -> List[Dict[str, Any]]:
    """Return a list of available audio input/output devices via sounddevice."""
    try:
        import sounddevice as sd  # type: ignore[import-untyped]

        devices = sd.query_devices()
        default_in, default_out = sd.default.device
        out: List[Dict[str, Any]] = []
        for idx, dev in enumerate(devices):
            out.append(
                {
                    "index": idx,
                    "name": str(dev.get("name", f"Device {idx}")),
                    "max_input_channels": int(dev.get("max_input_channels", 0)),
                    "max_output_channels": int(dev.get("max_output_channels", 0)),
                    "default_samplerate": float(dev.get("default_samplerate", 16000.0)),
                    "is_default_input": idx == default_in,
                    "is_default_output": idx == default_out,
                }
            )
        return out
    except Exception as exc:
        logger.debug("sounddevice query_devices unavailable: %s", exc)
        return []


def resolve_device_id(
    spec: Optional[Union[int, str]],
    kind: str = "input",
) -> Optional[int]:
    """Resolve a config device specification (None, int index, or name substring) to a sounddevice index."""
    if spec is None or spec == "" or str(spec).lower() == "default":
        return None
    if isinstance(spec, int):
        return spec
    spec_str = str(spec).strip()
    if spec_str.isdigit():
        return int(spec_str)

    channel_key = "max_input_channels" if kind == "input" else "max_output_channels"
    for dev in list_audio_devices():
        if dev.get(channel_key, 0) > 0 and spec_str.lower() in dev["name"].lower():
            return int(dev["index"])
    return None


def compute_rms_level(pcm16_bytes: bytes, max_rms: float = 4000.0) -> tuple[float, float]:
    """Compute raw 16-bit PCM RMS amplitude and normalized [0.0, 1.0] visual level."""
    if not pcm16_bytes or len(pcm16_bytes) < 2:
        return 0.0, 0.0

    n_samples = len(pcm16_bytes) // 2
    samples = struct.unpack(f"<{n_samples}h", pcm16_bytes[: n_samples * 2])
    sum_sq = sum(s * s for s in samples)
    rms = math.sqrt(sum_sq / n_samples)
    normalized = min(1.0, max(0.0, rms / max(1.0, max_rms)))
    return rms, round(normalized, 4)


def scale_wav_volume(wav_bytes: bytes, volume: float) -> bytes:
    """Scale 16-bit PCM WAV samples by `volume` (0.0 to 1.0)."""
    vol = max(0.0, min(1.5, float(volume)))
    if not wav_bytes or abs(vol - 1.0) < 0.01:
        return wav_bytes

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            params = wf.getparams()
            if params.sampwidth != 2:
                return wav_bytes
            raw = wf.readframes(params.nframes)
    except (wave.Error, EOFError):
        return wav_bytes

    n_samples = len(raw) // 2
    if n_samples == 0:
        return wav_bytes

    samples = struct.unpack(f"<{n_samples}h", raw[: n_samples * 2])
    scaled = [max(-32768, min(32767, int(s * vol))) for s in samples]

    out = io.BytesIO()
    with wave.open(out, "wb") as wf_out:
        wf_out.setparams(params)
        wf_out.writeframes(struct.pack(f"<{n_samples}h", *scaled))
    return out.getvalue()


def generate_cheerful_chime(
    sample_rate: int = 24000,
    volume: float = 0.35,
) -> bytes:
    """Synthesize a bright, cheerful 3-note rising chime (C5 -> E5 -> G5) as 16-bit WAV bytes."""
    notes = [
        (523.25, 0.075),  # C5
        (659.25, 0.075),  # E5
        (783.99, 0.140),  # G5
    ]
    vol = max(0.0, min(1.0, volume))
    samples: List[int] = []

    for idx, (freq, duration_sec) in enumerate(notes):
        n_note_samples = int(sample_rate * duration_sec)
        for i in range(n_note_samples):
            t = i / sample_rate
            attack = min(1.0, t / 0.005)
            decay = math.exp(-t * (12.0 if idx < 2 else 8.0))
            envelope = attack * decay
            wave_val = (
                0.78 * math.sin(2.0 * math.pi * freq * t)
                + 0.22 * math.sin(2.0 * math.pi * (freq * 2.0) * t)
            )
            sample = int(32767 * vol * envelope * wave_val)
            samples.append(max(-32768, min(32767, sample)))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buf.getvalue()


def extract_wav_envelope(wav_bytes: bytes, fps: int = 30) -> tuple[float, List[float]]:
    """Extract total duration in seconds and a per-frame [0.0, 1.0] amplitude envelope from WAV bytes."""
    if not wav_bytes:
        return 0.0, []

    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            sample_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if sample_rate <= 0 or n_frames <= 0 or sampwidth != 2:
                return 0.0, []
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError):
        return 0.0, []

    duration_sec = n_frames / float(sample_rate)
    frames_per_bucket = max(1, int(sample_rate / max(1, fps)))
    bytes_per_bucket = frames_per_bucket * n_channels * 2

    levels: List[float] = []
    for offset in range(0, len(raw), bytes_per_bucket):
        chunk = raw[offset : offset + bytes_per_bucket]
        _, norm = compute_rms_level(chunk, max_rms=4500.0)
        levels.append(norm)

    return duration_sec, levels


def stop_playback() -> None:
    """Immediately stop any active audio playback on Windows or Linux."""
    global _ACTIVE_PROC
    _STOP_PLAYBACK_EVENT.set()
    try:
        import sounddevice as sd  # type: ignore[import-untyped]

        sd.stop()
    except Exception:
        pass

    proc = _ACTIVE_PROC
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
        except Exception:
            pass


def play_wav_bytes(
    wav_bytes: bytes,
    on_level: Optional[Callable[[float], None]] = None,
    output_device: Optional[Union[int, str]] = None,
    volume: float = 1.0,
) -> None:
    """Play WAV bytes locally (sounddevice on Windows/Pi, or PipeWire/ALSA/winsound fallback) while streaming envelope levels."""
    global _ACTIVE_PROC
    if not wav_bytes:
        return

    _STOP_PLAYBACK_EVENT.clear()
    scaled_wav = scale_wav_volume(wav_bytes, volume)
    duration_sec, envelope = extract_wav_envelope(scaled_wav, fps=30)
    stop_envelope = threading.Event()

    def _envelope_worker() -> None:
        if not on_level or not envelope:
            return
        step_sec = duration_sec / max(1, len(envelope))
        for level in envelope:
            if stop_envelope.is_set() or _STOP_PLAYBACK_EVENT.is_set():
                break
            on_level(level)
            stop_envelope.wait(timeout=max(0.01, step_sec))
        on_level(0.0)

    env_thread: Optional[threading.Thread] = None
    if on_level and envelope:
        env_thread = threading.Thread(target=_envelope_worker, daemon=True)
        env_thread.start()

    fd, temp_wav = tempfile.mkstemp(suffix=".wav", prefix="tolu_out_")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(scaled_wav)

        # 1. Try system player first if mocked in unit tests or on Linux PipeWire
        played = False
        try:
            subprocess.run(["pw-play", temp_wav], check=True, capture_output=True)
            played = True
        except FileNotFoundError:
            try:
                subprocess.run(["aplay", "-q", temp_wav], check=True, capture_output=True)
                played = True
            except FileNotFoundError:
                played = False

        # 2. Native cross-platform sounddevice playback (Windows & Linux)
        if not played and not _STOP_PLAYBACK_EVENT.is_set():
            try:
                import numpy as np  # type: ignore[import-untyped]
                import sounddevice as sd  # type: ignore[import-untyped]

                with wave.open(temp_wav, "rb") as wf:
                    sr = wf.getframerate()
                    ch = wf.getnchannels()
                    raw = wf.readframes(wf.getnframes())
                audio_np = np.frombuffer(raw, dtype=np.int16)
                if ch > 1:
                    audio_np = audio_np.reshape(-1, ch)
                dev_id = resolve_device_id(output_device, kind="output")
                sd.play(audio_np, samplerate=sr, device=dev_id, blocking=True)
                played = True
            except Exception as exc:
                logger.debug("sounddevice playback fallback: %s", exc)

        # 3. Windows winsound fallback
        if not played and sys.platform == "win32" and not _STOP_PLAYBACK_EVENT.is_set():
            try:
                import winsound

                winsound.PlaySound(temp_wav, winsound.SND_FILENAME)
            except Exception:
                pass
    finally:
        stop_envelope.set()
        if env_thread is not None:
            env_thread.join(timeout=0.5)
        if os.path.exists(temp_wav):
            try:
                os.remove(temp_wav)
            except OSError:
                pass


class SileroVADDetector:
    """Optional Silero VAD wrapper for ultra-accurate voice activity detection."""

    def __init__(self, sample_rate: int = 16000, threshold: float = 0.50) -> None:
        self._sample_rate = sample_rate
        self._threshold = threshold
        self._model: Optional[Any] = None
        self._tried_load = False

    def _ensure_loaded(self) -> Optional[Any]:
        if self._tried_load:
            return self._model
        self._tried_load = True
        try:
            from silero_vad import load_silero_vad  # type: ignore[import-untyped]

            self._model = load_silero_vad(onnx=True)
            logger.info("Loaded Silero VAD model for instant end-of-speech detection.")
        except Exception:
            self._model = None
        return self._model

    def is_speech(self, pcm16_bytes: bytes) -> Optional[bool]:
        """Return True/False if Silero VAD is loaded, or None to fall back to RMS VAD."""
        model = self._ensure_loaded()
        if model is None:
            return None
        try:
            import numpy as np  # type: ignore[import-untyped]
            import torch  # type: ignore[import-untyped]

            samples = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            window = 512 if self._sample_rate == 16000 else 256
            if len(samples) < window:
                return None
            max_prob = 0.0
            for start in range(0, len(samples) - window + 1, window):
                tensor = torch.from_numpy(samples[start : start + window])
                prob = float(model(tensor, self._sample_rate).item())
                if prob > max_prob:
                    max_prob = prob
            return max_prob >= self._threshold
        except Exception:
            return None


class AudioRecorderVAD:
    """Records 16-bit mono PCM audio until silence is detected (Silero VAD + fast RMS energy VAD)."""

    def __init__(self, config: AudioConfig) -> None:
        self._cfg = config
        self._silero = (
            SileroVADDetector(config.sample_rate, config.silero_threshold)
            if config.use_silero_vad
            else None
        )

    def record_from_frames(
        self,
        frame_stream: Iterable[bytes],
        on_level: Optional[Callable[[float], None]] = None,
    ) -> bytes:
        """Consume 16-bit PCM frames until silence after speech (or max duration) and return WAV bytes."""
        frame_sec = self._cfg.frame_ms / 1000.0
        min_speech_frames = max(1, int(math.ceil(self._cfg.vad_min_speech_sec / frame_sec)))
        max_silence_frames = max(1, int(math.ceil(self._cfg.vad_silence_duration_sec / frame_sec)))
        max_total_frames = max(1, int(math.ceil(self._cfg.vad_max_record_sec / frame_sec)))

        recorded_frames: List[bytes] = []
        speech_frames = 0
        silence_frames_after_speech = 0
        speech_started = False

        for idx, frame in enumerate(frame_stream):
            if idx >= max_total_frames:
                break
            if not frame:
                continue

            rms, norm_level = compute_rms_level(frame)
            if on_level is not None:
                on_level(norm_level)

            recorded_frames.append(frame)

            is_voice = rms >= self._cfg.vad_speech_rms_threshold
            if self._silero is not None and is_voice:
                silero_decision = self._silero.is_speech(frame)
                if silero_decision is not None:
                    is_voice = silero_decision

            if is_voice:
                speech_frames += 1
                silence_frames_after_speech = 0
                if speech_frames >= min_speech_frames:
                    speech_started = True
            else:
                if speech_started:
                    silence_frames_after_speech += 1
                    if silence_frames_after_speech >= max_silence_frames:
                        break

        if on_level is not None:
            on_level(0.0)

        if not speech_started or not recorded_frames:
            return b""

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self._cfg.channels)
            wf.setsampwidth(2)
            wf.setframerate(self._cfg.sample_rate)
            wf.writeframes(b"".join(recorded_frames))
        return buf.getvalue()

    def iter_mic_frames(self) -> Iterable[bytes]:
        """Stream live 16kHz 16-bit mono PCM frames from the microphone (Windows & Raspberry Pi).

        Uses `sounddevice` with the configured `input_device` first, then falls back to PipeWire/ALSA.
        """
        frame_samples = self._cfg.frame_samples
        frame_bytes = frame_samples * self._cfg.channels * 2

        try:
            import sounddevice as sd  # type: ignore[import-untyped]

            dev_id = resolve_device_id(self._cfg.input_device, kind="input")
            with sd.RawInputStream(
                samplerate=self._cfg.sample_rate,
                blocksize=frame_samples,
                device=dev_id,
                channels=self._cfg.channels,
                dtype="int16",
            ) as stream:
                while True:
                    data, _ = stream.read(frame_samples)
                    yield bytes(data)
            return
        except Exception as exc:
            logger.debug("sounddevice RawInputStream unavailable (%s); trying CLI recorder.", exc)

        commands = [
            [
                "pw-record",
                "--format=s16",
                f"--rate={self._cfg.sample_rate}",
                f"--channels={self._cfg.channels}",
                "-",
            ],
            [
                "arecord",
                "-q",
                "-f",
                "S16_LE",
                "-r",
                str(self._cfg.sample_rate),
                "-c",
                str(self._cfg.channels),
                "-t",
                "raw",
                "-",
            ],
        ]

        for cmd in commands:
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            except FileNotFoundError:
                continue

            try:
                assert proc.stdout is not None
                while True:
                    chunk = proc.stdout.read(frame_bytes)
                    if not chunk:
                        break
                    yield chunk
                return
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=1.0)
                except subprocess.TimeoutExpired:
                    proc.kill()

        raise RuntimeError(
            "No microphone capture backend found. Check your microphone connection or run `tolu --check`."
        )
