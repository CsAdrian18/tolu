"""Local offline text-to-speech using Piper TTS with sentence streaming so Tolu starts speaking immediately."""

from __future__ import annotations

import io
import logging
import os
import queue
import re
import subprocess
import tempfile
import threading
import wave
from typing import Any, Callable, Iterable, List, Optional

from tolu.audio import play_wav_bytes, stop_playback
from tolu.config import ToluConfig

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_into_sentences(text: str) -> List[str]:
    """Split a reply into individual sentences for low-latency streaming TTS."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts if parts else [cleaned]


class PiperTTS:
    """Offline neural text-to-speech powered by Piper TTS with sentence-level streaming."""

    def __init__(
        self,
        config: ToluConfig,
        piper_voice: Optional[Any] = None,
    ) -> None:
        self._config = config
        self._tts_cfg = config.tts
        self._piper_voice = piper_voice
        self._volume = config.audio.volume
        self._abort_event = threading.Event()

    @property
    def volume(self) -> float:
        return self._volume

    def set_volume(self, volume: float) -> float:
        self._volume = max(0.0, min(1.0, float(volume)))
        self._config.audio.volume = self._volume
        return self._volume

    def stop(self) -> None:
        """Immediately stop ongoing TTS synthesis and audio playback."""
        self._abort_event.set()
        stop_playback()

    def preload(self) -> bool:
        """Preload the Piper ONNX voice model into memory at startup."""
        model_path = self._config.resolve_path(self._tts_cfg.model_path)
        config_path = self._config.resolve_path(self._tts_cfg.config_path)
        if self._piper_voice is not None:
            return True
        if not model_path.is_file():
            return False
        try:
            from piper.voice import PiperVoice  # type: ignore[import-untyped]

            self._piper_voice = PiperVoice.load(
                str(model_path),
                config_path=str(config_path) if config_path.is_file() else None,
            )
            return True
        except Exception as exc:
            logger.debug("Piper Python package preload bypassed (%s); will use piper CLI if available.", exc)
            return model_path.is_file()

    def _build_syn_config(self) -> Optional[Any]:
        """Build a `piper.config.SynthesisConfig` for `piper-tts` >= 1.3 (`synthesize_wav`)."""
        try:
            from piper.config import SynthesisConfig  # type: ignore[import-untyped]

            return SynthesisConfig(
                speaker_id=self._tts_cfg.speaker_id,
                length_scale=self._tts_cfg.length_scale,
                noise_scale=self._tts_cfg.noise_scale,
                noise_w_scale=self._tts_cfg.noise_w,
            )
        except Exception:
            return None

    def synthesize(self, text: str) -> bytes:
        """Synthesize spoken text to WAV bytes using Piper (`synthesize_wav` in piper-tts >= 1.3, legacy `synthesize`, or CLI binary)."""
        cleaned = (text or "").strip()
        if not cleaned:
            return b""

        model_path = self._config.resolve_path(self._tts_cfg.model_path)
        config_path = self._config.resolve_path(self._tts_cfg.config_path)

        if self._piper_voice is None and model_path.is_file():
            self.preload()

        if self._piper_voice is not None:
            voice_cfg = getattr(self._piper_voice, "config", None)
            sample_rate = int(getattr(voice_cfg, "sample_rate", 22050) or 22050)

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                # Always initialize WAV header upfront so wave.close() never fails with "# channels not specified"
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sample_rate)

                if hasattr(self._piper_voice, "synthesize_wav"):
                    syn_config = self._build_syn_config()
                    if syn_config is not None:
                        self._piper_voice.synthesize_wav(cleaned, wf, syn_config=syn_config)
                    else:
                        self._piper_voice.synthesize_wav(cleaned, wf)
                else:
                    # Legacy piper-tts API fallback
                    res = self._piper_voice.synthesize(
                        cleaned,
                        wf,
                        speaker_id=self._tts_cfg.speaker_id,
                        length_scale=self._tts_cfg.length_scale,
                        noise_scale=self._tts_cfg.noise_scale,
                        noise_w=self._tts_cfg.noise_w,
                    )
                    # If synthesize returned an iterable of AudioChunk objects instead of writing to wf
                    if res is not None and hasattr(res, "__iter__"):
                        for chunk in res:
                            pcm = getattr(chunk, "audio_int16_bytes", None)
                            if pcm:
                                wf.writeframes(pcm)
            return buf.getvalue()

        fd, temp_wav = tempfile.mkstemp(suffix=".wav", prefix="tolu_piper_")
        os.close(fd)
        try:
            cmd = [
                self._tts_cfg.piper_binary,
                "--model",
                str(model_path),
                "--output_file",
                temp_wav,
                "--length_scale",
                str(self._tts_cfg.length_scale),
                "--noise_scale",
                str(self._tts_cfg.noise_scale),
                "--noise_w",
                str(self._tts_cfg.noise_w),
            ]
            if config_path.is_file():
                cmd.extend(["--config", str(config_path)])

            subprocess.run(
                cmd,
                input=cleaned.encode("utf-8"),
                check=True,
                capture_output=True,
            )
            if os.path.exists(temp_wav):
                with open(temp_wav, "rb") as f:
                    return f.read()
            return b""
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass

    def speak(
        self,
        text: str,
        on_level: Optional[Callable[[float], None]] = None,
    ) -> bytes:
        """Synthesize text with Piper TTS (streaming sentence-by-sentence when enabled) and play aloud."""
        cleaned = (text or "").strip()
        if not cleaned:
            return b""

        sentences = split_into_sentences(cleaned)
        if not self._tts_cfg.stream_sentences or len(sentences) <= 1:
            self._abort_event.clear()
            wav_bytes = self.synthesize(cleaned)
            if wav_bytes and not self._abort_event.is_set():
                play_wav_bytes(
                    wav_bytes,
                    on_level=on_level,
                    output_device=self._config.audio.output_device,
                    volume=self._volume,
                )
            return wav_bytes

        all_wavs = self.speak_stream(sentences, on_level=on_level)
        return all_wavs[0] if all_wavs else b""

    def speak_stream(
        self,
        sentences: Iterable[str],
        on_level: Optional[Callable[[float], None]] = None,
        on_sentence_start: Optional[Callable[[str], None]] = None,
        on_first_audio: Optional[Callable[[], None]] = None,
    ) -> List[bytes]:
        """Stream TTS synthesis and audio playback in parallel:
        Speaks sentence 1 immediately while sentence 2+ are being generated and synthesized.
        """
        self._abort_event.clear()
        audio_queue: "queue.Queue[Optional[tuple[str, bytes]]]" = queue.Queue(maxsize=4)
        synthesized_chunks: List[bytes] = []
        first_audio_fired = False

        def _playback_worker() -> None:
            nonlocal first_audio_fired
            while not self._abort_event.is_set():
                item = audio_queue.get()
                if item is None:
                    break
                sentence_text, wav_bytes = item
                if self._abort_event.is_set() or not wav_bytes:
                    continue
                if not first_audio_fired:
                    first_audio_fired = True
                    if on_first_audio is not None:
                        on_first_audio()
                if on_sentence_start is not None:
                    on_sentence_start(sentence_text)
                play_wav_bytes(
                    wav_bytes,
                    on_level=on_level,
                    output_device=self._config.audio.output_device,
                    volume=self._volume,
                )

        player_thread = threading.Thread(target=_playback_worker, name="tolu-tts-player", daemon=True)
        player_thread.start()

        try:
            for sentence in sentences:
                if self._abort_event.is_set():
                    break
                clean_s = (sentence or "").strip()
                if not clean_s:
                    continue
                wav_bytes = self.synthesize(clean_s)
                if wav_bytes and not self._abort_event.is_set():
                    synthesized_chunks.append(wav_bytes)
                    audio_queue.put((clean_s, wav_bytes))
        finally:
            audio_queue.put(None)
            player_thread.join(timeout=30.0)

        return synthesized_chunks
