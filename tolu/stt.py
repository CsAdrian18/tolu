"""Local offline speech-to-text using faster-whisper with name mis-hear normalization and Silero VAD."""

from __future__ import annotations

import logging
import os
import re
import tempfile
from typing import Any, List, Optional

from tolu.config import STTConfig

logger = logging.getLogger(__name__)

DEFAULT_NAME_ALIASES = ["Tolu", "Tulu", "Cholu", "Toolu", "Tolo"]


def normalize_name_aliases(
    text: str,
    aliases: Optional[List[str]] = None,
    canonical_name: str = "Tolu",
) -> str:
    """Replace common phonetic mis-hears ('Tulu', 'Cholu', 'Toolu', 'Tolo') with 'Tolu'."""
    if not text:
        return ""
    words = aliases or DEFAULT_NAME_ALIASES
    non_canonical = [w for w in words if w.lower() != canonical_name.lower()]
    if not non_canonical:
        return text.strip()

    pattern = r"\b(?:" + "|".join(re.escape(w) for w in non_canonical) + r")\b"
    normalized = re.sub(pattern, canonical_name, text, flags=re.IGNORECASE)
    return normalized.strip()


class FasterWhisperSTT:
    """Offline speech-to-text powered by faster-whisper (tiny/base int8) with Silero VAD filtering."""

    def __init__(self, config: STTConfig, model: Optional[Any] = None) -> None:
        self._cfg = config
        self._model = model

    def preload(self) -> bool:
        """Preload the faster-whisper model at startup so the first voice command has zero cold-start latency."""
        try:
            self._ensure_model()
            return True
        except Exception as exc:
            logger.warning("Could not preload faster-whisper model (%s): %s", self._cfg.model_size, exc)
            return False

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        try:
            from faster_whisper import WhisperModel  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Run `pip install faster-whisper`."
            ) from exc

        self._model = WhisperModel(
            self._cfg.model_size,
            device=self._cfg.device,
            compute_type=self._cfg.compute_type,
        )
        return self._model

    def transcribe(self, wav_bytes: bytes) -> str:
        """Transcribe 16-bit WAV audio bytes into text locally and normalize Tolu name mis-hears."""
        if not wav_bytes:
            return ""

        model = self._ensure_model()

        fd, temp_wav = tempfile.mkstemp(suffix=".wav", prefix="tolu_stt_")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(wav_bytes)

            segments, _info = model.transcribe(
                temp_wav,
                language=self._cfg.language or None,
                beam_size=self._cfg.beam_size,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 400},
            )
            text_parts = [seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()]
            raw_transcript = " ".join(text_parts).strip()
            return normalize_name_aliases(raw_transcript, self._cfg.name_aliases)
        finally:
            if os.path.exists(temp_wav):
                try:
                    os.remove(temp_wav)
                except OSError:
                    pass
