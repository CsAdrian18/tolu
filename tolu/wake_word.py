"""Wake word detection for 'hey Tolu' using openWakeWord with startup diagnostics and adjustable detection threshold."""

from __future__ import annotations

import logging
import struct
import time
from typing import Any, Callable, Dict, Optional

from tolu.config import ToluConfig

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """Detects 'hey Tolu' using openWakeWord.

    Automatically uses the custom trained model (`models/hey_tolu.onnx`) when present,
    or falls back to the configured built-in openWakeWord placeholder model (`hey_jarvis`)
    and logs a clear notice at startup explaining which wake word is active.
    """

    def __init__(
        self,
        config: ToluConfig,
        oww_model: Optional[Any] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._config = config
        self._ww_cfg = config.wake_word
        self._clock = clock
        self._sensitivity = self._ww_cfg.sensitivity
        self._explicit_threshold: Optional[float] = self._ww_cfg.detection_threshold
        self._last_trigger_time: float = -999.0

        self._custom_path = config.resolve_path(self._ww_cfg.custom_model_path)
        self._using_custom_model = self._custom_path.is_file()
        if self._using_custom_model:
            self._active_model_name = self._custom_path.stem
            self._model_spec = str(self._custom_path)
        else:
            self._active_model_name = self._ww_cfg.placeholder_model
            self._model_spec = self._ww_cfg.placeholder_model

        self._oww_model = oww_model
        self.log_startup_status()

    def get_startup_status_message(self) -> str:
        """Return a clear, plain-English diagnostic string explaining which wake word model is loaded."""
        if self._using_custom_model:
            return (
                f"[WAKE WORD] Loaded CUSTOM wake model: '{self._active_model_name}' "
                f"from {self._custom_path} (say '{self.active_wake_phrase}', threshold={self.threshold:.2f})."
            )
        return (
            f"[WAKE WORD] Custom model '{self._ww_cfg.custom_model_path}' does NOT exist yet — "
            f"'hey Tolu' still needs training in Google Colab. "
            f"Loaded PLACEHOLDER model '{self._active_model_name}' instead "
            f"(say '{self.active_wake_phrase}' or press SPACEBAR, threshold={self.threshold:.2f})."
        )

    def log_startup_status(self) -> str:
        """Log and return the wake word startup diagnostic banner."""
        msg = self.get_startup_status_message()
        if self._using_custom_model:
            logger.info("%s", msg)
        else:
            logger.warning("%s", msg)
        return msg

    @property
    def using_custom_model(self) -> bool:
        """True if the custom hey_tolu.onnx model file exists and is active."""
        return self._using_custom_model

    @property
    def active_model_name(self) -> str:
        """Name of the currently active wake word model (e.g. 'hey_tolu' or 'hey_jarvis')."""
        return self._active_model_name

    @property
    def active_wake_phrase(self) -> str:
        """Human-friendly wake phrase currently active."""
        if self._using_custom_model:
            return self._ww_cfg.phrase
        return self._active_model_name.replace("_", " ")

    @property
    def sensitivity(self) -> float:
        """Current sensitivity in [0.01, 0.99]."""
        return self._sensitivity

    @property
    def threshold(self) -> float:
        """Current score detection threshold in [0.01, 0.99]."""
        if self._explicit_threshold is not None:
            return round(max(0.01, min(0.99, float(self._explicit_threshold))), 4)
        return round(max(0.01, min(0.99, 1.0 - self._sensitivity)), 4)

    def set_threshold(self, detection_threshold: float) -> None:
        """Directly set the openWakeWord score threshold (0.01 = most sensitive, 0.99 = strictest)."""
        val = max(0.01, min(0.99, float(detection_threshold)))
        self._explicit_threshold = val
        self._ww_cfg.detection_threshold = val
        self._sensitivity = round(1.0 - val, 4)
        self._ww_cfg.sensitivity = self._sensitivity

    def set_sensitivity(self, sensitivity: float) -> None:
        """Dynamically adjust wake word sensitivity (0.01 = strictest, 0.99 = most sensitive)."""
        self._sensitivity = max(0.01, min(0.99, float(sensitivity)))
        self._ww_cfg.sensitivity = self._sensitivity
        self._explicit_threshold = round(1.0 - self._sensitivity, 4)
        self._ww_cfg.detection_threshold = self._explicit_threshold

    def _ensure_model(self) -> Any:
        if self._oww_model is not None:
            return self._oww_model

        try:
            from openwakeword.model import Model as OWWModel  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "openwakeword is not installed. Run `pip install openwakeword`."
            ) from exc

        try:
            self._oww_model = OWWModel(
                wakeword_models=[self._model_spec],
                inference_framework=self._ww_cfg.inference_framework,
            )
        except TypeError:
            self._oww_model = OWWModel(
                wakeword_model_paths=[self._model_spec],
            )
        return self._oww_model

    def reset(self) -> None:
        """Clear openWakeWord internal audio buffer state after a detection."""
        if self._oww_model is not None and hasattr(self._oww_model, "reset"):
            self._oww_model.reset()

    def process_frame(self, pcm16_bytes: bytes) -> tuple[bool, float]:
        """Process a 16-bit mono 16kHz PCM audio chunk.

        Returns `(triggered, best_score)`.
        """
        if not pcm16_bytes:
            return False, 0.0

        model = self._ensure_model()

        try:
            import numpy as np  # type: ignore[import-untyped]

            audio_frame: Any = np.frombuffer(pcm16_bytes, dtype=np.int16)
        except ImportError:
            n_samples = len(pcm16_bytes) // 2
            audio_frame = list(struct.unpack(f"<{n_samples}h", pcm16_bytes[: n_samples * 2]))

        scores: Dict[str, float] = model.predict(audio_frame)
        if not scores:
            return False, 0.0

        best_score = max(float(v) for v in scores.values())
        now = self._clock()
        if best_score >= self.threshold and (now - self._last_trigger_time) >= self._ww_cfg.cooldown_sec:
            self._last_trigger_time = now
            self.reset()
            return True, best_score

        return False, best_score
