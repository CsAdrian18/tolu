"""Configuration dataclasses and YAML loader for Tolu."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from dotenv import load_dotenv
import yaml

DEFAULT_THINKING_FILLERS = [
    "One sec.",
    "Let me think.",
    "Good question.",
    "Okay, give me a second.",
]


class ToluState(str, Enum):
    """Visual and behavioral states of Tolu's face."""

    IDLE = "idle"
    LISTENING = "listening"
    THINKING = "thinking"
    SPEAKING = "speaking"
    HAPPY = "happy"
    ERROR = "error"


@dataclass
class AssistantConfig:
    name: str = "Tolu"
    pronouns: str = "she/her"
    user_name: str = "Adrian"
    system_prompt_file: str = "prompts/tolu_system_prompt.txt"
    memory_file: str = "data/memory.json"
    todo_file: str = "data/todo.json"
    memory_turns: int = 6
    preload_models: bool = True
    thinking_ack_enabled: bool = True
    thinking_ack_delay_sec: float = 2.5
    thinking_ack_phrases: List[str] = field(
        default_factory=lambda: list(DEFAULT_THINKING_FILLERS)
    )
    thinking_ack_phrase: str = "One sec."
    fallback_error_reply: str = "Sorry, I didn't catch that."


@dataclass
class WakeWordConfig:
    phrase: str = "hey Tolu"
    custom_model_path: str = "models/hey_tolu.onnx"
    placeholder_model: str = "hey_jarvis"
    detection_threshold: Optional[float] = 0.45
    sensitivity: float = 0.55
    inference_framework: str = "onnx"
    cooldown_sec: float = 1.2
    push_to_talk_spacebar: bool = True

    def __post_init__(self) -> None:
        self.sensitivity = max(0.01, min(0.99, float(self.sensitivity)))
        if self.detection_threshold is not None:
            self.detection_threshold = max(0.01, min(0.99, float(self.detection_threshold)))

    @property
    def threshold(self) -> float:
        """Return explicit `detection_threshold` when set, else `1.0 - sensitivity`."""
        if self.detection_threshold is not None:
            return round(max(0.01, min(0.99, float(self.detection_threshold))), 4)
        return round(max(0.01, min(0.99, 1.0 - self.sensitivity)), 4)


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    channels: int = 1
    frame_ms: int = 80
    input_device: Optional[Union[int, str]] = None
    output_device: Optional[Union[int, str]] = None
    volume: float = 0.85
    chime_enabled: bool = True
    chime_volume: float = 0.35
    use_silero_vad: bool = True
    silero_threshold: float = 0.50
    vad_speech_rms_threshold: float = 220.0
    vad_silence_duration_sec: float = 1.5
    vad_min_speech_sec: float = 0.24
    vad_max_record_sec: float = 12.0

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)


@dataclass
class STTConfig:
    engine: str = "faster-whisper"
    model_size: str = "tiny.en"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "en"
    beam_size: int = 2
    name_aliases: List[str] = field(
        default_factory=lambda: ["Tolu", "Tulu", "Cholu", "Toolu", "Tolo"]
    )


@dataclass
class SmartLightConfig:
    enabled: bool = True
    provider: str = "hubspace"
    default_light_name: Optional[str] = None
    timeout_sec: float = 6.0


@dataclass
class WeatherConfig:
    city: str = "Tallahassee"
    latitude: float = 30.4383
    longitude: float = -84.2807
    temperature_unit: str = "fahrenheit"
    timeout_sec: float = 3.5


@dataclass
class RouterConfig:
    enabled: bool = True
    db_path: str = "data/tolu.db"
    todo_file: str = "data/todo.json"
    music_dir: str = "music"
    smart_light: SmartLightConfig = field(default_factory=SmartLightConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)


@dataclass
class CloudFallbackConfig:
    enabled: bool = False
    endpoint: str = ""
    model: str = ""
    api_key_env: str = "TOLU_CLOUD_API_KEY"
    timeout_sec: float = 4.0


@dataclass
class LLMConfig:
    provider: str = "ollama"
    active_brain: str = "pi"
    brain_state_file: str = "data/brain.json"
    brains: Dict[str, str] = field(
        default_factory=lambda: {"pi": "http://127.0.0.1:11434", "zima": ""}
    )
    host: str = "http://localhost:11434"
    model: str = "llama3.2:1b"
    fallback_host: str = "http://localhost:11434"
    fallback_model: str = "tinyllama"
    temperature: float = 0.55
    max_tokens: int = 80
    timeout_sec: float = 45.0
    stream: bool = True
    keep_alive: str = "30m"
    disable_thinking: bool = True
    cloud_fallback: CloudFallbackConfig = field(default_factory=CloudFallbackConfig)


@dataclass
class TTSConfig:
    engine: str = "kokoro"
    auto_piper_on_pi: bool = True
    kokoro_voice: str = "af_heart"
    kokoro_model_path: str = "models/kokoro/kokoro-v1.0.int8.onnx"
    kokoro_voices_path: str = "models/kokoro/voices-v1.0.bin"
    kokoro_speed: float = 1.0
    kokoro_lang: str = "en-us"
    voice: str = "en_US-amy-medium"
    model_path: str = "models/piper/en_US-amy-medium.onnx"
    config_path: str = "models/piper/en_US-amy-medium.onnx.json"
    piper_binary: str = "piper"
    speaker_id: int = 0
    length_scale: float = 0.94
    noise_scale: float = 0.667
    noise_w: float = 0.8
    stream_sentences: bool = True


@dataclass
class UIColorsConfig:
    background: str = "#0B0C14"
    idle: str = "#FF6B8B"
    listening: str = "#00F5D4"
    thinking: str = "#A66CFF"
    speaking: str = "#FF8E72"
    happy: str = "#FFD166"
    error: str = "#FF4D6D"
    accent: str = "#4CC9F0"
    text: str = "#F8F9FA"

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


@dataclass
class UIConfig:
    http_host: str = "127.0.0.1"
    http_port: int = 8080
    ws_host: str = "127.0.0.1"
    ws_port: int = 8765
    kiosk_mode: bool = True
    colors: UIColorsConfig = field(default_factory=UIColorsConfig)


@dataclass
class ToluConfig:
    assistant: AssistantConfig = field(default_factory=AssistantConfig)
    wake_word: WakeWordConfig = field(default_factory=WakeWordConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    ui: UIConfig = field(default_factory=UIConfig)
    base_dir: Path = field(default_factory=lambda: Path.cwd())

    def resolve_path(self, relative_or_abs: str | Path) -> Path:
        p = Path(relative_or_abs)
        if p.is_absolute():
            return p
        return (self.base_dir / p).resolve()


def _merge_dataclass(cls: Any, raw: Optional[Dict[str, Any]]) -> Any:
    if not raw or not isinstance(raw, dict):
        return cls()
    valid_keys = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in raw.items() if k in valid_keys}
    return cls(**filtered)


def load_config(config_path: str | Path = "config.yaml") -> ToluConfig:
    """Load ToluConfig from a YAML file, falling back to defaults for any omitted fields."""
    path = Path(config_path).resolve()
    if not path.exists() and Path(config_path) == Path("config.yaml"):
        repo_cfg = Path(__file__).resolve().parent.parent / "config.yaml"
        if repo_cfg.is_file():
            path = repo_cfg
    base_dir = path.parent if path.exists() else Path.cwd()

    raw: Dict[str, Any] = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                raw = loaded

    local_override_path = base_dir / "config.local.yaml"
    if local_override_path.is_file() and local_override_path.resolve() != path:
        with open(local_override_path, "r", encoding="utf-8") as f:
            local_loaded = yaml.safe_load(f)
            if isinstance(local_loaded, dict):
                for section, vals in local_loaded.items():
                    if isinstance(vals, dict) and isinstance(raw.get(section), dict):
                        merged_sec = dict(raw[section])
                        for k, v in vals.items():
                            if isinstance(v, dict) and isinstance(merged_sec.get(k), dict):
                                merged_sec[k] = {**merged_sec[k], **v}
                            else:
                                merged_sec[k] = v
                        raw[section] = merged_sec
                    else:
                        raw[section] = vals

    env_path = base_dir / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=False)

    ui_raw = dict(raw.get("ui") or {})
    colors_raw = ui_raw.pop("colors", None)
    ui_cfg = _merge_dataclass(UIConfig, ui_raw)
    if isinstance(colors_raw, dict):
        ui_cfg.colors = _merge_dataclass(UIColorsConfig, colors_raw)

    router_raw = dict(raw.get("router") or {})
    weather_raw = router_raw.pop("weather", None)
    light_raw = router_raw.pop("smart_light", None)
    router_cfg = _merge_dataclass(RouterConfig, router_raw)
    if isinstance(weather_raw, dict):
        router_cfg.weather = _merge_dataclass(WeatherConfig, weather_raw)
    if isinstance(light_raw, dict):
        router_cfg.smart_light = _merge_dataclass(SmartLightConfig, light_raw)

    llm_raw = dict(raw.get("llm") or {})
    cloud_raw = llm_raw.pop("cloud_fallback", None)
    brains_raw = llm_raw.pop("brains", None)
    llm_cfg = _merge_dataclass(LLMConfig, llm_raw)
    merged_brains = {"pi": "http://127.0.0.1:11434", "zima": ""}
    if isinstance(brains_raw, dict):
        for k, v in brains_raw.items():
            if v is not None:
                merged_brains[str(k).strip().lower()] = str(v).strip()
    env_zima = (
        os.environ.get("ZIMA_OLLAMA_HOST")
        or os.environ.get("TOLU_ZIMA_HOST")
        or ""
    ).strip()
    if env_zima:
        merged_brains["zima"] = env_zima
    llm_cfg.brains = merged_brains
    if isinstance(cloud_raw, dict):
        llm_cfg.cloud_fallback = _merge_dataclass(CloudFallbackConfig, cloud_raw)

    return ToluConfig(
        assistant=_merge_dataclass(AssistantConfig, raw.get("assistant")),
        wake_word=_merge_dataclass(WakeWordConfig, raw.get("wake_word")),
        audio=_merge_dataclass(AudioConfig, raw.get("audio")),
        stt=_merge_dataclass(STTConfig, raw.get("stt")),
        router=router_cfg,
        llm=llm_cfg,
        tts=_merge_dataclass(TTSConfig, raw.get("tts")),
        ui=ui_cfg,
        base_dir=base_dir,
    )
