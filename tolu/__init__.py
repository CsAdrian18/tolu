"""Tolu: Fast Local-First AI Voice Companion for Raspberry Pi 4 & Windows."""

from tolu.app import ToluAssistant, build_tolu
from tolu.audio import (
    AudioRecorderVAD,
    SileroVADDetector,
    compute_rms_level,
    extract_wav_envelope,
    generate_cheerful_chime,
    list_audio_devices,
    play_wav_bytes,
    resolve_device_id,
    stop_playback,
)
from tolu.config import ToluConfig, ToluState, load_config
from tolu.daily_brief import DailyBriefBuilder, parse_ics_events_for_date
from tolu.diagnostics import CheckItem, collect_diagnostics, print_diagnostics_report
from tolu.llm import OllamaBrain, clean_for_speech, strip_thinking_blocks
from tolu.memory_monitor import MemoryStats, format_memory_report, get_memory_stats
from tolu.router import FastIntentRouter, RouterResult
from tolu.server import ToluUIServer
from tolu.smart_light import HubspaceLightController
from tolu.storage import JsonTodoStore, PersistentMemory, ToluStorage
from tolu.stt import FasterWhisperSTT, normalize_name_aliases
from tolu.tts import PiperTTS, split_into_sentences
from tolu.wake_word import WakeWordDetector

__all__ = [
    "AudioRecorderVAD",
    "CheckItem",
    "DailyBriefBuilder",
    "FastIntentRouter",
    "FasterWhisperSTT",
    "HubspaceLightController",
    "JsonTodoStore",
    "MemoryStats",
    "OllamaBrain",
    "PersistentMemory",
    "PiperTTS",
    "RouterResult",
    "SileroVADDetector",
    "ToluAssistant",
    "ToluConfig",
    "ToluState",
    "ToluStorage",
    "ToluUIServer",
    "WakeWordDetector",
    "build_tolu",
    "clean_for_speech",
    "collect_diagnostics",
    "compute_rms_level",
    "extract_wav_envelope",
    "format_memory_report",
    "generate_cheerful_chime",
    "get_memory_stats",
    "list_audio_devices",
    "load_config",
    "normalize_name_aliases",
    "parse_ics_events_for_date",
    "play_wav_bytes",
    "print_diagnostics_report",
    "resolve_device_id",
    "split_into_sentences",
    "stop_playback",
    "strip_thinking_blocks",
]
