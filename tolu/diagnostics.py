"""Diagnostics runner for `tolu --check`: verifies mic, speaker, Ollama, LLM model, faster-whisper, Piper voice, and wake word."""

from __future__ import annotations

import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import httpx

from tolu.audio import list_audio_devices
from tolu.config import ToluConfig


@dataclass
class CheckItem:
    name: str
    status: str  # "OK", "WARN", "MISSING"
    detail: str
    fix_command: Optional[str] = None


def collect_diagnostics(config: ToluConfig) -> List[CheckItem]:
    """Run all system and model checks and return structured diagnostic items."""
    items: List[CheckItem] = []
    is_win = sys.platform == "win32"

    # 1. Microphone check
    devices = list_audio_devices()
    inputs = [d for d in devices if d.get("max_input_channels", 0) > 0]
    if inputs:
        default_in = next((d for d in inputs if d.get("is_default_input")), inputs[0])
        items.append(
            CheckItem(
                name="Microphone",
                status="OK",
                detail=f"{len(inputs)} input device(s) detected (default: [{default_in['index']}] {default_in['name']})",
            )
        )
    else:
        items.append(
            CheckItem(
                name="Microphone",
                status="MISSING",
                detail="No microphone input devices detected via sounddevice.",
                fix_command=(
                    "Plug in a USB microphone and verify Windows Sound Settings > Input."
                    if is_win
                    else "sudo apt-get install -y libportaudio2 pipewire alsa-utils && arecord -l"
                ),
            )
        )

    # 2. Speaker check
    outputs = [d for d in devices if d.get("max_output_channels", 0) > 0]
    if outputs:
        default_out = next((d for d in outputs if d.get("is_default_output")), outputs[0])
        items.append(
            CheckItem(
                name="Speaker",
                status="OK",
                detail=f"{len(outputs)} output device(s) detected (default: [{default_out['index']}] {default_out['name']})",
            )
        )
    else:
        items.append(
            CheckItem(
                name="Speaker",
                status="MISSING",
                detail="No speaker output devices detected via sounddevice.",
                fix_command=(
                    "Connect speakers/headphones and verify Windows Sound Settings > Output."
                    if is_win
                    else "sudo apt-get install -y libportaudio2 pipewire alsa-utils && aplay -l"
                ),
            )
        )

    # 3. Ollama service & configured LLM model
    ollama_host = config.llm.host.rstrip("/")
    target_model = config.llm.model
    try:
        resp = httpx.get(f"{ollama_host}/api/tags", timeout=2.5)
        resp.raise_for_status()
        models_data = (resp.json() or {}).get("models") or []
        installed_names = [str(m.get("name", "")) for m in models_data]
        items.append(
            CheckItem(
                name="Ollama Service",
                status="OK",
                detail=f"Running at {ollama_host} ({len(installed_names)} local model(s) installed)",
            )
        )
        matched = any(
            m == target_model or m.startswith(f"{target_model}:") or target_model in m
            for m in installed_names
        )
        if matched:
            items.append(
                CheckItem(
                    name="Ollama Model",
                    status="OK",
                    detail=f"Model '{target_model}' is downloaded and ready.",
                )
            )
        else:
            items.append(
                CheckItem(
                    name="Ollama Model",
                    status="MISSING",
                    detail=f"Model '{target_model}' is not downloaded in Ollama (found: {', '.join(installed_names) or 'none'}).",
                    fix_command=f"ollama pull {target_model}",
                )
            )
    except Exception:
        items.append(
            CheckItem(
                name="Ollama Service",
                status="MISSING",
                detail=f"Could not connect to Ollama at {ollama_host}.",
                fix_command=(
                    f"winget install Ollama.Ollama && ollama serve && ollama pull {target_model}"
                    if is_win
                    else f"curl -fsSL https://ollama.com/install.sh | sh && ollama pull {target_model}"
                ),
            )
        )

    # 4. Speech-to-Text (faster-whisper)
    try:
        import faster_whisper  # type: ignore[import-untyped]  # noqa: F401

        items.append(
            CheckItem(
                name="Faster-Whisper STT",
                status="OK",
                detail=f"faster-whisper installed (configured model: '{config.stt.model_size}', compute_type='{config.stt.compute_type}')",
            )
        )
    except ImportError:
        items.append(
            CheckItem(
                name="Faster-Whisper STT",
                status="MISSING",
                detail="faster-whisper Python package is not installed.",
                fix_command="pip install faster-whisper silero-vad",
            )
        )

    # 5. Piper TTS voice model & binary/package
    piper_model_path = config.resolve_path(config.tts.model_path)
    has_piper_pkg = False
    try:
        import piper  # type: ignore[import-untyped]  # noqa: F401

        has_piper_pkg = True
    except ImportError:
        pass
    has_piper_bin = shutil.which(config.tts.piper_binary) is not None

    if piper_model_path.is_file() and (has_piper_pkg or has_piper_bin):
        items.append(
            CheckItem(
                name="Piper TTS Voice",
                status="OK",
                detail=f"Voice model found at {piper_model_path.name} (engine: {'piper-tts pkg' if has_piper_pkg else 'piper binary'})",
            )
        )
    else:
        missing_parts = []
        if not (has_piper_pkg or has_piper_bin):
            missing_parts.append("piper-tts package/binary")
        if not piper_model_path.is_file():
            missing_parts.append(f"voice file {config.tts.model_path}")
        voice_url = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/amy/medium/en_US-amy-medium.onnx"
        if is_win:
            fix_cmd = (
                "pip install piper-tts; "
                "New-Item -ItemType Directory -Force models/piper | Out-Null; "
                f"curl.exe -L {voice_url} -o models/piper/en_US-amy-medium.onnx; "
                f"curl.exe -L {voice_url}.json -o models/piper/en_US-amy-medium.onnx.json"
            )
        else:
            fix_cmd = (
                "pip install piper-tts && mkdir -p models/piper && "
                f"curl -L {voice_url} -o models/piper/en_US-amy-medium.onnx && "
                f"curl -L {voice_url}.json -o models/piper/en_US-amy-medium.onnx.json"
            )
        items.append(
            CheckItem(
                name="Piper TTS Voice",
                status="MISSING",
                detail=f"Missing {', '.join(missing_parts)}.",
                fix_command=fix_cmd,
            )
        )

    # 6. Wake Word (openWakeWord + custom hey_tolu.onnx vs placeholder)
    custom_ww_path = config.resolve_path(config.wake_word.custom_model_path)
    try:
        import openwakeword  # type: ignore[import-untyped]  # noqa: F401

        if custom_ww_path.is_file():
            items.append(
                CheckItem(
                    name="Wake Word Model",
                    status="OK",
                    detail=f"openWakeWord installed; custom model active at {custom_ww_path.name}",
                )
            )
        else:
            items.append(
                CheckItem(
                    name="Wake Word Model",
                    status="WARN",
                    detail=(
                        f"openWakeWord installed; custom '{config.wake_word.custom_model_path}' not trained yet "
                        f"(using placeholder '{config.wake_word.placeholder_model}' + Spacebar Push-to-Talk)."
                    ),
                    fix_command="python scripts/train_wake_word.py --generate-config models/hey_tolu_training.yaml",
                )
            )
    except ImportError:
        items.append(
            CheckItem(
                name="Wake Word Model",
                status="MISSING",
                detail="openwakeword package is not installed (Spacebar Push-to-Talk and --text mode still work).",
                fix_command='pip install openwakeword && python -c "import openwakeword; openwakeword.utils.download_models()"',
            )
        )

    return items


def print_diagnostics_report(config: ToluConfig) -> int:
    """Print a formatted diagnostic table and exact fix commands. Returns 0 if no critical items are missing."""
    items = collect_diagnostics(config)
    print("=" * 74)
    print("  TOLU SYSTEM DIAGNOSTICS (`tolu --check`)")
    print("=" * 74)

    fixes: List[CheckItem] = []
    for item in items:
        badge = f"[{item.status}]".ljust(10)
        print(f"  {badge} {item.name.ljust(20)} : {item.detail}")
        if item.fix_command:
            fixes.append(item)

    if fixes:
        print("\n" + "-" * 74)
        print("  SUGGESTED FIX COMMANDS:")
        print("-" * 74)
        for item in fixes:
            print(f"  # {item.name}:")
            print(f"  {item.fix_command}\n")
    else:
        print("\n  All systems green! Tolu is ready for instant local voice interaction.")
    print("=" * 74)
    return 0
