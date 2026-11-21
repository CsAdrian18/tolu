"""Comprehensive unit and end-to-end integration tests for Tolu (Local Offline AI Companion)."""

from __future__ import annotations

import asyncio
import io
import json
import math
import struct
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import websockets

from scripts.train_wake_word import generate_training_yaml
from tolu.app import ToluAssistant
from tolu.audio import (
    AudioRecorderVAD,
    extract_wav_envelope,
    generate_cheerful_chime,
)
from tolu.config import ToluConfig, ToluState, load_config
from tolu.diagnostics import collect_diagnostics
from tolu.llm import OllamaBrain
from tolu.stt import FasterWhisperSTT, normalize_name_aliases
from tolu.tts import PiperTTS
from tolu.wake_word import WakeWordDetector


def _make_pcm_frame(amplitude: int, n_samples: int = 1280) -> bytes:
    """Create a 16-bit mono PCM frame of `n_samples` (80ms at 16kHz)."""
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / 16000.0))
        for i in range(n_samples)
    ]
    return struct.pack(f"<{n_samples}h", *samples)


def test_load_config_and_palette() -> None:
    """Verify config.yaml loads Tolu's settings, wake word, models, voice, and UI colors."""
    cfg = load_config("c:/KipHero/config.yaml")
    assert cfg.assistant.name == "Tolu"
    assert cfg.assistant.memory_turns == 6
    assert cfg.wake_word.phrase == "hey Tolu"
    assert cfg.wake_word.placeholder_model == "hey_jarvis"
    assert cfg.stt.model_size == "base.en"
    assert cfg.stt.compute_type == "int8"
    assert "Cholu" in cfg.stt.name_aliases
    assert cfg.llm.model == "llama3.2:3b"
    assert cfg.llm.keep_alive == "30m"
    assert cfg.llm.cloud_fallback.enabled is False
    assert cfg.tts.voice == "en_US-amy-medium"
    assert cfg.ui.colors.idle == "#FF6B6B"
    assert cfg.ui.colors.listening == "#00F5D4"
    assert cfg.ui.colors.thinking == "#9B5DE5"


def test_name_mishear_normalization() -> None:
    """Verify accepted mis-hears ('Tulu', 'Cholu', 'Toolu', 'Tolo') normalize to 'Tolu'."""
    assert normalize_name_aliases("Hey Tulu, what time is it?") == "Hey Tolu, what time is it?"
    assert normalize_name_aliases("Cholu set a timer") == "Tolu set a timer"
    assert normalize_name_aliases("Hi Toolu and Tolo!") == "Hi Tolu and Tolu!"


def test_wake_word_placeholder_fallback_and_custom_switch(tmp_path: Path) -> None:
    """Verify WakeWordDetector uses built-in placeholder until custom hey_tolu.onnx exists."""
    cfg = ToluConfig(base_dir=tmp_path)
    cfg.wake_word.custom_model_path = "models/hey_tolu.onnx"
    cfg.wake_word.placeholder_model = "hey_jarvis"
    cfg.wake_word.sensitivity = 0.60  # threshold = 0.40

    mock_oww = MagicMock()
    mock_oww.predict.return_value = {"hey_jarvis": 0.45}
    now = [10.0]

    detector = WakeWordDetector(cfg, oww_model=mock_oww, clock=lambda: now[0])
    assert not detector.using_custom_model
    assert detector.active_model_name == "hey_jarvis"
    assert detector.active_wake_phrase == "hey jarvis"
    assert detector.threshold == pytest.approx(0.40)

    frame = _make_pcm_frame(1000)
    triggered, score = detector.process_frame(frame)
    assert triggered is True
    assert score == pytest.approx(0.45)

    # Cooldown prevents immediate double-trigger
    triggered_cooldown, _ = detector.process_frame(frame)
    assert triggered_cooldown is False

    # Advance clock past cooldown and increase strictness (lower sensitivity -> higher threshold)
    now[0] += 2.0
    detector.set_sensitivity(0.30)  # threshold = 0.70
    triggered_strict, _ = detector.process_frame(frame)
    assert triggered_strict is False

    # Now create the custom hey_tolu.onnx file and verify detector switches to it automatically
    custom_onnx = tmp_path / "models" / "hey_tolu.onnx"
    custom_onnx.parent.mkdir(parents=True, exist_ok=True)
    custom_onnx.write_bytes(b"FAKE_ONNX_MODEL")

    detector_custom = WakeWordDetector(cfg, oww_model=mock_oww)
    assert detector_custom.using_custom_model is True
    assert detector_custom.active_model_name == "hey_tolu"
    assert detector_custom.active_wake_phrase == "hey Tolu"


def test_generate_wake_word_training_yaml(tmp_path: Path) -> None:
    """Verify scripts/train_wake_word.py generates a valid openWakeWord training YAML."""
    yaml_path = tmp_path / "hey_tolu_train.yaml"
    generate_training_yaml(yaml_path, target_phrase="hey Tolu")
    assert yaml_path.is_file()
    content = yaml_path.read_text(encoding="utf-8")
    assert "hey_tolu" in content
    assert "hey Tolu" in content


def test_cheerful_chime_and_envelope() -> None:
    """Verify generate_cheerful_chime produces a valid non-silent WAV and envelope extractor works."""
    wav_bytes = generate_cheerful_chime(sample_rate=24000, volume=0.4)
    assert len(wav_bytes) > 1000

    duration, levels = extract_wav_envelope(wav_bytes, fps=30)
    assert duration == pytest.approx(0.29, rel=0.15)
    assert len(levels) >= 7
    assert max(levels) > 0.15


def test_vad_recorder_records_until_silence() -> None:
    """Verify AudioRecorderVAD records speech frames, emits live levels, and stops after silence."""
    cfg = ToluConfig().audio
    cfg.use_silero_vad = False
    cfg.frame_ms = 80
    cfg.vad_speech_rms_threshold = 220.0
    cfg.vad_min_speech_sec = 0.16       # 2 frames
    cfg.vad_silence_duration_sec = 0.24  # 3 frames

    recorder = AudioRecorderVAD(cfg)
    quiet = _make_pcm_frame(40)
    loud = _make_pcm_frame(2500)

    stream = [quiet, quiet, loud, loud, loud, loud, quiet, quiet, quiet, quiet, quiet]
    emitted_levels = []

    wav_bytes = recorder.record_from_frames(stream, on_level=emitted_levels.append)
    assert len(wav_bytes) > 0
    assert max(emitted_levels) > 0.3
    assert emitted_levels[-1] == 0.0

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnframes() == 9 * 1280


def test_faster_whisper_stt_transcribe() -> None:
    """Verify FasterWhisperSTT transcribes WAV bytes locally and normalizes mis-hears."""
    cfg = ToluConfig().stt
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (
        [SimpleNamespace(text=" Hey Cholu, what's the weather "), SimpleNamespace(text="in my workshop? ")],
        SimpleNamespace(language="en"),
    )
    stt = FasterWhisperSTT(cfg, model=mock_model)

    chime_wav = generate_cheerful_chime()
    transcript = stt.transcribe(chime_wav)
    assert transcript == "Hey Tolu, what's the weather in my workshop?"
    assert mock_model.transcribe.called


def test_ollama_brain_personality_hot_reload_and_short_term_memory(tmp_path: Path) -> None:
    """Verify OllamaBrain hot-reloads the personality file and maintains sliding-window memory."""
    prompt_file = tmp_path / "tolu_prompt.txt"
    prompt_file.write_text("You are Tolu v1, lively and warm.", encoding="utf-8")

    cfg = ToluConfig(base_dir=tmp_path)
    cfg.assistant.system_prompt_file = "tolu_prompt.txt"
    cfg.assistant.memory_turns = 2  # Remember last 2 turns (4 messages)

    captured_payloads = []
    mock_http = MagicMock()

    def _fake_post(url: str, json: dict):
        captured_payloads.append(json)
        turn_num = len(captured_payloads)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {"message": {"content": f"**Reply {turn_num}!**"}}
        return resp

    mock_http.post.side_effect = _fake_post
    brain = OllamaBrain(cfg, http_client=mock_http)

    r1 = brain.chat("Hello Tolu")
    assert r1 == "Reply 1!"
    assert captured_payloads[0]["messages"][0]["content"] == "You are Tolu v1, lively and warm."
    assert captured_payloads[0]["keep_alive"] == "30m"

    # Edit system prompt file on disk and verify next turn uses updated prompt immediately
    prompt_file.write_text("You are Tolu v2, extra playful.", encoding="utf-8")
    r2 = brain.chat("How are you?")
    assert r2 == "Reply 2!"
    assert captured_payloads[1]["messages"][0]["content"] == "You are Tolu v2, extra playful."
    assert len(brain.history) == 4

    # 3rd turn should evict the 1st turn since memory_turns=2
    r3 = brain.chat("Tell me a joke")
    assert r3 == "Reply 3!"
    assert len(brain.history) == 4
    assert brain.history[0]["content"] == "How are you?"
    assert brain.history[-1]["content"] == "Reply 3!"


def test_piper_tts_sentence_streaming_and_envelope_playback() -> None:
    """Verify PiperTTS synthesizes and streams multiple sentences while emitting audio levels."""
    cfg = ToluConfig()
    fake_piper = MagicMock()

    def _fake_synthesize(text, wav_file: wave.Wave_write, **kwargs):
        samples = [int(6000 * math.sin(2.0 * math.pi * 300.0 * i / 22050.0)) for i in range(2205)]
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    fake_piper.synthesize.side_effect = _fake_synthesize
    tts = PiperTTS(cfg, piper_voice=fake_piper)

    levels: list[float] = []
    started_sentences: list[str] = []
    with patch("tolu.audio.subprocess.run") as mock_play:
        chunks = tts.speak_stream(
            ["Hi there!", "I'm Tolu, ready to help."],
            on_level=levels.append,
            on_sentence_start=started_sentences.append,
        )

    assert len(chunks) == 2
    assert started_sentences == ["Hi there!", "I'm Tolu, ready to help."]
    assert mock_play.call_count == 2
    assert len(levels) >= 1


def test_diagnostics_check_collects_all_items() -> None:
    """Verify `tolu --check` diagnostics inspects mic, speaker, Ollama, STT, TTS, and wake word."""
    cfg = load_config("c:/KipHero/config.yaml")
    items = collect_diagnostics(cfg)
    names = {i.name for i in items}
    assert "Microphone" in names
    assert "Speaker" in names
    assert "Faster-Whisper STT" in names
    assert "Piper TTS Voice" in names
    assert "Wake Word Model" in names


@pytest.mark.asyncio
async def test_end_to_end_assistant_pipeline_and_websocket_broadcast(tmp_path: Path) -> None:
    """Verify full wake -> chime -> VAD -> STT -> Fast Router / Ollama -> Piper TTS loop broadcasts states over WebSocket."""
    cfg = load_config("c:/KipHero/config.yaml")
    cfg.base_dir = tmp_path
    cfg.ui.ws_port = 0
    cfg.ui.http_port = 0
    cfg.audio.use_silero_vad = False
    cfg.audio.vad_min_speech_sec = 0.08
    cfg.audio.vad_silence_duration_sec = 0.08

    mock_ww = MagicMock(spec=WakeWordDetector)
    mock_ww.active_wake_phrase = "hey Tolu"
    mock_ww.using_custom_model = True
    mock_ww.process_frame.side_effect = [(True, 0.92)]

    mock_stt = MagicMock(spec=FasterWhisperSTT)
    mock_stt.transcribe.return_value = "Hey Tolu, what are you up to?"

    mock_brain = MagicMock(spec=OllamaBrain)
    mock_brain.stream_chat.return_value = iter(["Just hanging out on your desk and ready to help!"])

    mock_tts = MagicMock(spec=PiperTTS)

    def _fake_speak_stream(sentences, on_level=None, on_sentence_start=None, on_first_audio=None):
        if on_first_audio:
            on_first_audio()
        out = []
        for s in sentences:
            if on_sentence_start:
                on_sentence_start(s)
            if on_level:
                on_level(0.65)
                on_level(0.0)
            out.append(b"RIFF_FAKE_WAV")
        return out

    mock_tts.speak_stream.side_effect = _fake_speak_stream
    chimes_played: list[bytes] = []

    assistant = ToluAssistant(
        config=cfg,
        wake_word=mock_ww,
        stt=mock_stt,
        brain=mock_brain,
        tts=mock_tts,
        chime_player=chimes_played.append,
    )

    assistant.ui.start(serve_http=False)
    try:
        ws_url = f"ws://127.0.0.1:{assistant.ui.ws_port}"
        received_states: list[str] = []
        received_packets: list[dict] = []

        async with websockets.connect(ws_url) as client_ws:
            init_msg = json.loads(await asyncio.wait_for(client_ws.recv(), timeout=2.0))
            assert init_msg["state"] == "idle"
            assert init_msg["assistant_name"] == "Tolu"

            loud = _make_pcm_frame(3000)
            quiet = _make_pcm_frame(20)
            frames = [loud, loud, loud, quiet, quiet]

            await asyncio.to_thread(
                assistant.run,
                mic_stream=frames,
                serve_ui=False,
                max_interactions=1,
            )

            while True:
                try:
                    raw = await asyncio.wait_for(client_ws.recv(), timeout=0.25)
                    pkt = json.loads(raw)
                    received_packets.append(pkt)
                    if not received_states or received_states[-1] != pkt["state"]:
                        received_states.append(pkt["state"])
                except asyncio.TimeoutError:
                    break

        assert len(chimes_played) == 1
        assert received_states == ["idle", "listening", "thinking", "speaking", "idle"]
        speaking_pkts = [p for p in received_packets if p["state"] == "speaking"]
        assert any(p["reply"] == "Just hanging out on your desk and ready to help!" for p in speaking_pkts)
        assert any(p["transcript"] == "Hey Tolu, what are you up to?" for p in speaking_pkts)
    finally:
        assistant.ui.stop()
