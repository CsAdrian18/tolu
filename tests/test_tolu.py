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

from scripts.train_wake_word import (
    generate_piper_synthetic_samples,
    generate_training_yaml,
)
from tolu.app import ToluAssistant
from tolu.audio import (
    AudioRecorderVAD,
    extract_wav_envelope,
    generate_cheerful_chime,
)
from tolu.config import ToluConfig, ToluState, load_config
from tolu.diagnostics import collect_diagnostics
from tolu.llm import OllamaBrain, strip_thinking_blocks
from tolu.memory_monitor import format_memory_report, get_memory_stats
from tolu.smart_light import HubspaceLightController
from tolu.stt import FasterWhisperSTT, normalize_name_aliases
from tolu.tts import PiperTTS
from tolu.wake_word import WakeWordDetector

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"


def _make_pcm_frame(amplitude: int, n_samples: int = 1280) -> bytes:
    """Create a 16-bit mono PCM frame of `n_samples` (80ms at 16kHz)."""
    samples = [
        int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / 16000.0))
        for i in range(n_samples)
    ]
    return struct.pack(f"<{n_samples}h", *samples)


def test_load_config_and_palette() -> None:
    """Verify config.yaml loads Tolu's settings, wake word, models, voice, and 6-state UI colors."""
    cfg = load_config(CONFIG_PATH)
    assert cfg.assistant.name == "Tolu"
    assert cfg.assistant.pronouns == "she/her"
    assert cfg.assistant.memory_turns == 6
    assert cfg.wake_word.phrase == "hey Tolu"
    assert cfg.wake_word.placeholder_model == "hey_jarvis"
    assert cfg.wake_word.detection_threshold == pytest.approx(0.45)
    assert cfg.assistant.thinking_ack_delay_sec == pytest.approx(2.5)
    assert cfg.assistant.thinking_ack_phrases == [
        "One sec.",
        "Let me think.",
        "Good question.",
        "Okay, give me a second.",
    ]
    assert cfg.router.weather.city == "Tallahassee"
    assert cfg.audio.vad_silence_duration_sec == pytest.approx(1.5)
    assert cfg.stt.model_size == "tiny.en"
    assert cfg.stt.compute_type == "int8"
    assert "Cholu" in cfg.stt.name_aliases
    assert cfg.llm.host == "http://localhost:11434"
    assert cfg.llm.model == "llama3.2:1b"
    assert cfg.llm.fallback_model == "tinyllama"
    assert cfg.llm.keep_alive == "30m"
    assert cfg.llm.cloud_fallback.enabled is False
    assert cfg.tts.engine == "kokoro"
    assert cfg.tts.kokoro_voice == "af_heart"
    assert cfg.tts.voice == "en_US-amy-medium"
    assert cfg.ui.colors.idle == "#FF6B8B"
    assert cfg.ui.colors.listening == "#00F5D4"
    assert cfg.ui.colors.thinking == "#A66CFF"
    assert cfg.ui.colors.happy == "#FFD166"
    assert cfg.ui.colors.error == "#FF4D6D"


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
    cfg.wake_word.detection_threshold = 0.40

    mock_oww = MagicMock()
    mock_oww.predict.return_value = {"hey_jarvis": 0.45}
    now = [10.0]

    detector = WakeWordDetector(cfg, oww_model=mock_oww, clock=lambda: now[0])
    assert not detector.using_custom_model
    assert detector.active_model_name == "hey_jarvis"
    assert detector.active_wake_phrase == "hey jarvis"
    assert detector.threshold == pytest.approx(0.40)
    assert "does NOT exist yet" in detector.get_startup_status_message()

    frame = _make_pcm_frame(1000)
    triggered, score = detector.process_frame(frame)
    assert triggered is True
    assert score == pytest.approx(0.45)

    triggered_cooldown, _ = detector.process_frame(frame)
    assert triggered_cooldown is False

    now[0] += 2.0
    detector.set_sensitivity(0.30)  # threshold = 0.70
    triggered_strict, _ = detector.process_frame(frame)
    assert triggered_strict is False

    custom_onnx = tmp_path / "models" / "hey_tolu.onnx"
    custom_onnx.parent.mkdir(parents=True, exist_ok=True)
    custom_onnx.write_bytes(b"FAKE_ONNX_MODEL")

    detector_custom = WakeWordDetector(cfg, oww_model=mock_oww)
    assert detector_custom.using_custom_model is True
    assert detector_custom.active_model_name == "hey_tolu"
    assert detector_custom.active_wake_phrase == "hey Tolu"


def test_generate_wake_word_training_yaml_and_piper_synthetic_samples(tmp_path: Path) -> None:
    """Verify scripts/train_wake_word.py generates training YAML and Piper synthetic 16kHz WAV clips."""
    yaml_path = tmp_path / "hey_tolu_train.yaml"
    generate_training_yaml(yaml_path, target_phrase="hey Tolu")
    assert yaml_path.is_file()
    content = yaml_path.read_text(encoding="utf-8")
    assert "hey_tolu" in content
    assert "hey Tolu" in content

    chime_24k = generate_cheerful_chime(sample_rate=24000)
    with patch("scripts.train_wake_word.PiperTTS.synthesize", return_value=chime_24k):
        pos_dir = tmp_path / "positive"
        files = generate_piper_synthetic_samples(pos_dir, count=3, config_path=CONFIG_PATH)
        assert len(files) == 3
        with wave.open(str(files[0]), "rb") as wf:
            assert wf.getframerate() == 16000
            assert wf.getnchannels() == 1
            assert wf.getsampwidth() == 2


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


def test_ollama_brain_hot_reload_memory_and_tinyllama_fallback(tmp_path: Path) -> None:
    """Verify OllamaBrain hot-reloads personality, trims to 6 exchanges, strips <think>, and falls back to tinyllama."""
    prompt_file = tmp_path / "tolu_prompt.txt"
    prompt_file.write_text("You are Tolu v1 (she/her), warm and confident.", encoding="utf-8")

    cfg = ToluConfig(base_dir=tmp_path)
    cfg.assistant.system_prompt_file = "tolu_prompt.txt"
    cfg.assistant.memory_turns = 6
    cfg.llm.model = "llama3.2:1b"
    cfg.llm.fallback_model = "tinyllama"

    captured_payloads = []
    mock_http = MagicMock()

    def _fake_post(url: str, json: dict):
        if json["model"] == "fail_primary":
            raise ConnectionError("Primary model unavailable")
        captured_payloads.append(json)
        turn_num = len(captured_payloads)
        resp = MagicMock()
        resp.raise_for_status.return_value = None
        resp.json.return_value = {
            "message": {"content": f"<think>internal reasoning</think>**Reply {turn_num}!**"}
        }
        return resp

    mock_http.post.side_effect = _fake_post
    brain = OllamaBrain(cfg, http_client=mock_http)
    brain.persistent_memory.remember("my favorite coffee is an iced cortado")

    r1 = brain.chat("Hello Tolu")
    assert r1 == "Reply 1."
    assert captured_payloads[0]["model"] == "llama3.2:1b"
    assert "You are Tolu v1 (she/her), warm and confident." in captured_payloads[0]["messages"][0]["content"]
    assert "iced cortado" in captured_payloads[0]["messages"][0]["content"]
    assert not brain.used_fallback_last_turn

    # Test automatic fallback to tinyllama when primary model fails
    cfg.llm.model = "fail_primary"
    r_fb = brain.chat("Are you still there?")
    assert r_fb == "Reply 2."
    assert brain.used_fallback_last_turn is True
    assert captured_payloads[1]["model"] == "tinyllama"

    # Test 6-exchange memory trimming (12 messages max)
    cfg.llm.model = "llama3.2:1b"
    for i in range(8):
        brain.chat(f"Question {i}")
    assert len(brain.history) == 12


def test_hubspace_light_controller_with_mock_aioafero_bridge(tmp_path: Path) -> None:
    """Verify HubspaceLightController controls lights via aioafero bridge and never exposes credentials."""
    cfg = ToluConfig(base_dir=tmp_path)
    fake_light = SimpleNamespace(id="light_1", name="Desk Lamp")
    mock_lights_ctrl = MagicMock()
    mock_lights_ctrl.items = [fake_light]

    async def _async_noop(*args, **kwargs):
        return None

    mock_lights_ctrl.turn_on.side_effect = _async_noop
    mock_lights_ctrl.turn_off.side_effect = _async_noop
    mock_lights_ctrl.set_brightness.side_effect = _async_noop
    mock_lights_ctrl.set_rgb.side_effect = _async_noop

    mock_bridge = SimpleNamespace(lights=mock_lights_ctrl)
    controller = HubspaceLightController(cfg, bridge=mock_bridge)

    ok_off, msg_off = controller.turn_off()
    assert ok_off is True
    assert "off" in msg_off.lower()
    mock_lights_ctrl.turn_off.assert_called_once_with("light_1")

    ok_on, msg_on = controller.turn_on()
    assert ok_on is True
    assert "on" in msg_on.lower()

    ok_b, msg_b = controller.set_brightness(65)
    assert ok_b is True
    assert "65 percent" in msg_b

    ok_c, msg_c = controller.set_color("coral")
    assert ok_c is True
    assert "coral" in msg_c
    assert "***ENV_ONLY***" in repr(controller)


def test_piper_tts_sentence_streaming_and_envelope_playback() -> None:
    """Verify PiperTTS synthesizes via piper-tts 1.8+ synthesize_wav and streams multiple sentences with audio levels."""
    cfg = ToluConfig()
    fake_piper = MagicMock()
    fake_piper.config = SimpleNamespace(sample_rate=22050)

    def _fake_synthesize_wav(text, wav_file: wave.Wave_write, syn_config=None, **kwargs):
        samples = [int(6000 * math.sin(2.0 * math.pi * 300.0 * i / 22050.0)) for i in range(2205)]
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(22050)
        wav_file.writeframes(struct.pack(f"<{len(samples)}h", *samples))

    fake_piper.synthesize_wav.side_effect = _fake_synthesize_wav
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
    assert fake_piper.synthesize_wav.call_count == 2
    pw_play_calls = [c for c in mock_play.call_args_list if c.args and c.args[0][0] == "pw-play"]
    assert len(pw_play_calls) == 2
    assert len(levels) >= 1


def test_memory_monitor_and_diagnostics(tmp_path: Path) -> None:
    """Verify RAM memory reporter, thinking filler non-repetition, and `tolu --check` diagnostics."""
    stats = get_memory_stats()
    assert stats.system_total_mb >= 0.0
    report = format_memory_report()
    assert "[RAM] Tolu RSS:" in report

    cfg = load_config(CONFIG_PATH)
    cfg.base_dir = tmp_path
    mock_tts = MagicMock(spec=PiperTTS)
    mock_tts.synthesize.return_value = b"RIFF_FAKE_FILLER"
    assistant = ToluAssistant(config=cfg, tts=mock_tts)
    n_cached = assistant.pregenerate_thinking_fillers()
    assert n_cached == 4

    # Verify pick_thinking_filler never picks the same phrase twice in a row across 30 draws
    prev = None
    for _ in range(30):
        chosen, wav = assistant.pick_thinking_filler()
        assert chosen in cfg.assistant.thinking_ack_phrases
        assert chosen != prev
        assert wav == b"RIFF_FAKE_FILLER"
        prev = chosen

    items = collect_diagnostics(cfg)
    names = {i.name for i in items}
    assert "Microphone" in names
    assert "Speaker" in names
    assert "Faster-Whisper STT" in names
    assert "Piper TTS Voice" in names
    assert "Wake Word Model" in names


@pytest.mark.asyncio
async def test_end_to_end_assistant_pipeline_and_light_command(tmp_path: Path) -> None:
    """Verify full loop: 'Hey Tolu' -> question -> spoken reply with face animating, then light command."""
    cfg = load_config(CONFIG_PATH)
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
    mock_stt.transcribe.return_value = "Hey Tolu, how are you running?"

    mock_brain = MagicMock(spec=OllamaBrain)
    mock_brain.used_fallback_last_turn = False
    mock_brain.stream_chat.return_value = iter(["I'm running hundred percent locally on your Pi!"])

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
    mock_tts.speak.return_value = b"RIFF_FAKE_WAV"
    chimes_played: list[bytes] = []

    mock_lights = MagicMock(spec=HubspaceLightController)
    mock_lights.turn_off.return_value = (True, "Turned the lights off.")

    assistant = ToluAssistant(
        config=cfg,
        wake_word=mock_ww,
        stt=mock_stt,
        brain=mock_brain,
        tts=mock_tts,
        light_controller=mock_lights,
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

            # 1. Full voice interaction: Wake word -> STT -> Ollama -> Piper TTS
            await asyncio.to_thread(
                assistant.run,
                mic_stream=frames,
                serve_ui=False,
                max_interactions=1,
            )
            voice_timings = assistant.last_timings_ms
            assert "stop_talking_to_first_word_ms" in voice_timings
            assert voice_timings["stop_talking_to_first_word_ms"] >= 0.0

            # 2. Smart light command: "Tolu, lights off" -> Happy expression
            light_reply = await asyncio.to_thread(
                assistant.process_text_query,
                "Tolu, lights off",
                speak_reply=True,
            )
            assert light_reply == "Turned the lights off."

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
        assert "listening" in received_states
        assert "thinking" in received_states
        assert "speaking" in received_states
        assert "happy" in received_states
        speaking_pkts = [p for p in received_packets if p["state"] == "speaking"]
        assert any(p["reply"] == "I'm running hundred percent locally on your Pi!" for p in speaking_pkts)
    finally:
        assistant.ui.stop()


def test_pi_and_zima_brain_switching_warmup_fallback_and_latency_log(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify `pi` default, `.env` Zima override, `tolu brain zima|pi` warmup, Zima->Pi fallback log, and latency log."""
    env_file = tmp_path / ".env"
    env_file.write_text("ZIMA_OLLAMA_HOST=http://zima-box.internal:11434\n", encoding="utf-8")
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(CONFIG_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.delenv("ZIMA_OLLAMA_HOST", raising=False)

    cfg = load_config(cfg_file)
    assert cfg.llm.active_brain == "pi"
    assert cfg.llm.model == "llama3.2:1b"
    assert cfg.llm.brains["pi"] == "http://127.0.0.1:11434"
    assert cfg.llm.brains["zima"] == "http://zima-box.internal:11434"

    calls: list[tuple[str, dict]] = []
    zima_online = [True]

    class _FakeResp:
        def __init__(self, payload: dict):
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict:
            return self._payload

    class _FakeClient:
        def get(self, url: str):
            if "zima-box.internal" in url and not zima_online[0]:
                raise ConnectionError("Zima offline")
            return _FakeResp({"models": [{"name": "llama3.2:1b"}]})

        def post(self, url: str, json: dict):
            if "zima-box.internal" in url and not zima_online[0]:
                raise ConnectionError("Zima offline")
            calls.append((url, json))
            return _FakeResp(
                {
                    "message": {"content": "A server is a computer that provides services on a network."},
                    "eval_count": 14,
                    "eval_duration": 700_000_000,
                }
            )

    cfg.llm.stream = False
    running_brain = OllamaBrain(cfg, http_client=_FakeClient())  # type: ignore[arg-type]
    switcher_brain = OllamaBrain(cfg, http_client=_FakeClient())  # type: ignore[arg-type]

    assert running_brain.active_brain == "pi"

    # 1. Switch to Zima: warms llama3.2:1b immediately and running_brain hot-reloads data/brain.json
    active, ok, msg = switcher_brain.switch_brain("zima", pull_if_missing=True)
    assert active == "zima" and ok is True
    assert "zima-box.internal:11434" in msg
    assert calls[-1][0] == "http://zima-box.internal:11434/api/chat"
    assert calls[-1][1]["options"]["num_predict"] == 1

    assert running_brain.active_brain == "zima"
    reply_zima = running_brain.chat("Explain what a server is in two sentences")
    assert "server" in reply_zima.lower()
    assert running_brain.last_brain_used == "zima"
    assert running_brain.last_metrics["tokens_per_sec"] == pytest.approx(20.0)

    # 2. If Zima goes offline mid-session, Tolu falls back to Pi (127.0.0.1:11434) and logs it clearly
    zima_online[0] = False
    with caplog.at_level("WARNING"):
        reply_fb = running_brain.chat("Explain what a server is in two sentences")
    assert "server" in reply_fb.lower()
    assert running_brain.used_pi_fallback_last_turn is True
    assert running_brain.last_brain_used == "pi"
    assert calls[-1][0] == "http://127.0.0.1:11434/api/chat"
    assert any("falling back to Pi brain" in rec.message for rec in caplog.records)

    # 3. Switching to Zima while Zima is unreachable falls back to Pi and warms Pi
    caplog.clear()
    with caplog.at_level("WARNING"):
        active_fb, ok_fb, _ = switcher_brain.switch_brain("zima", pull_if_missing=True)
    assert active_fb == "pi" and ok_fb is False
    assert any("falling back to Pi brain" in rec.message for rec in caplog.records)

    # 4. Switch explicitly back to Pi
    active_pi, ok_pi, _ = switcher_brain.switch_brain("pi", pull_if_missing=False)
    assert active_pi == "pi" and ok_pi is True
    assert running_brain.active_brain == "pi"
