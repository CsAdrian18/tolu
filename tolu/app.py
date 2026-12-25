"""Main Tolu local AI voice assistant orchestrator (Voice Mode, `--text` CLI Mode, and `--check` Diagnostics)."""

from __future__ import annotations

import argparse
import logging
import random
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from tolu.audio import (
    AudioRecorderVAD,
    compute_rms_level,
    generate_cheerful_chime,
    play_wav_bytes,
    stop_playback,
)
from tolu.config import ToluConfig, ToluState, load_config
from tolu.diagnostics import print_diagnostics_report
from tolu.llm import OllamaBrain
from tolu.memory_monitor import format_memory_report, get_memory_stats
from tolu.router import FastIntentRouter
from tolu.server import ToluUIServer
from tolu.smart_light import HubspaceLightController
from tolu.storage import PersistentMemory, ToluStorage
from tolu.stt import FasterWhisperSTT, normalize_name_aliases
from tolu.tts import PiperTTS
from tolu.wake_word import WakeWordDetector

logger = logging.getLogger(__name__)


class ToluAssistant:
    """Coordinates Tolu's fast local pipeline:
    Wake Word / Push-to-Talk -> Chime & Silero VAD -> Faster-Whisper -> Fast Intent Router -> Streaming Ollama -> Streaming Piper TTS.
    """

    def __init__(
        self,
        config: ToluConfig,
        wake_word: Optional[WakeWordDetector] = None,
        recorder: Optional[AudioRecorderVAD] = None,
        stt: Optional[FasterWhisperSTT] = None,
        router: Optional[FastIntentRouter] = None,
        brain: Optional[OllamaBrain] = None,
        tts: Optional[PiperTTS] = None,
        storage: Optional[ToluStorage] = None,
        light_controller: Optional[HubspaceLightController] = None,
        ui_server: Optional[ToluUIServer] = None,
        chime_player: Callable[[bytes], None] = play_wav_bytes,
    ) -> None:
        self.config = config
        self.storage = storage or ToluStorage(
            config.resolve_path(config.router.db_path),
            todo_path=config.resolve_path(config.router.todo_file),
        )
        self.persistent_memory = PersistentMemory(config.resolve_path(config.assistant.memory_file))
        self.lights = light_controller or HubspaceLightController(config)
        self.wake_word = wake_word or WakeWordDetector(config)
        self.recorder = recorder or AudioRecorderVAD(config.audio)
        self.stt = stt or FasterWhisperSTT(config.stt)
        self.brain = brain or OllamaBrain(config, persistent_memory=self.persistent_memory)
        self.tts = tts or PiperTTS(config)
        self.router = router or FastIntentRouter(
            config=config,
            storage=self.storage,
            persistent_memory=self.persistent_memory,
            light_controller=self.lights,
            on_volume_change=self.tts.set_volume,
            on_stop_audio=self.tts.stop,
            on_play_music=self._play_music_file,
        )
        self._chime_player = chime_player
        self._chime_wav = generate_cheerful_chime(
            sample_rate=24000,
            volume=config.audio.chime_volume,
        )

        self.ui = ui_server or ToluUIServer(
            config=config,
            wake_phrase=self.wake_word.active_wake_phrase,
            using_custom_wake_word=self.wake_word.using_custom_model,
            on_command=self._handle_ui_command,
        )

        self._stop_event = threading.Event()
        self._manual_wake_event = threading.Event()
        self._state_history: List[ToluState] = [ToluState.IDLE]
        self._last_timings_ms: Dict[str, float] = {}
        self._startup_memory_report: str = ""
        self._thinking_filler_cache: Dict[str, bytes] = {}
        self._last_filler_phrase: Optional[str] = None

    @property
    def state_history(self) -> List[ToluState]:
        return list(self._state_history)

    @property
    def last_timings_ms(self) -> Dict[str, float]:
        return dict(self._last_timings_ms)

    @property
    def startup_memory_report(self) -> str:
        return self._startup_memory_report

    @property
    def thinking_filler_cache(self) -> Dict[str, bytes]:
        return dict(self._thinking_filler_cache)

    def pregenerate_thinking_fillers(self) -> int:
        """Pre-synthesize the 4 short thinking filler clips in the active voice so they play instantly."""
        phrases = list(self.config.assistant.thinking_ack_phrases or [])
        count = 0
        for phrase in phrases:
            clean = (phrase or "").strip()
            if not clean or clean in self._thinking_filler_cache:
                continue
            try:
                wav_bytes = self.tts.synthesize(clean)
                if wav_bytes:
                    self._thinking_filler_cache[clean] = wav_bytes
                    count += 1
            except Exception as exc:
                logger.debug("Could not pre-generate filler '%s': %s", clean, exc)
        return count

    def pick_thinking_filler(self) -> Tuple[str, bytes]:
        """Pick one random natural filler phrase, never repeating the same one twice in a row."""
        phrases = [p.strip() for p in (self.config.assistant.thinking_ack_phrases or []) if p.strip()]
        if not phrases:
            phrases = ["One sec.", "Let me think.", "Good question.", "Okay, give me a second."]
        candidates = [p for p in phrases if p != self._last_filler_phrase] or phrases
        chosen = random.choice(candidates)
        self._last_filler_phrase = chosen
        wav_bytes = self._thinking_filler_cache.get(chosen, b"")
        return chosen, wav_bytes

    def preload_models(self) -> str:
        """Preload STT, TTS, pre-generate thinking filler clips, warm up Ollama, and report RAM usage."""
        t0 = time.perf_counter()
        logger.info("Preloading local models once at startup (STT, TTS, thinking fillers, Ollama warm-up)...")
        self.wake_word.log_startup_status()
        self.stt.preload()
        self.tts.preload()
        n_fillers = self.pregenerate_thinking_fillers()
        self.brain.preload()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._startup_memory_report = format_memory_report()
        logger.info(
            "Model preloading complete in %.0f ms (%d filler clips cached). %s",
            elapsed_ms,
            n_fillers,
            self._startup_memory_report,
        )
        return self._startup_memory_report

    def _play_music_file(self, track_path: Path) -> None:
        if track_path.suffix.lower() == ".wav" and track_path.is_file():
            threading.Thread(
                target=play_wav_bytes,
                args=(track_path.read_bytes(),),
                kwargs={
                    "output_device": self.config.audio.output_device,
                    "volume": self.tts.volume,
                },
                daemon=True,
            ).start()

    def _refresh_hud_overlays(self) -> None:
        """Push active timers and upcoming reminders to connected UI clients."""
        try:
            timers = self.storage.list_active_timers()
            reminders = self.storage.list_reminders()
            self.ui.broadcast_state(timers=timers, reminders=reminders)
        except Exception as exc:
            logger.debug("HUD overlay update error: %s", exc)

    def _set_state(
        self,
        state: ToluState,
        *,
        level: float = 0.0,
        transcript: Optional[str] = None,
        reply: Optional[str] = None,
    ) -> None:
        self._state_history.append(state)
        self.ui.broadcast_state(
            state,
            level=level,
            transcript=transcript,
            reply=reply,
            timers=self.storage.list_active_timers(),
            reminders=self.storage.list_reminders(),
        )

    def _handle_ui_command(self, cmd: Dict[str, Any]) -> None:
        action = cmd.get("action")
        if action in ("simulate_wake", "push_to_talk"):
            self._manual_wake_event.set()
        elif action == "stop_audio":
            self.tts.stop()
        elif action == "set_sensitivity" and "sensitivity" in cmd:
            try:
                self.wake_word.set_sensitivity(float(cmd["sensitivity"]))
            except (TypeError, ValueError):
                pass
        elif action == "reset_memory":
            self.brain.reset_memory()
        elif action == "set_brain" and cmd.get("brain") in ("pi", "zima"):
            self.brain.switch_brain(str(cmd["brain"]))

    def play_wake_chime(self) -> None:
        """Play Tolu's short cheerful wake chime."""
        if self.config.audio.chime_enabled and self._chime_wav:
            try:
                self._chime_player(self._chime_wav)
            except Exception as exc:
                logger.warning("Wake chime playback failed: %s", exc)

    def _speak_safe(self, text: str) -> None:
        """Synthesize and play a reply safely without crashing if Piper is not installed yet."""
        if not text:
            return
        try:
            self.tts.speak(text, on_level=self.ui.update_level)
        except Exception as exc:
            logger.error("TTS playback error: %s", exc)

    def process_text_query(
        self,
        user_text: str,
        *,
        speak_reply: bool = True,
        timings: Optional[Dict[str, float]] = None,
        skip_router: bool = False,
        speech_end_ts: Optional[float] = None,
    ) -> str:
        """Route a text query through the Fast Intent Router first, falling back to streaming Ollama."""
        t_start = time.perf_counter()
        metrics = timings if timings is not None else {}
        first_word_ts: Optional[float] = None

        normalized = normalize_name_aliases(user_text, self.config.stt.name_aliases)
        if not normalized.strip():
            return ""

        self.ui.broadcast_state(ToluState.THINKING, level=0.0, transcript=normalized)

        # 1. Try Fast Intent Router (<50ms, zero LLM call) unless explicitly skipped
        if skip_router:
            route_res = None
            metrics["router_ms"] = 0.0
        else:
            t_route0 = time.perf_counter()
            route_res = self.router.route(normalized)
            metrics["router_ms"] = round((time.perf_counter() - t_route0) * 1000.0, 1)

        if route_res is not None and route_res.handled:
            reply_text = route_res.reply
            metrics["source"] = f"router:{route_res.skill}"  # type: ignore[assignment]
            metrics["llm_ms"] = 0.0

            if route_res.mood == "error":
                self._set_state(
                    ToluState.ERROR,
                    level=0.0,
                    transcript=normalized,
                    reply=reply_text,
                )
            else:
                self._set_state(
                    ToluState.SPEAKING,
                    level=0.0,
                    transcript=normalized,
                    reply=reply_text,
                )

            t_tts0 = time.perf_counter()
            if speak_reply and route_res.action != "stop":
                first_word_ts = time.perf_counter()
                self._speak_safe(reply_text)
            if route_res.mood == "happy":
                self._set_state(
                    ToluState.HAPPY,
                    level=0.0,
                    transcript=normalized,
                    reply=reply_text,
                )
            metrics["tts_ms"] = round((time.perf_counter() - t_tts0) * 1000.0, 1)
            metrics["total_turn_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
            if speech_end_ts is not None and first_word_ts is not None:
                stop_to_word_ms = round(max(0.0, (first_word_ts - speech_end_ts) * 1000.0), 1)
                metrics["stop_talking_to_first_word_ms"] = stop_to_word_ms
                logger.info(
                    "[LATENCY] source=router(%s) | stop_talking_to_first_word=%.0fms (%.2fs)",
                    route_res.skill,
                    stop_to_word_ms,
                    stop_to_word_ms / 1000.0,
                )
            self._last_timings_ms = dict(metrics)
            logger.info(
                "[TIMING] source=router(%s) | router=%.1fms | tts=%.1fms | total=%.1fms",
                route_res.skill,
                metrics["router_ms"],
                metrics["tts_ms"],
                metrics["total_turn_ms"],
            )
            return reply_text

        # 2. Fall back to Local Ollama LLM (with >2.5s pre-generated thinking filler & sentence streaming)
        t_llm0 = time.perf_counter()
        first_audio_ms: Optional[float] = None
        spoken_sentences: List[str] = []
        first_sentence_arrived = threading.Event()
        ack_timer: Optional[threading.Timer] = None

        if (
            speak_reply
            and self.config.assistant.thinking_ack_enabled
            and self.config.assistant.thinking_ack_delay_sec > 0
        ):
            def _play_thinking_ack() -> None:
                if not first_sentence_arrived.is_set():
                    ack_phrase, cached_wav = self.pick_thinking_filler()
                    logger.info(
                        "[FILLER] Reply taking > %.1fs; playing pre-generated filler '%s'",
                        self.config.assistant.thinking_ack_delay_sec,
                        ack_phrase,
                    )
                    if cached_wav:
                        try:
                            play_wav_bytes(
                                cached_wav,
                                on_level=self.ui.update_level,
                                output_device=self.config.audio.output_device,
                                volume=self.tts.volume,
                            )
                        except Exception as exc:
                            logger.debug("Pre-generated filler playback error: %s", exc)
                    else:
                        self._speak_safe(ack_phrase)

            ack_timer = threading.Timer(self.config.assistant.thinking_ack_delay_sec, _play_thinking_ack)
            ack_timer.daemon = True
            ack_timer.start()

        try:
            raw_sentence_iter = self.brain.stream_chat(normalized)

            def _tracked_sentences() -> Iterable[str]:
                for s in raw_sentence_iter:
                    first_sentence_arrived.set()
                    if ack_timer is not None:
                        ack_timer.cancel()
                    yield s

            sentence_iter = _tracked_sentences()

            if speak_reply and self.config.tts.stream_sentences:
                def _on_sentence(sent: str) -> None:
                    spoken_sentences.append(sent)
                    self.ui.broadcast_state(
                        ToluState.SPEAKING,
                        transcript=normalized,
                        reply=" ".join(spoken_sentences),
                    )

                def _on_first_audio() -> None:
                    nonlocal first_audio_ms, first_word_ts
                    now_ts = time.perf_counter()
                    first_word_ts = now_ts
                    first_audio_ms = round((now_ts - t_start) * 1000.0, 1)

                self._set_state(ToluState.SPEAKING, level=0.0, transcript=normalized, reply="...")
                try:
                    self.tts.speak_stream(
                        sentence_iter,
                        on_level=self.ui.update_level,
                        on_sentence_start=_on_sentence,
                        on_first_audio=_on_first_audio,
                    )
                except Exception as tts_exc:
                    logger.error("Streaming TTS failed (%s); collecting text response.", tts_exc)
                    for s in sentence_iter:
                        spoken_sentences.append(s)
                reply_text = " ".join(spoken_sentences).strip()
            else:
                reply_text = " ".join(s for s in sentence_iter if s).strip()
                metrics["llm_ms"] = round((time.perf_counter() - t_llm0) * 1000.0, 1)
                if reply_text:
                    self._set_state(
                        ToluState.SPEAKING,
                        level=0.0,
                        transcript=normalized,
                        reply=reply_text,
                    )
                    if speak_reply:
                        t_tts0 = time.perf_counter()
                        first_word_ts = t_tts0
                        self._speak_safe(reply_text)
                        first_audio_ms = round((time.perf_counter() - t_tts0) * 1000.0, 1)
        except Exception as llm_exc:
            first_sentence_arrived.set()
            if ack_timer is not None:
                ack_timer.cancel()
            logger.error("LLM error: %s", llm_exc)
            reply_text = self.config.assistant.fallback_error_reply
            self._set_state(
                ToluState.ERROR,
                level=0.0,
                transcript=normalized,
                reply=reply_text,
            )
            if speak_reply:
                self._speak_safe(reply_text)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
        metrics["first_audio_ms"] = first_audio_ms if first_audio_ms is not None else total_ms
        metrics["total_turn_ms"] = total_ms
        raw_brain_used = getattr(self.brain, "last_brain_used", None)
        brain_used = raw_brain_used if isinstance(raw_brain_used, str) and raw_brain_used else "pi"
        model_used = self.config.llm.fallback_model if self.brain.used_fallback_last_turn else self.config.llm.model
        metrics["source"] = f"ollama:{brain_used}:{model_used}"  # type: ignore[assignment]
        if speech_end_ts is not None:
            word_ts = first_word_ts if first_word_ts is not None else time.perf_counter()
            stop_to_word_ms = round(max(0.0, (word_ts - speech_end_ts) * 1000.0), 1)
            metrics["stop_talking_to_first_word_ms"] = stop_to_word_ms
            logger.info(
                "[LATENCY] brain=%s | stop_talking_to_first_word=%.0fms (%.2fs)",
                brain_used,
                stop_to_word_ms,
                stop_to_word_ms / 1000.0,
            )
        self._last_timings_ms = dict(metrics)
        logger.info(
            "[TIMING] source=ollama(%s:%s) | router=%.1fms | first_audio=%.1fms | total=%.1fms",
            brain_used,
            model_used,
            metrics.get("router_ms", 0.0),
            metrics["first_audio_ms"],
            total_ms,
        )
        return reply_text

    def handle_wake_interaction(
        self,
        frame_stream: Optional[Iterable[bytes]] = None,
    ) -> Optional[str]:
        """Execute one full voice interaction after wake word or push-to-talk:
        Chime -> Listen until silence (VAD) -> Transcribe (faster-whisper) -> Fast Router / Ollama -> Piper TTS.
        """
        timings: Dict[str, float] = {}
        try:
            # 1. Play cheerful wake chime
            t_chime0 = time.perf_counter()
            self.play_wake_chime()
            timings["chime_ms"] = round((time.perf_counter() - t_chime0) * 1000.0, 1)

            # 2. Record until silence (VAD) while streaming live mic level to UI
            self._set_state(ToluState.LISTENING, level=0.0, transcript="Listening...", reply="")
            raw_stream = frame_stream if frame_stream is not None else self.recorder.iter_mic_frames()
            last_speech_ts: Optional[float] = None

            def _track_speech_end(src: Iterable[bytes]) -> Iterable[bytes]:
                nonlocal last_speech_ts
                for frm in src:
                    if frm:
                        rms, _ = compute_rms_level(frm)
                        if rms >= self.config.audio.vad_speech_rms_threshold:
                            last_speech_ts = time.perf_counter()
                    yield frm

            t_vad0 = time.perf_counter()
            wav_bytes = self.recorder.record_from_frames(
                _track_speech_end(raw_stream),
                on_level=self.ui.update_level,
            )
            t_vad_done = time.perf_counter()
            timings["record_ms"] = round((t_vad_done - t_vad0) * 1000.0, 1)
            speech_end_ts = last_speech_ts if last_speech_ts is not None else t_vad_done
            if not wav_bytes:
                logger.info("No speech detected during listening window.")
                self._set_state(ToluState.IDLE, level=0.0, transcript="")
                return None

            # 3. Transcribe speech locally with faster-whisper
            self._set_state(ToluState.THINKING, level=0.0, transcript="Transcribing...")
            t_stt0 = time.perf_counter()
            try:
                user_text = self.stt.transcribe(wav_bytes)
            except Exception as stt_exc:
                logger.error("STT transcription error: %s", stt_exc)
                fallback = self.config.assistant.fallback_error_reply
                self._set_state(ToluState.ERROR, level=0.0, reply=fallback)
                self._speak_safe(fallback)
                return fallback

            timings["stt_ms"] = round((time.perf_counter() - t_stt0) * 1000.0, 1)
            if not user_text or not user_text.strip():
                fallback = self.config.assistant.fallback_error_reply
                self._set_state(ToluState.ERROR, level=0.0, transcript="", reply=fallback)
                self._speak_safe(fallback)
                return None

            logger.info("[STT] (%.0fms) Heard: %s", timings["stt_ms"], user_text)

            # 4. Route through Fast Intent Router -> Ollama -> Piper TTS
            reply_text = self.process_text_query(
                user_text,
                speak_reply=True,
                timings=timings,
                speech_end_ts=speech_end_ts,
            )
            return reply_text
        except Exception as exc:
            logger.error("Unexpected error during voice interaction: %s", exc)
            fallback = self.config.assistant.fallback_error_reply
            self._set_state(ToluState.ERROR, level=0.0, reply=fallback)
            self._speak_safe(fallback)
            return fallback
        finally:
            self._set_state(ToluState.IDLE, level=0.0)

    def _start_timer_and_reminder_daemon(self) -> None:
        """Background thread that updates UI timer countdowns every second and announces expired timers/reminders."""
        def _worker() -> None:
            while not self._stop_event.wait(timeout=1.0):
                try:
                    expired_timers = self.storage.pop_expired_timers()
                    for t in expired_timers:
                        msg = f"Heads up! Your {t['label']} is done!"
                        logger.info("[TIMER EXPIRED] %s", msg)
                        self.play_wake_chime()
                        self._set_state(ToluState.HAPPY, reply=msg)
                        self._speak_safe(msg)
                        self._set_state(ToluState.IDLE)

                    due_reminders = self.storage.pop_due_reminders()
                    for r in due_reminders:
                        msg = f"Reminder: {r['text']}."
                        logger.info("[REMINDER DUE] %s", msg)
                        self.play_wake_chime()
                        self._set_state(ToluState.HAPPY, reply=msg)
                        self._speak_safe(msg)
                        self._set_state(ToluState.IDLE)

                    self._refresh_hud_overlays()
                except Exception as exc:
                    logger.debug("Timer daemon tick error: %s", exc)

        threading.Thread(target=_worker, name="tolu-timer-daemon", daemon=True).start()

    def _start_windows_spacebar_listener(self) -> None:
        """Listen for SPACEBAR press in Windows terminal as a backup Push-to-Talk trigger."""
        if not self.config.wake_word.push_to_talk_spacebar or sys.platform != "win32":
            return

        def _kb_worker() -> None:
            try:
                import msvcrt
            except ImportError:
                return
            while not self._stop_event.is_set():
                try:
                    if msvcrt.kbhit():
                        ch = msvcrt.getch()
                        if ch == b" ":
                            logger.info("[PUSH-TO-TALK] Spacebar pressed — listening!")
                            self._manual_wake_event.set()
                        elif ch in (b"q", b"Q"):
                            logger.info("Quit key pressed.")
                            self.stop()
                            break
                except Exception:
                    break
                time.sleep(0.05)

        threading.Thread(target=_kb_worker, name="tolu-spacebar-ptt", daemon=True).start()

    def stop(self) -> None:
        """Signal the assistant loop to stop."""
        self._stop_event.set()
        stop_playback()

    def run(
        self,
        mic_stream: Optional[Iterable[bytes]] = None,
        serve_ui: bool = True,
        max_interactions: Optional[int] = None,
    ) -> None:
        """Run Tolu's continuous local wake-word + push-to-talk listening loop."""
        self._stop_event.clear()

        if self.config.assistant.preload_models and mic_stream is None:
            self.preload_models()
        else:
            self._startup_memory_report = format_memory_report()
            logger.info("%s", self._startup_memory_report)

        if serve_ui:
            self.ui.start(serve_http=True)
            logger.info(
                "Tolu UI running at http://%s:%d (WebSocket ws://%s:%d) — Wake phrase: '%s' (backup key: SPACEBAR)",
                self.config.ui.http_host,
                self.ui.http_port,
                self.config.ui.ws_host,
                self.ui.ws_port,
                self.wake_word.active_wake_phrase,
            )

        self._start_timer_and_reminder_daemon()
        if mic_stream is None:
            self._start_windows_spacebar_listener()

        self._set_state(ToluState.IDLE, level=0.0)
        interactions_count = 0
        frames = iter(mic_stream if mic_stream is not None else self.recorder.iter_mic_frames())

        try:
            while not self._stop_event.is_set():
                if self._manual_wake_event.is_set():
                    self._manual_wake_event.clear()
                    self.handle_wake_interaction(frame_stream=frames)
                    interactions_count += 1
                    if max_interactions is not None and interactions_count >= max_interactions:
                        break
                    continue

                try:
                    frame = next(frames)
                except StopIteration:
                    break

                t_ww0 = time.perf_counter()
                try:
                    triggered, _score = self.wake_word.process_frame(frame)
                except Exception as ww_exc:
                    logger.warning("Wake word error (%s); waiting for Spacebar/UI Push-to-Talk.", ww_exc)
                    time.sleep(0.1)
                    continue

                if triggered:
                    wake_ms = (time.perf_counter() - t_ww0) * 1000.0
                    logger.info("[WAKE] Detected '%s' (frame check %.1fms)", self.wake_word.active_wake_phrase, wake_ms)
                    self.handle_wake_interaction(frame_stream=frames)
                    interactions_count += 1
                    if max_interactions is not None and interactions_count >= max_interactions:
                        break
        finally:
            if serve_ui:
                self.ui.stop()

    def run_text_cli(self, speak_replies: bool = False) -> None:
        """Interactive terminal chat mode (`tolu --text`) with no microphone required."""
        print("=" * 70)
        print(f"  {self.config.assistant.name} ({self.config.assistant.pronouns}) — Interactive Text Mode (`tolu --text`)")
        print(f"  {format_memory_report()}")
        print("  Type any command or question (or 'exit' / 'quit' to leave).")
        print("=" * 70)

        while True:
            try:
                user_input = input("\nYou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit", ":q"):
                print("Tolu > Catch you later!")
                break

            timings: Dict[str, float] = {}
            reply = self.process_text_query(
                user_input,
                speak_reply=speak_replies,
                timings=timings,
            )
            src = timings.get("source", f"ollama:{self.config.llm.model}")
            total_ms = timings.get("total_turn_ms", 0.0)
            print(f"Tolu > {reply}")
            print(f"       [{src} | {total_ms:.1f} ms]")


def build_tolu(config_path: str | Path = "config.yaml") -> ToluAssistant:
    """Load config.yaml and instantiate ToluAssistant."""
    cfg = load_config(config_path)
    return ToluAssistant(config=cfg)


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point supporting `tolu`, `tolu --text`, `tolu --check`, and `tolu brain [pi|zima]`."""
    parser = argparse.ArgumentParser(description="Tolu: Fast Local-First AI Voice Companion")
    parser.add_argument(
        "command",
        nargs="?",
        choices=["brain"],
        help="Optional subcommand (`tolu brain pi` or `tolu brain zima`)",
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="Brain target for `tolu brain`: `pi`, `zima`, or `status`",
    )
    parser.add_argument(
        "-c",
        "--config",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Run Tolu in interactive terminal text mode (no microphone required)",
    )
    parser.add_argument(
        "--speak",
        action="store_true",
        help="When using --text mode, also speak Tolu's replies aloud via Piper TTS",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run system diagnostics (mic, speaker, Ollama, models, Piper voice, wake word) and print fix commands",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = load_config(args.config)
    if args.command == "brain":
        brain = OllamaBrain(cfg)
        target = (args.target or "status").strip().lower()
        if target in ("status", ""):
            active = brain.active_brain
            print(f"Active brain: {active} ({brain.get_brain_host(active) or 'unconfigured'}) | model: {cfg.llm.model}")
            return
        if target not in ("pi", "zima"):
            parser.error("Usage: tolu brain [pi|zima|status]")
        active, ok, msg = brain.switch_brain(target, pull_if_missing=True)
        print(msg)
        if target == "zima" and not ok:
            sys.exit(0)
        return

    if args.check:
        sys.exit(print_diagnostics_report(cfg))

    assistant = ToluAssistant(config=cfg)
    if args.text:
        assistant.run_text_cli(speak_replies=args.speak)
    else:
        assistant.run()


if __name__ == "__main__":
    main()
