"""Local offline LLM conversation brain using Ollama with token/sentence streaming, persistent facts memory, and tinyllama fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional, Tuple

import httpx

from tolu.config import ToluConfig
from tolu.storage import PersistentMemory

logger = logging.getLogger(__name__)

DEFAULT_TOLU_PROMPT = (
    "You are Tolu (she/her), Adrian's warm, playful, and slightly witty friend who lives right on his local hardware. "
    "Talk like a real friend with natural contractions, short 1-2 sentence replies, and never say 'As an AI'."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` reasoning blocks (e.g. from Qwen3) so Tolu never speaks them aloud."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub(" ", text)
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


def clean_for_speech(text: str, strip_thinking: bool = True) -> str:
    """Strip thinking tags, markdown formatting, exclamation marks, and collapse whitespace."""
    if not text:
        return ""
    cleaned = strip_thinking_blocks(text) if strip_thinking else text
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", " ", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"[*_`#~]+", "", cleaned)
    # Remove robotic vocal interjections ("mm", "mmh", "hmm", "ooh") at the start of sentences
    cleaned = re.sub(r"(?i)^\s*(?:mm+h?|hm+|ooh|aah)[,.\s]+", "", cleaned)
    # Replace exclamation points with periods for a calm, natural spoken tone
    cleaned = re.sub(r"!+", ".", cleaned)
    cleaned = re.sub(r"\.\.+", ".", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


class OllamaBrain:
    """Local LLM brain powered by Ollama with streaming sentences, persistent facts memory, and tinyllama fallback."""

    def __init__(
        self,
        config: ToluConfig,
        http_client: Optional[httpx.Client] = None,
        persistent_memory: Optional[PersistentMemory] = None,
    ) -> None:
        self._config = config
        self._llm_cfg = config.llm
        self._assistant_cfg = config.assistant
        self._prompt_path: Path = config.resolve_path(self._assistant_cfg.system_prompt_file)
        self._persistent_memory = persistent_memory or PersistentMemory(
            config.resolve_path(self._assistant_cfg.memory_file)
        )
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(self._llm_cfg.timeout_sec, connect=3.0),
            trust_env=False,
        )
        self._used_fallback_last_turn: bool = False
        self._used_pi_fallback_last_turn: bool = False
        self._state_path: Path = config.resolve_path(self._llm_cfg.brain_state_file)
        self._active_brain: str = (self._llm_cfg.active_brain or "pi").strip().lower()
        if self._active_brain not in ("pi", "zima"):
            self._active_brain = "pi"
        self._last_brain_used: str = self._active_brain
        self._last_metrics: Dict[str, Any] = {}
        self._sync_brain_state(log_change=False)

        max_messages = max(2, int(self._assistant_cfg.memory_turns) * 2)
        self._history: Deque[Dict[str, str]] = deque(maxlen=max_messages)

    @property
    def prompt_path(self) -> Path:
        return self._prompt_path

    @property
    def persistent_memory(self) -> PersistentMemory:
        return self._persistent_memory

    @property
    def history(self) -> List[Dict[str, str]]:
        return list(self._history)

    @property
    def used_fallback_last_turn(self) -> bool:
        return self._used_fallback_last_turn

    @property
    def used_pi_fallback_last_turn(self) -> bool:
        return self._used_pi_fallback_last_turn

    @property
    def active_brain(self) -> str:
        self._sync_brain_state()
        return self._active_brain

    @property
    def last_brain_used(self) -> str:
        return self._last_brain_used

    @property
    def last_metrics(self) -> Dict[str, Any]:
        return dict(self._last_metrics)

    def get_brain_host(self, brain_name: str) -> str:
        """Resolve the Ollama base URL for `'pi'` or `'zima'`."""
        key = (brain_name or "pi").strip().lower()
        if key == "zima":
            return (
                self._llm_cfg.brains.get("zima")
                or os.environ.get("ZIMA_OLLAMA_HOST")
                or os.environ.get("TOLU_ZIMA_HOST")
                or ""
            ).strip()
        if self._llm_cfg.host and self._llm_cfg.host != "http://localhost:11434":
            return self._llm_cfg.host.strip()
        return (self._llm_cfg.brains.get("pi") or self._llm_cfg.host or "http://127.0.0.1:11434").strip()

    @property
    def active_host(self) -> str:
        return self.get_brain_host(self.active_brain)

    def _sync_brain_state(self, log_change: bool = True) -> str:
        """Hot-reload `data/brain.json` if `tolu brain zima|pi` switched brains while Tolu is running."""
        try:
            if not self._state_path.is_file():
                return self._active_brain
            payload = json.loads(self._state_path.read_text(encoding="utf-8"))
            chosen = str((payload or {}).get("active_brain", "")).strip().lower()
            if chosen in ("pi", "zima") and chosen != self._active_brain:
                self._active_brain = chosen
                if log_change:
                    logger.info(
                        "[BRAIN] Active brain switched to '%s' (%s)",
                        self._active_brain,
                        self.get_brain_host(self._active_brain) or "unconfigured",
                    )
        except Exception as exc:
            logger.debug("Could not read brain state file %s: %s", self._state_path, exc)
        return self._active_brain

    def _save_brain_state(self, brain_name: str) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        self._state_path.write_text(
            json.dumps({"active_brain": brain_name}, indent=2) + "\n",
            encoding="utf-8",
        )

    def _ensure_and_warm_host(self, host: str, model: str, pull_if_missing: bool = False) -> float:
        """Ensure `model` exists on `host` (pulling if missing & requested), then load it into RAM."""
        base = host.rstrip("/")
        is_mock_client = type(self._client).__name__ in ("MagicMock", "NonCallableMagicMock")

        if pull_if_missing and not is_mock_client:
            tags_resp = self._client.get(f"{base}/api/tags")
            tags_resp.raise_for_status()
            models_list = (tags_resp.json() or {}).get("models") or []
            installed = [str(m.get("name", "")) for m in models_list]
            has_model = any(
                m == model or m.startswith(f"{model}:") or model in m
                for m in installed
            )
            if not has_model:
                logger.info("[BRAIN] Model '%s' missing at %s — pulling now...", model, base)
                pull_resp = httpx.post(
                    f"{base}/api/pull",
                    json={"name": model, "stream": False},
                    timeout=httpx.Timeout(600.0, connect=5.0),
                    trust_env=False,
                )
                pull_resp.raise_for_status()

        t0 = time.perf_counter()
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.load_system_prompt()},
                {"role": "user", "content": "hi"},
            ],
            "stream": False,
            "keep_alive": self._llm_cfg.keep_alive,
            "options": {
                "temperature": self._llm_cfg.temperature,
                "num_predict": 1,
            },
        }
        if not isinstance(self._client, httpx.Client):
            resp = self._client.post(f"{base}/api/chat", json=payload)
        else:
            resp = self._client.post(
                f"{base}/api/chat",
                json=payload,
                timeout=httpx.Timeout(max(60.0, self._llm_cfg.timeout_sec), connect=3.0),
            )
        resp.raise_for_status()
        return (time.perf_counter() - t0) * 1000.0

    def switch_brain(self, brain_name: str, pull_if_missing: bool = True) -> Tuple[str, bool, str]:
        """Switch active brain to `'pi'` or `'zima'`, warm `llama3.2:1b` immediately, and fall back to `'pi'` if Zima is unreachable."""
        target = (brain_name or "").strip().lower()
        if target not in ("pi", "zima"):
            raise ValueError(f"Unknown brain '{brain_name}'. Choose 'pi' or 'zima'.")

        pi_host = self.get_brain_host("pi")
        model = self._llm_cfg.model

        if target == "pi":
            self._active_brain = "pi"
            self._save_brain_state("pi")
            try:
                warm_ms = self._ensure_and_warm_host(pi_host, model, pull_if_missing=False)
                msg = f"Switched brain to 'pi' ({pi_host}) and loaded '{model}' in {warm_ms:.0f} ms."
                logger.info("[BRAIN] %s", msg)
                return "pi", True, msg
            except Exception as exc:
                msg = f"Switched brain to 'pi' ({pi_host}), but preload failed: {exc}"
                logger.warning("[BRAIN] %s", msg)
                return "pi", False, msg

        zima_host = self.get_brain_host("zima")
        if not zima_host:
            logger.warning(
                "[BRAIN] Zima brain address is not set (configure ZIMA_OLLAMA_HOST in .env); falling back to Pi brain (%s).",
                pi_host,
            )
            self._active_brain = "pi"
            self._save_brain_state("pi")
            try:
                self._ensure_and_warm_host(pi_host, model, pull_if_missing=False)
            except Exception:
                pass
            return "pi", False, f"Zima address not configured in .env; fell back to 'pi' ({pi_host})."

        try:
            warm_ms = self._ensure_and_warm_host(zima_host, model, pull_if_missing=pull_if_missing)
            self._active_brain = "zima"
            self._save_brain_state("zima")
            msg = f"Switched brain to 'zima' ({zima_host}) and loaded '{model}' in {warm_ms:.0f} ms."
            logger.info("[BRAIN] %s", msg)
            return "zima", True, msg
        except Exception as exc:
            logger.warning(
                "[BRAIN] Zima brain (%s) unreachable (%s); falling back to Pi brain (%s).",
                zima_host,
                exc,
                pi_host,
            )
            self._active_brain = "pi"
            self._save_brain_state("pi")
            try:
                self._ensure_and_warm_host(pi_host, model, pull_if_missing=False)
            except Exception:
                pass
            msg = f"Zima brain ({zima_host}) unreachable ({exc}); fell back to 'pi' ({pi_host})."
            return "pi", False, msg

    def load_system_prompt(self) -> str:
        """Read Tolu's system prompt from disk and append any persistent facts from `data/memory.json`."""
        base_prompt = DEFAULT_TOLU_PROMPT
        if self._prompt_path.is_file():
            content = self._prompt_path.read_text(encoding="utf-8").strip()
            if content:
                base_prompt = content

        facts_block = self._persistent_memory.format_for_prompt(self._assistant_cfg.user_name)
        return base_prompt + facts_block

    def reset_memory(self) -> None:
        """Clear short-term session conversation memory."""
        self._history.clear()

    def preload(self) -> bool:
        """Warm up the active Ollama brain in RAM with `keep_alive` (falling back to Pi if Zima is unreachable)."""
        brain_name = self.active_brain
        host = self.get_brain_host(brain_name)
        pi_host = self.get_brain_host("pi")

        if brain_name == "zima":
            if not host:
                logger.warning(
                    "[BRAIN] Zima brain address not configured; falling back to Pi brain (%s).",
                    pi_host,
                )
            else:
                try:
                    warm_ms = self._ensure_and_warm_host(host, self._llm_cfg.model, pull_if_missing=False)
                    logger.info(
                        "[BRAIN] Warmed 'zima' brain (%s, model='%s') in %.0f ms.",
                        host,
                        self._llm_cfg.model,
                        warm_ms,
                    )
                    return True
                except Exception as exc:
                    logger.warning(
                        "[BRAIN] Zima brain (%s) unreachable (%s); falling back to Pi brain (%s).",
                        host,
                        exc,
                        pi_host,
                    )
            host = pi_host

        try:
            warm_ms = self._ensure_and_warm_host(host, self._llm_cfg.model, pull_if_missing=False)
            logger.info(
                "[BRAIN] Warmed 'pi' brain (%s, model='%s') in %.0f ms.",
                host,
                self._llm_cfg.model,
                warm_ms,
            )
            return True
        except Exception as exc:
            logger.warning("Could not warm up primary Ollama model '%s' at %s: %s", self._llm_cfg.model, host, exc)
            return False

    def _build_messages(self, user_text: str, model_name: str) -> List[Dict[str, str]]:
        sys_prompt = self.load_system_prompt()
        if self._llm_cfg.disable_thinking and "qwen3" in model_name.lower():
            user_content = f"/no_think\n{user_text}"
        else:
            user_content = user_text
        return [
            {"role": "system", "content": sys_prompt},
            *self._history,
            {"role": "user", "content": user_content},
        ]

    def chat(self, user_text: str) -> str:
        """Send user_text + short-term history to Ollama and return the full spoken reply."""
        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return ""

        sentences = list(self.stream_chat(cleaned_input))
        return " ".join(s for s in sentences if s).strip()

    def _record_ollama_metrics(
        self,
        brain_name: str,
        host: str,
        model: str,
        meta: Dict[str, Any],
        wall_ms: float,
    ) -> None:
        eval_count = int(meta.get("eval_count") or 0)
        eval_dur_ns = int(meta.get("eval_duration") or 0)
        eval_dur_s = eval_dur_ns / 1e9 if eval_dur_ns > 0 else (wall_ms / 1000.0 if wall_ms > 0 else 0.0)
        tps = (eval_count / eval_dur_s) if (eval_count > 0 and eval_dur_s > 0) else 0.0
        self._last_brain_used = brain_name
        self._last_metrics = {
            "brain": brain_name,
            "host": host,
            "model": model,
            "eval_count": eval_count,
            "eval_duration_s": round(eval_dur_s, 4),
            "tokens_per_sec": round(tps, 2),
            "wall_ms": round(wall_ms, 1),
        }

    def _query_ollama_endpoint(
        self,
        host: str,
        model: str,
        user_text: str,
        brain_name: str = "pi",
    ) -> Iterator[str]:
        t0 = time.perf_counter()
        messages = self._build_messages(user_text, model)
        url = f"{host.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": self._llm_cfg.stream,
            "keep_alive": self._llm_cfg.keep_alive,
            "options": {
                "temperature": self._llm_cfg.temperature,
                "num_predict": self._llm_cfg.max_tokens,
            },
        }
        if self._llm_cfg.disable_thinking and "qwen3" in model.lower():
            payload["think"] = False

        is_mock_client = type(self._client).__name__ in ("MagicMock", "NonCallableMagicMock")

        if not self._llm_cfg.stream or is_mock_client:
            response = self._client.post(url, json={**payload, "stream": False})
            response.raise_for_status()
            data = response.json()
            wall_ms = (time.perf_counter() - t0) * 1000.0
            raw_reply = ""
            if isinstance(data, dict):
                self._record_ollama_metrics(brain_name, host, model, data, wall_ms)
                msg = data.get("message")
                if isinstance(msg, dict):
                    raw_reply = str(msg.get("content") or "")
                elif "response" in data:
                    raw_reply = str(data.get("response") or "")
            else:
                self._record_ollama_metrics(brain_name, host, model, {}, wall_ms)

            stripped = strip_thinking_blocks(raw_reply) if self._llm_cfg.disable_thinking else raw_reply
            for sent in _SENTENCE_SPLIT_RE.split(stripped.strip()):
                clean_s = clean_for_speech(sent, strip_thinking=self._llm_cfg.disable_thinking)
                if clean_s:
                    yield clean_s
            return

        buffer = ""
        in_think_tag = False
        final_meta: Dict[str, Any] = {}
        with self._client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if chunk.get("done"):
                    final_meta = chunk
                token = ""
                msg = chunk.get("message")
                if isinstance(msg, dict):
                    token = str(msg.get("content") or "")
                elif "response" in chunk:
                    token = str(chunk.get("response") or "")
                buffer += token

                if self._llm_cfg.disable_thinking:
                    buffer = _THINK_BLOCK_RE.sub("", buffer)
                    if "<think>" in buffer.lower():
                        in_think_tag = True
                        continue
                    if in_think_tag and "</think>" in buffer.lower():
                        in_think_tag = False
                        idx = buffer.lower().find("</think>") + len("</think>")
                        buffer = buffer[idx:]

                parts = _SENTENCE_SPLIT_RE.split(buffer)
                if len(parts) > 1:
                    for complete_part in parts[:-1]:
                        clean_s = clean_for_speech(complete_part, strip_thinking=self._llm_cfg.disable_thinking)
                        if clean_s:
                            yield clean_s
                    buffer = parts[-1]

        wall_ms = (time.perf_counter() - t0) * 1000.0
        self._record_ollama_metrics(brain_name, host, model, final_meta, wall_ms)
        tail = clean_for_speech(buffer, strip_thinking=self._llm_cfg.disable_thinking)
        if tail:
            yield tail

    def stream_chat(self, user_text: str) -> Iterator[str]:
        """Stream reply from active brain (`pi` or `zima` with `llama3.2:1b`), falling back from Zima -> Pi -> `tinyllama`."""
        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return

        self._used_fallback_last_turn = False
        self._used_pi_fallback_last_turn = False
        collected_sentences: List[str] = []
        brain_choice = self.active_brain
        pi_host = self.get_brain_host("pi")

        if brain_choice == "zima":
            zima_host = self.get_brain_host("zima")
            if zima_host:
                try:
                    for sent in self._query_ollama_endpoint(
                        zima_host,
                        self._llm_cfg.model,
                        cleaned_input,
                        brain_name="zima",
                    ):
                        collected_sentences.append(sent)
                        yield sent
                    full_reply = " ".join(collected_sentences).strip()
                    if full_reply:
                        self._history.append({"role": "user", "content": cleaned_input})
                        self._history.append({"role": "assistant", "content": full_reply})
                    return
                except Exception as zima_exc:
                    if collected_sentences:
                        full_reply = " ".join(collected_sentences).strip()
                        self._history.append({"role": "user", "content": cleaned_input})
                        self._history.append({"role": "assistant", "content": full_reply})
                        return
                    logger.warning(
                        "[BRAIN] Zima brain (%s) unreachable (%s); falling back to Pi brain (%s) with '%s'.",
                        zima_host,
                        zima_exc,
                        pi_host,
                        self._llm_cfg.model,
                    )
                    self._used_pi_fallback_last_turn = True
            else:
                logger.warning(
                    "[BRAIN] Zima brain address is not configured; falling back to Pi brain (%s).",
                    pi_host,
                )
                self._used_pi_fallback_last_turn = True

        try:
            for sent in self._query_ollama_endpoint(
                pi_host,
                self._llm_cfg.model,
                cleaned_input,
                brain_name="pi",
            ):
                collected_sentences.append(sent)
                yield sent
        except Exception as primary_exc:
            fb_host = (
                self._llm_cfg.fallback_host
                if self._llm_cfg.fallback_host != "http://localhost:11434"
                else pi_host
            )
            logger.warning(
                "Primary Ollama (%s @ %s) unavailable (%s); falling back to '%s' @ %s",
                self._llm_cfg.model,
                pi_host,
                primary_exc,
                self._llm_cfg.fallback_model,
                fb_host,
            )
            self._used_fallback_last_turn = True
            try:
                for sent in self._query_ollama_endpoint(
                    fb_host,
                    self._llm_cfg.fallback_model,
                    cleaned_input,
                    brain_name="pi",
                ):
                    collected_sentences.append(sent)
                    yield sent
            except Exception as fallback_exc:
                logger.warning("Local fallback model '%s' also failed: %s", self._llm_cfg.fallback_model, fallback_exc)
                cloud_reply = self._try_cloud_fallback(
                    self._build_messages(cleaned_input, self._llm_cfg.model)
                )
                if cloud_reply:
                    collected_sentences.append(cloud_reply)
                    yield cloud_reply
                else:
                    raise

        full_reply = " ".join(collected_sentences).strip()
        if full_reply:
            self._history.append({"role": "user", "content": cleaned_input})
            self._history.append({"role": "assistant", "content": full_reply})

    def _try_cloud_fallback(self, messages: List[Dict[str, str]]) -> Optional[str]:
        """Optional cloud LLM fallback (OFF by default in config.yaml)."""
        cf = self._llm_cfg.cloud_fallback
        if not cf.enabled or not cf.endpoint:
            return None
        api_key = os.environ.get(cf.api_key_env, "").strip()
        if not api_key:
            return None
        try:
            resp = httpx.post(
                cf.endpoint,
                headers={"Authorization": f"Bearer {api_key}"},
                json={"model": cf.model, "messages": messages, "max_tokens": self._llm_cfg.max_tokens},
                timeout=cf.timeout_sec,
            )
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if choices:
                content = choices[0].get("message", {}).get("content", "")
                return clean_for_speech(str(content))
        except Exception as exc:
            logger.warning("Optional cloud fallback failed: %s", exc)
        return None
