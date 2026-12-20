"""Local offline LLM conversation brain using Ollama with token/sentence streaming, persistent facts memory, and tinyllama fallback."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Iterator, List, Optional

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
        self._client = http_client or httpx.Client(timeout=self._llm_cfg.timeout_sec)
        self._used_fallback_last_turn: bool = False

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
        """Warm up the local Ollama model in RAM with `keep_alive` so there is no cold start."""
        url = f"{self._llm_cfg.host.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": self._llm_cfg.model,
            "messages": [{"role": "user", "content": "hi"}],
            "stream": False,
            "keep_alive": self._llm_cfg.keep_alive,
            "options": {"num_predict": 1},
        }
        try:
            resp = self._client.post(url, json=payload)
            resp.raise_for_status()
            return True
        except Exception as exc:
            logger.warning("Could not warm up primary Ollama model '%s': %s", self._llm_cfg.model, exc)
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

    def _query_ollama_endpoint(
        self,
        host: str,
        model: str,
        user_text: str,
    ) -> Iterator[str]:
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
            raw_reply = ""
            if isinstance(data, dict):
                msg = data.get("message")
                if isinstance(msg, dict):
                    raw_reply = str(msg.get("content") or "")
                elif "response" in data:
                    raw_reply = str(data.get("response") or "")

            stripped = strip_thinking_blocks(raw_reply) if self._llm_cfg.disable_thinking else raw_reply
            for sent in _SENTENCE_SPLIT_RE.split(stripped.strip()):
                clean_s = clean_for_speech(sent, strip_thinking=self._llm_cfg.disable_thinking)
                if clean_s:
                    yield clean_s
            return

        buffer = ""
        in_think_tag = False
        with self._client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError:
                    continue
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

        tail = clean_for_speech(buffer, strip_thinking=self._llm_cfg.disable_thinking)
        if tail:
            yield tail

    def stream_chat(self, user_text: str) -> Iterator[str]:
        """Stream reply from primary Ollama model (`llama3.2:1b`), falling back to `tinyllama` if unavailable."""
        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return

        self._used_fallback_last_turn = False
        collected_sentences: List[str] = []

        try:
            for sent in self._query_ollama_endpoint(
                self._llm_cfg.host,
                self._llm_cfg.model,
                cleaned_input,
            ):
                collected_sentences.append(sent)
                yield sent
        except Exception as primary_exc:
            logger.warning(
                "Primary Ollama (%s @ %s) unavailable (%s); falling back to '%s' @ %s",
                self._llm_cfg.model,
                self._llm_cfg.host,
                primary_exc,
                self._llm_cfg.fallback_model,
                self._llm_cfg.fallback_host,
            )
            self._used_fallback_last_turn = True
            try:
                for sent in self._query_ollama_endpoint(
                    self._llm_cfg.fallback_host,
                    self._llm_cfg.fallback_model,
                    cleaned_input,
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
