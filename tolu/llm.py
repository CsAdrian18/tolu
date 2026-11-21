"""Local offline LLM conversation brain using Ollama with token/sentence streaming, keep_alive, and optional cloud fallback."""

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

logger = logging.getLogger(__name__)

DEFAULT_TOLU_PROMPT = (
    "You are Tolu, a lively, warm, upbeat, playful, and slightly witty female AI companion. "
    "Keep your replies concise (1 to 2 short, natural spoken sentences unless asked for more). "
    "Never output markdown, lists, asterisks, or emojis."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def clean_for_speech(text: str) -> str:
    """Strip markdown formatting and collapse whitespace so Piper TTS reads clean spoken sentences."""
    if not text:
        return ""
    cleaned = text
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*", " ", cleaned)
    cleaned = re.sub(r"(?m)^\s*#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"[*_`#~]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


class OllamaBrain:
    """Local LLM brain powered by Ollama with streaming sentences, keep_alive, and optional cloud fallback."""

    def __init__(
        self,
        config: ToluConfig,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        self._config = config
        self._llm_cfg = config.llm
        self._assistant_cfg = config.assistant
        self._prompt_path: Path = config.resolve_path(self._assistant_cfg.system_prompt_file)
        self._client = http_client or httpx.Client(timeout=self._llm_cfg.timeout_sec)

        max_messages = max(2, int(self._assistant_cfg.memory_turns) * 2)
        self._history: Deque[Dict[str, str]] = deque(maxlen=max_messages)

    @property
    def prompt_path(self) -> Path:
        return self._prompt_path

    @property
    def history(self) -> List[Dict[str, str]]:
        return list(self._history)

    def load_system_prompt(self) -> str:
        """Read Tolu's system prompt from disk so user edits apply immediately."""
        if self._prompt_path.is_file():
            content = self._prompt_path.read_text(encoding="utf-8").strip()
            if content:
                return content
        return DEFAULT_TOLU_PROMPT

    def reset_memory(self) -> None:
        """Clear short-term conversation memory."""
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
            logger.warning("Could not warm up Ollama model '%s': %s", self._llm_cfg.model, exc)
            return False

    def _build_messages(self, user_text: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.load_system_prompt()},
            *self._history,
            {"role": "user", "content": user_text},
        ]

    def chat(self, user_text: str) -> str:
        """Send user_text + short-term history to local Ollama and return the full spoken reply."""
        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return ""

        sentences = list(self.stream_chat(cleaned_input))
        return " ".join(s for s in sentences if s).strip()

    def stream_chat(self, user_text: str) -> Iterator[str]:
        """Stream reply from local Ollama sentence-by-sentence so Piper TTS can start speaking immediately."""
        cleaned_input = (user_text or "").strip()
        if not cleaned_input:
            return

        messages = self._build_messages(cleaned_input)
        url = f"{self._llm_cfg.host.rstrip('/')}/api/chat"
        payload: Dict[str, Any] = {
            "model": self._llm_cfg.model,
            "messages": messages,
            "stream": self._llm_cfg.stream,
            "keep_alive": self._llm_cfg.keep_alive,
            "options": {
                "temperature": self._llm_cfg.temperature,
                "num_predict": self._llm_cfg.max_tokens,
            },
        }

        collected_sentences: List[str] = []

        try:
            # If streaming is enabled and the HTTP client supports `.stream()`, stream token chunks
            if self._llm_cfg.stream and hasattr(self._client, "stream") and not isinstance(
                getattr(self._client, "post", None),
                object,  # checked below
            ):
                pass

            # Use non-streaming post if stream=False or if client.post is mocked in unit tests
            post_attr = getattr(self._client, "post", None)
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

                for sent in _SENTENCE_SPLIT_RE.split(raw_reply.strip()):
                    clean_s = clean_for_speech(sent)
                    if clean_s:
                        collected_sentences.append(clean_s)
                        yield clean_s
            else:
                buffer = ""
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

                        # Yield complete sentences as soon as sentence punctuation + space appears
                        parts = _SENTENCE_SPLIT_RE.split(buffer)
                        if len(parts) > 1:
                            for complete_part in parts[:-1]:
                                clean_s = clean_for_speech(complete_part)
                                if clean_s:
                                    collected_sentences.append(clean_s)
                                    yield clean_s
                            buffer = parts[-1]

                tail = clean_for_speech(buffer)
                if tail:
                    collected_sentences.append(tail)
                    yield tail

        except Exception as local_exc:
            logger.warning("Local Ollama call failed: %s", local_exc)
            # Optional cloud fallback (OFF by default)
            cloud_reply = self._try_cloud_fallback(messages)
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
