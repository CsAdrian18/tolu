"""WebSocket state server and local static HTTP server for Tolu's visual UI."""

from __future__ import annotations

import asyncio
import functools
import http.server
import json
import logging
import socketserver
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Set

import websockets

from tolu.config import ToluConfig, ToluState

logger = logging.getLogger(__name__)


class _QuietStaticHandler(http.server.SimpleHTTPRequestHandler):
    """Serves static UI files from the `ui/` directory without noisy console logs."""

    def log_message(self, format: str, *args: Any) -> None:
        pass


class _ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


class ToluUIServer:
    """Pushes real-time state, audio level, transcript, reply, timers, reminders, and color theme updates over WebSocket."""

    def __init__(
        self,
        config: ToluConfig,
        wake_phrase: str = "hey Tolu",
        using_custom_wake_word: bool = False,
        on_command: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._config = config
        self._ui_cfg = config.ui
        self._on_command = on_command

        self._state: ToluState = ToluState.IDLE
        self._level: float = 0.0
        self._transcript: str = ""
        self._reply: str = ""
        self._wake_phrase: str = wake_phrase
        self._using_custom_wake_word: bool = using_custom_wake_word
        self._timers: List[Dict[str, Any]] = []
        self._reminders: List[Dict[str, Any]] = []

        self._clients: Set[Any] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stop_async_event: Optional[asyncio.Event] = None
        self._ws_server: Optional[Any] = None
        self._ws_thread: Optional[threading.Thread] = None
        self._http_server: Optional[_ReusableTCPServer] = None
        self._http_thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()

    @property
    def state(self) -> ToluState:
        return self._state

    @property
    def level(self) -> float:
        return self._level

    @property
    def transcript(self) -> str:
        return self._transcript

    @property
    def reply(self) -> str:
        return self._reply

    @property
    def ws_port(self) -> int:
        return self._ui_cfg.ws_port

    @property
    def http_port(self) -> int:
        return self._ui_cfg.http_port

    def build_payload(self) -> Dict[str, Any]:
        """Build the JSON state dictionary sent to connected UI clients."""
        return {
            "type": "state_update",
            "assistant_name": self._config.assistant.name,
            "state": self._state.value,
            "level": round(float(self._level), 4),
            "transcript": self._transcript,
            "reply": self._reply,
            "wake_phrase": self._wake_phrase,
            "using_custom_wake_word": self._using_custom_wake_word,
            "timers": self._timers,
            "reminders": self._reminders,
            "colors": self._ui_cfg.colors.to_dict(),
            "timestamp": time.time(),
        }

    async def _handler(self, websocket: Any) -> None:
        self._clients.add(websocket)
        try:
            await websocket.send(json.dumps(self.build_payload()))
            async for raw_msg in websocket:
                try:
                    cmd = json.loads(raw_msg)
                    if isinstance(cmd, dict) and self._on_command is not None:
                        self._on_command(cmd)
                except json.JSONDecodeError:
                    pass
        except websockets.ConnectionClosed:
            pass
        finally:
            self._clients.discard(websocket)

    async def _broadcast_async(self, message: str) -> None:
        if not self._clients:
            return
        stale: Set[Any] = set()
        for ws in list(self._clients):
            try:
                await ws.send(message)
            except Exception:
                stale.add(ws)
        for ws in stale:
            self._clients.discard(ws)

    def broadcast_state(
        self,
        state: Optional[ToluState | str] = None,
        *,
        level: Optional[float] = None,
        transcript: Optional[str] = None,
        reply: Optional[str] = None,
        timers: Optional[List[Dict[str, Any]]] = None,
        reminders: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Thread-safe method to update state fields and push to all WebSocket clients."""
        if state is not None:
            self._state = ToluState(state) if not isinstance(state, ToluState) else state
        if level is not None:
            self._level = max(0.0, min(1.0, float(level)))
        if transcript is not None:
            self._transcript = transcript
        if reply is not None:
            self._reply = reply
        if timers is not None:
            self._timers = timers
        if reminders is not None:
            self._reminders = reminders

        payload = self.build_payload()
        msg = json.dumps(payload)
        if self._loop is not None and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._broadcast_async(msg), self._loop)
        return payload

    def update_level(self, level: float) -> None:
        """Fast helper for real-time mic/TTS audio envelope streaming."""
        self.broadcast_state(level=level)

    def start(self, serve_http: bool = True) -> None:
        """Start background WebSocket server (and optional HTTP static server for `ui/`)."""
        if self._ws_thread is not None and self._ws_thread.is_alive():
            return

        self._ready_event.clear()

        def _run_ws() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop

            async def _serve() -> None:
                stop_ev = asyncio.Event()
                self._stop_async_event = stop_ev
                async with websockets.serve(
                    self._handler,
                    self._ui_cfg.ws_host,
                    self._ui_cfg.ws_port,
                ) as server:
                    self._ws_server = server
                    for sock in getattr(server, "sockets", []) or []:
                        addr = sock.getsockname()
                        if isinstance(addr, tuple) and len(addr) >= 2:
                            self._ui_cfg.ws_port = int(addr[1])
                            break
                    self._ready_event.set()
                    await stop_ev.wait()

            try:
                loop.run_until_complete(_serve())
            except (asyncio.CancelledError, RuntimeError):
                pass
            finally:
                loop.close()

        self._ws_thread = threading.Thread(target=_run_ws, name="tolu-ws-server", daemon=True)
        self._ws_thread.start()
        self._ready_event.wait(timeout=5.0)

        if serve_http:
            ui_dir = self._config.resolve_path("ui")
            if ui_dir.is_dir():
                handler_cls = functools.partial(_QuietStaticHandler, directory=str(ui_dir))
                self._http_server = _ReusableTCPServer(
                    (self._ui_cfg.http_host, self._ui_cfg.http_port),
                    handler_cls,
                )
                addr = self._http_server.server_address
                if isinstance(addr, tuple) and len(addr) >= 2:
                    self._ui_cfg.http_port = int(addr[1])
                self._http_thread = threading.Thread(
                    target=self._http_server.serve_forever,
                    name="tolu-http-server",
                    daemon=True,
                )
                self._http_thread.start()

    def stop(self) -> None:
        """Stop HTTP and WebSocket servers cleanly."""
        if self._http_server is not None:
            try:
                self._http_server.shutdown()
                self._http_server.server_close()
            except Exception:
                pass
            self._http_server = None

        if self._loop is not None and self._loop.is_running():
            if self._stop_async_event is not None:
                self._loop.call_soon_threadsafe(self._stop_async_event.set)

        if self._ws_thread is not None:
            self._ws_thread.join(timeout=2.0)
            self._ws_thread = None
