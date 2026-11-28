"""Hubspace smart light control using the unofficial `aioafero` library.

Credentials (`HUBSPACE_USERNAME`, `HUBSPACE_PASSWORD`, optional `HUBSPACE_LIGHT_NAME`)
are loaded strictly from `.env` and never logged, printed, or stored in config files.
"""

from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from dotenv import load_dotenv

from tolu.config import ToluConfig

logger = logging.getLogger(__name__)

# Named RGB colors for voice commands ("Tolu, make the lights coral")
COLOR_RGB_MAP: Dict[str, Tuple[int, int, int]] = {
    "red": (255, 30, 30),
    "blue": (30, 100, 255),
    "green": (30, 220, 80),
    "purple": (155, 70, 255),
    "violet": (166, 108, 255),
    "coral": (255, 107, 107),
    "pink": (255, 105, 180),
    "rose": (255, 90, 140),
    "teal": (0, 245, 212),
    "cyan": (0, 220, 255),
    "orange": (255, 130, 30),
    "yellow": (255, 215, 40),
    "gold": (255, 190, 50),
    "white": (255, 255, 255),
}

# Named color temperatures in Kelvin
COLOR_TEMP_MAP: Dict[str, int] = {
    "warm white": 2700,
    "soft white": 3000,
    "warm": 2700,
    "neutral white": 4000,
    "cool white": 5000,
    "daylight": 6500,
    "cool": 5000,
}


class HubspaceLightController:
    """Controls Hubspace smart lights via `aioafero` using credentials from `.env`."""

    def __init__(
        self,
        config: ToluConfig,
        bridge: Optional[Any] = None,
        env_path: Optional[str | Path] = None,
    ) -> None:
        self._config = config
        self._light_cfg = config.router.smart_light
        self._bridge = bridge
        self._env_path = Path(env_path) if env_path else config.resolve_path(".env")

    def _load_credentials(self) -> Tuple[str, str, Optional[str]]:
        """Read Hubspace credentials from `.env` without ever logging or printing them."""
        if self._env_path.is_file():
            load_dotenv(dotenv_path=self._env_path, override=False)
        else:
            load_dotenv(override=False)

        username = os.environ.get("HUBSPACE_USERNAME", "").strip()
        password = os.environ.get("HUBSPACE_PASSWORD", "").strip()
        light_name = (
            os.environ.get("HUBSPACE_LIGHT_NAME", "").strip()
            or self._light_cfg.default_light_name
        )
        return username, password, light_name

    def _run_coro(self, coro: Any) -> Tuple[bool, str]:
        try:
            return asyncio.run(
                asyncio.wait_for(coro, timeout=self._light_cfg.timeout_sec)
            )
        except RuntimeError:
            # If an event loop is already running in this thread, run on a dedicated thread
            result_box: list[Tuple[bool, str]] = []
            err_box: list[BaseException] = []

            def _runner() -> None:
                try:
                    res = asyncio.run(
                        asyncio.wait_for(coro, timeout=self._light_cfg.timeout_sec)
                    )
                    result_box.append(res)
                except BaseException as exc:
                    err_box.append(exc)

            import threading

            t = threading.Thread(target=_runner, daemon=True)
            t.start()
            t.join(timeout=self._light_cfg.timeout_sec + 1.0)
            if result_box:
                return result_box[0]
            if err_box:
                logger.warning("Hubspace light command failed: %s", type(err_box[0]).__name__)
            return (
                False,
                "I couldn't reach your Hubspace light right now. Check that it's online and try again.",
            )
        except Exception as exc:
            logger.warning("Hubspace light error: %s", type(exc).__name__)
            return (
                False,
                "I couldn't reach your Hubspace light right now. Check that it's online and try again.",
            )

    async def _execute_light_action(
        self,
        action: str,
        *,
        on: Optional[bool] = None,
        brightness: Optional[int] = None,
        color_rgb: Optional[Tuple[int, int, int]] = None,
        color_temp: Optional[int] = None,
        target_name: Optional[str] = None,
    ) -> Tuple[bool, str]:
        username, password, default_name = self._load_credentials()
        chosen_name = (target_name or default_name or "").strip()

        bridge = self._bridge
        created_bridge = False

        if bridge is None:
            if not username or not password:
                return (
                    False,
                    "Your Hubspace login isn't set in the dot env file yet, so I can't control the lights.",
                )
            try:
                from aioafero.v1 import AferoBridgeV1  # type: ignore[import-untyped]
            except ImportError:
                return (
                    False,
                    "The aioafero smart light library isn't installed yet. Run pip install aioafero to enable light control.",
                )
            bridge = AferoBridgeV1(username, password)
            created_bridge = True

        try:
            if hasattr(bridge, "initialize") and created_bridge:
                await bridge.initialize()
            elif hasattr(bridge, "fetch_data") and created_bridge:
                await bridge.fetch_data()

            lights_ctrl = getattr(bridge, "lights", None)
            if lights_ctrl is None:
                return (False, "I connected to Hubspace, but couldn't find any lights on your account.")

            # Find target light(s)
            items = list(getattr(lights_ctrl, "items", []) or [])
            if not items and hasattr(lights_ctrl, "values"):
                items = list(lights_ctrl.values())

            if not items:
                return (False, "I couldn't find any Hubspace lights online right now.")

            selected = items
            if chosen_name:
                matched = [
                    lt
                    for lt in items
                    if chosen_name.lower()
                    in str(getattr(lt, "name", getattr(lt, "friendly_name", ""))).lower()
                ]
                if matched:
                    selected = matched

            for light in selected:
                light_id = getattr(light, "id", None)
                if action == "power" and on is not None:
                    if hasattr(lights_ctrl, "turn_on") and on and light_id is not None:
                        await lights_ctrl.turn_on(light_id)
                    elif hasattr(lights_ctrl, "turn_off") and (not on) and light_id is not None:
                        await lights_ctrl.turn_off(light_id)
                    elif hasattr(lights_ctrl, "set_state") and light_id is not None:
                        await lights_ctrl.set_state(light_id, on=on)
                    elif hasattr(light, "turn_on") and on:
                        await light.turn_on()
                    elif hasattr(light, "turn_off") and not on:
                        await light.turn_off()

                elif action == "brightness" and brightness is not None:
                    lvl = max(1, min(100, int(brightness)))
                    if hasattr(lights_ctrl, "set_brightness") and light_id is not None:
                        await lights_ctrl.set_brightness(light_id, lvl)
                    elif hasattr(lights_ctrl, "set_state") and light_id is not None:
                        await lights_ctrl.set_state(light_id, on=True, brightness=lvl)
                    elif hasattr(light, "set_brightness"):
                        await light.set_brightness(lvl)

                elif action == "color" and color_rgb is not None:
                    r, g, b = color_rgb
                    if hasattr(lights_ctrl, "set_rgb") and light_id is not None:
                        await lights_ctrl.set_rgb(light_id, r, g, b)
                    elif hasattr(lights_ctrl, "set_state") and light_id is not None:
                        await lights_ctrl.set_state(light_id, on=True, color=(r, g, b))
                    elif hasattr(light, "set_rgb"):
                        await light.set_rgb(r, g, b)

                elif action == "color_temp" and color_temp is not None:
                    if hasattr(lights_ctrl, "set_color_temperature") and light_id is not None:
                        await lights_ctrl.set_color_temperature(light_id, color_temp)
                    elif hasattr(lights_ctrl, "set_state") and light_id is not None:
                        await lights_ctrl.set_state(light_id, on=True, color_temperature=color_temp)
                    elif hasattr(light, "set_color_temperature"):
                        await light.set_color_temperature(color_temp)

            label = chosen_name if chosen_name else "the lights"
            if action == "power":
                state_word = "on" if on else "off"
                return (True, f"Turned {label} {state_word}.")
            if action == "brightness":
                return (True, f"Set {label} to {brightness} percent.")
            if action in ("color", "color_temp"):
                return (True, f"Changed {label} color.")
            return (True, "Done.")
        except Exception as exc:
            logger.warning("Hubspace operation failed (%s)", type(exc).__name__)
            return (
                False,
                "I couldn't reach your Hubspace light right now. It might be offline or unreachable.",
            )
        finally:
            if created_bridge and hasattr(bridge, "close"):
                try:
                    await bridge.close()
                except Exception:
                    pass

    def turn_on(self, light_name: Optional[str] = None) -> Tuple[bool, str]:
        return self._run_coro(
            self._execute_light_action("power", on=True, target_name=light_name)
        )

    def turn_off(self, light_name: Optional[str] = None) -> Tuple[bool, str]:
        return self._run_coro(
            self._execute_light_action("power", on=False, target_name=light_name)
        )

    def set_brightness(
        self,
        brightness_pct: int,
        light_name: Optional[str] = None,
    ) -> Tuple[bool, str]:
        lvl = max(1, min(100, int(brightness_pct)))
        return self._run_coro(
            self._execute_light_action("brightness", brightness=lvl, target_name=light_name)
        )

    def set_color(
        self,
        color_query: str,
        light_name: Optional[str] = None,
    ) -> Tuple[bool, str]:
        q = color_query.strip().lower()
        if q in COLOR_TEMP_MAP:
            kelvin = COLOR_TEMP_MAP[q]
            ok, msg = self._run_coro(
                self._execute_light_action(
                    "color_temp",
                    color_temp=kelvin,
                    target_name=light_name,
                )
            )
            if ok:
                label = light_name or "the lights"
                return True, f"Set {label} to {q}."
            return ok, msg

        if q in COLOR_RGB_MAP:
            rgb = COLOR_RGB_MAP[q]
            ok, msg = self._run_coro(
                self._execute_light_action(
                    "color",
                    color_rgb=rgb,
                    target_name=light_name,
                )
            )
            if ok:
                label = light_name or "the lights"
                return True, f"Changed {label} to {q}."
            return ok, msg

        return False, f"I don't know the light color {color_query} yet."

    def __repr__(self) -> str:
        return "HubspaceLightController(credentials='***ENV_ONLY***')"

    __str__ = __repr__
