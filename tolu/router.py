"""Fast Intent Router for Tolu: handles common commands and Hubspace smart lights instantly (<50ms) with zero LLM call."""

from __future__ import annotations

import ast
import datetime as dt
import math
import operator
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Pattern, Tuple

import httpx

from tolu.config import ToluConfig
from tolu.daily_brief import DailyBriefBuilder
from tolu.smart_light import COLOR_RGB_MAP, COLOR_TEMP_MAP, HubspaceLightController
from tolu.storage import PersistentMemory, ToluStorage

_WMO_WEATHER_CODES: Dict[int, str] = {
    0: "clear skies",
    1: "mostly clear skies",
    2: "partly cloudy skies",
    3: "overcast skies",
    45: "foggy conditions",
    48: "freezing fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "light rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "light snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "light rain showers",
    81: "moderate rain showers",
    82: "heavy rain showers",
    95: "thunderstorms",
}

_NUMBER_WORDS: Dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "forty-five": 45,
    "fifty": 50,
    "sixty": 60,
}


@dataclass
class RouterResult:
    """Outcome of routing a user utterance through the Fast Intent Router."""

    handled: bool
    skill: str = ""
    reply: str = ""
    action: Optional[str] = None
    mood: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)


SkillHandler = Callable[[str, re.Match[str]], Optional[RouterResult]]


def _parse_number_token(token: str) -> Optional[float]:
    t = token.strip().lower()
    if t in _NUMBER_WORDS:
        return float(_NUMBER_WORDS[t])
    try:
        return float(t)
    except ValueError:
        return None


def _format_duration_human(seconds: float) -> str:
    total = max(1, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts: List[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if minutes:
        parts.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
    if secs and not hours:
        parts.append(f"{secs} second" + ("s" if secs != 1 else ""))
    return " and ".join(parts) if parts else "1 second"


_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_math_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_math_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_math_ast(node.left)
        right = _eval_math_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_SAFE_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return float(_SAFE_OPS[type(node.op)](_eval_math_ast(node.operand)))
    raise ValueError("Unsupported math expression")


def _format_number(val: float) -> str:
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


class FastIntentRouter:
    """Instant rule/regex intent router for common voice commands and Hubspace smart lights."""

    def __init__(
        self,
        config: ToluConfig,
        storage: Optional[ToluStorage] = None,
        persistent_memory: Optional[PersistentMemory] = None,
        light_controller: Optional[HubspaceLightController] = None,
        http_client: Optional[httpx.Client] = None,
        now_fn: Callable[[], dt.datetime] = dt.datetime.now,
        on_volume_change: Optional[Callable[[float], float]] = None,
        on_stop_audio: Optional[Callable[[], None]] = None,
        on_play_music: Optional[Callable[[Path], None]] = None,
    ) -> None:
        self.config = config
        self.storage = storage or ToluStorage(
            config.resolve_path(config.router.db_path),
            todo_path=config.resolve_path(config.router.todo_file),
        )
        self.memory = persistent_memory or PersistentMemory(
            config.resolve_path(config.assistant.memory_file)
        )
        self.lights = light_controller or HubspaceLightController(config)
        self._http = http_client or httpx.Client(timeout=config.router.weather.timeout_sec)
        self._now_fn = now_fn
        self.daily_brief = DailyBriefBuilder(
            config=config,
            todo_store=self.storage.todo_json,
            http_client=self._http,
            now_fn=self._now_fn,
        )
        self._on_volume_change = on_volume_change
        self._on_stop_audio = on_stop_audio
        self._on_play_music = on_play_music
        self._volume = config.audio.volume
        self._music_index = 0

        self._custom_skills: List[Tuple[str, Pattern[str], SkillHandler]] = []

    def register_skill(
        self,
        name: str,
        pattern: str,
        handler: SkillHandler,
        flags: int = re.IGNORECASE,
    ) -> None:
        """Register a custom regex skill at the front of the router."""
        self._custom_skills.insert(0, (name, re.compile(pattern, flags), handler))

    def strip_wake_prefix(self, text: str) -> str:
        """Strip leading wake words ('hey Tolu', 'Tolu, ...', and mis-hears) from a query."""
        cleaned = (text or "").strip()
        aliases = self.config.stt.name_aliases or ["Tolu", "Tulu", "Cholu", "Toolu", "Tolo"]
        alias_group = "|".join(re.escape(a) for a in aliases)
        pattern = rf"^(?:(?:hey|hi|ok|okay|yo)\s+)?(?:{alias_group})\b[\s,.:;!?-]*"
        cleaned = re.sub(pattern, "", cleaned, flags=re.IGNORECASE).strip()
        return cleaned

    def route(self, raw_text: str) -> RouterResult:
        """Match `raw_text` against fast local skills. Returns `RouterResult(handled=False)` if LLM needed."""
        if not self.config.router.enabled:
            return RouterResult(handled=False)

        text = self.strip_wake_prefix(raw_text)
        if not text:
            return RouterResult(handled=False)

        # 0. Custom user-registered skills
        for _skill_name, regex, handler in self._custom_skills:
            m = regex.search(text)
            if m:
                res = handler(text, m)
                if res is not None and res.handled:
                    return res

        # 1. Stop / Pause / Volume Control
        res = self._try_volume_or_stop(text)
        if res.handled:
            return res

        # 1.5. Daily Brief ("good morning", "daily brief", "morning brief")
        res = self._try_daily_brief(text)
        if res.handled:
            return res

        # 2. Hubspace Smart Light Control (aioafero)
        res = self._try_smart_light(text)
        if res.handled:
            return res

        # 3. Timers & Alarms
        res = self._try_timers_and_alarms(text)
        if res.handled:
            return res

        # 3.5. Persistent Facts Memory ("remember that...", "what do you remember about me")
        res = self._try_persistent_memory(text)
        if res.handled:
            return res

        # 4. Reminders (SQLite)
        res = self._try_reminders(text)
        if res.handled:
            return res

        # 5. Notes / To-Do List (SQLite)
        res = self._try_todo_list(text)
        if res.handled:
            return res

        # 6. Time & Date
        res = self._try_time_and_date(text)
        if res.handled:
            return res

        # 7. Weather (Open-Meteo, free, no key)
        res = self._try_weather(text)
        if res.handled:
            return res

        # 8. Music Playback
        res = self._try_music(text)
        if res.handled:
            return res

        # 9. Simple Math & Unit Conversions
        res = self._try_unit_conversion(text)
        if res.handled:
            return res

        res = self._try_math(text)
        if res.handled:
            return res

        # 10. "What can you do?" Help
        res = self._try_help(text)
        if res.handled:
            return res

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Daily Brief ("good morning", "daily brief")
    # -------------------------------------------------------------------------
    def _try_daily_brief(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")
        if re.search(
            r"\b(good\s+morning|daily\s+brief(?:ing)?|morning\s+brief(?:ing)?|give\s+me\s+(?:my\s+|the\s+)?brief(?:ing)?)\b",
            low,
        ):
            brief_text = self.daily_brief.build_brief()
            return RouterResult(
                handled=True,
                skill="daily_brief",
                reply=brief_text,
            )
        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Hubspace Smart Light (on/off, brightness, color)
    # -------------------------------------------------------------------------
    def _try_smart_light(self, text: str) -> RouterResult:
        if not self.config.router.smart_light.enabled:
            return RouterResult(handled=False)

        low = text.lower().strip(" .!?")
        if not re.search(r"\b(lights?|lamp|bulb)\b", low):
            return RouterResult(handled=False)

        # Brightness percentage: "set the lights to 50 percent" / "lights 80%"
        m_bright = re.search(
            r"\b(?:set\s+|dim\s+|brighten\s+)?(?:the\s+)?(?:([a-z]+)\s+)?(?:lights?|lamp|bulb)\s+(?:brightness\s+)?(?:to\s+)?(\d{1,3})\s*%?(?:\s*percent)?\b",
            low,
        )
        if m_bright:
            room = m_bright.group(1)
            target = None if room in (None, "my", "all", "the", "set", "dim", "brighten") else room
            pct = max(1, min(100, int(m_bright.group(2))))
            ok, msg = self.lights.set_brightness(pct, light_name=target)
            return RouterResult(
                handled=True,
                skill="smart_light",
                reply=msg,
                mood="happy" if ok else "error",
                data={"ok": ok, "brightness": pct},
            )

        if re.search(r"\bdim\s+(?:the\s+|my\s+)?(?:lights?|lamp)\b", low):
            ok, msg = self.lights.set_brightness(25)
            return RouterResult(
                handled=True,
                skill="smart_light",
                reply=msg,
                mood="happy" if ok else "error",
                data={"ok": ok, "brightness": 25},
            )

        if re.search(r"\bbrighten\s+(?:the\s+|my\s+)?(?:lights?|lamp)\b", low):
            ok, msg = self.lights.set_brightness(100)
            return RouterResult(
                handled=True,
                skill="smart_light",
                reply=msg,
                mood="happy" if ok else "error",
                data={"ok": ok, "brightness": 100},
            )

        # Color / Color temperature: "make the lights blue", "set lights to warm white"
        all_colors = sorted(
            list(COLOR_TEMP_MAP.keys()) + list(COLOR_RGB_MAP.keys()),
            key=len,
            reverse=True,
        )
        color_pattern = "|".join(re.escape(c) for c in all_colors)
        m_color = re.search(
            rf"\b(?:set|make|change|turn)?\s*(?:the\s+|my\s+)?(?:lights?|lamp|bulb)\s+(?:color\s+)?(?:to\s+)?({color_pattern})\b",
            low,
        )
        if m_color:
            chosen_color = m_color.group(1)
            ok, msg = self.lights.set_color(chosen_color)
            return RouterResult(
                handled=True,
                skill="smart_light",
                reply=msg,
                mood="happy" if ok else "error",
                data={"ok": ok, "color": chosen_color},
            )

        # On / Off: "lights off", "turn off the lights", "turn the bedroom light on"
        if re.search(
            r"\b(?:turn\s+off\s+(?:the\s+|my\s+)?(?:[a-z]+\s+)?(?:lights?|lamp|bulb)|"
            r"turn\s+(?:the\s+|my\s+)?(?:[a-z]+\s+)?(?:lights?|lamp|bulb)\s+off|"
            r"(?:[a-z]+\s+)?(?:lights?|lamp|bulb)\s+off|"
            r"shut\s+off\s+(?:the\s+)?(?:lights?|lamp))\b",
            low,
        ):
            ok, msg = self.lights.turn_off()
            return RouterResult(
                handled=True,
                skill="smart_light",
                reply=msg,
                mood="happy" if ok else "error",
                data={"ok": ok, "power": "off"},
            )

        if re.search(
            r"\b(?:turn\s+on\s+(?:the\s+|my\s+)?(?:[a-z]+\s+)?(?:lights?|lamp|bulb)|"
            r"turn\s+(?:the\s+|my\s+)?(?:[a-z]+\s+)?(?:lights?|lamp|bulb)\s+on|"
            r"(?:[a-z]+\s+)?(?:lights?|lamp|bulb)\s+on)\b",
            low,
        ):
            ok, msg = self.lights.turn_on()
            return RouterResult(
                handled=True,
                skill="smart_light",
                reply=msg,
                mood="happy" if ok else "error",
                data={"ok": ok, "power": "on"},
            )

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Volume & Stop / Pause
    # -------------------------------------------------------------------------
    def _try_volume_or_stop(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")

        if low in ("stop", "pause", "quiet", "be quiet", "shut up", "cancel", "silence"):
            if self._on_stop_audio:
                self._on_stop_audio()
            return RouterResult(handled=True, skill="media_control", reply="Stopped.", action="stop")

        m_set = re.search(r"\b(?:set\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?(?:\s*percent)?\b", low)
        if m_set:
            pct = max(0, min(100, int(m_set.group(1))))
            self._volume = round(pct / 100.0, 2)
            if self._on_volume_change:
                self._volume = self._on_volume_change(self._volume)
            return RouterResult(
                handled=True,
                skill="volume",
                reply=f"Volume set to {pct} percent.",
                data={"volume": self._volume},
            )

        if re.search(r"\b(volume\s+up|turn\s+it\s+up|louder|increase\s+volume|speak\s+up)\b", low):
            self._volume = min(1.0, round(self._volume + 0.15, 2))
            if self._on_volume_change:
                self._volume = self._on_volume_change(self._volume)
            pct = int(round(self._volume * 100))
            return RouterResult(
                handled=True,
                skill="volume",
                reply=f"Turning it up to {pct} percent.",
                data={"volume": self._volume},
            )

        if re.search(r"\b(volume\s+down|turn\s+it\s+down|quieter|softer|decrease\s+volume|lower\s+volume)\b", low):
            self._volume = max(0.05, round(self._volume - 0.15, 2))
            if self._on_volume_change:
                self._volume = self._on_volume_change(self._volume)
            pct = int(round(self._volume * 100))
            return RouterResult(
                handled=True,
                skill="volume",
                reply=f"Turning it down to {pct} percent.",
                data={"volume": self._volume},
            )

        if re.search(r"\b(mute|unmute)\b", low):
            self._volume = 0.0 if "unmute" not in low else 0.75
            if self._on_volume_change:
                self._volume = self._on_volume_change(self._volume)
            reply = "Muted." if self._volume == 0.0 else "Unmuted to 75 percent."
            return RouterResult(handled=True, skill="volume", reply=reply, data={"volume": self._volume})

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Timers & Alarms
    # -------------------------------------------------------------------------
    def _try_timers_and_alarms(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")

        if re.search(r"\b(cancel|clear|stop|delete|remove)\b.*\b(timer|timers|alarm|alarms)\b", low):
            count = self.storage.cancel_timers()
            if count == 0:
                return RouterResult(handled=True, skill="timer", reply="You don't have any active timers right now.")
            plural = "timers" if count > 1 else "timer"
            return RouterResult(
                handled=True,
                skill="timer",
                reply=f"Canceled {count} {plural}.",
                data={"canceled": count},
            )

        if re.search(r"\b(how\s+much\s+time|time\s+left|check\s+(?:my\s+)?timer|what\s+timers|active\s+timers)\b", low):
            active = self.storage.list_active_timers()
            if not active:
                return RouterResult(handled=True, skill="timer", reply="You don't have any timers running.")
            descriptions = [
                f"{t['label']} has {_format_duration_human(t['remaining_sec'])} left"
                for t in active
            ]
            return RouterResult(
                handled=True,
                skill="timer",
                reply="; ".join(descriptions) + ".",
                data={"timers": active},
            )

        m_alarm = re.search(
            r"\b(?:set\s+(?:an\s+)?alarm|wake\s+me(?:\s+up)?)\s+(?:for|at)\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b",
            low,
        )
        if m_alarm:
            now = self._now_fn()
            target_dt, display_time = self._parse_clock_time(
                now,
                int(m_alarm.group(1)),
                int(m_alarm.group(2) or 0),
                m_alarm.group(3),
            )
            delta_sec = max(1.0, (target_dt - now).total_seconds())
            timer = self.storage.add_timer(delta_sec, label=f"Alarm ({display_time})")
            return RouterResult(
                handled=True,
                skill="alarm",
                reply=f"Alarm set for {display_time}.",
                mood="happy",
                data={"timer": timer},
            )

        if "timer" in low:
            total_sec = self._extract_duration_seconds(low)
            if total_sec and total_sec > 0:
                label = "Timer"
                m_label = re.search(r"\bfor\s+([a-zA-Z]+)\s+timer\b|\btimer\s+for\s+(?:\d+\s*\w+\s+for\s+)?([a-zA-Z][a-zA-Z\s]{1,20})$", low)
                if m_label:
                    cand = (m_label.group(1) or m_label.group(2) or "").strip()
                    if cand and not re.search(r"\b(hour|hours|hr|hrs|minute|minutes|min|mins|second|seconds|sec|secs)\b", cand):
                        label = cand.title()
                timer = self.storage.add_timer(total_sec, label=label)
                human_dur = _format_duration_human(total_sec)
                return RouterResult(
                    handled=True,
                    skill="timer",
                    reply=f"Timer set for {human_dur}.",
                    mood="happy",
                    data={"timer": timer},
                )

        return RouterResult(handled=False)

    def _extract_duration_seconds(self, text: str) -> float:
        total = 0.0
        pattern = re.compile(
            r"\b(\d+(?:\.\d+)?|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|forty-five|fifty|sixty)\s*"
            r"(hours?|hrs?|minutes?|mins?|seconds?|secs?)\b",
            re.IGNORECASE,
        )
        for m in pattern.finditer(text):
            val = _parse_number_token(m.group(1))
            if val is None:
                continue
            unit = m.group(2).lower()
            if unit.startswith("h"):
                total += val * 3600.0
            elif unit.startswith("m"):
                total += val * 60.0
            else:
                total += val
        return total

    def _parse_clock_time(
        self,
        now: dt.datetime,
        hour: int,
        minute: int,
        meridiem: Optional[str],
    ) -> Tuple[dt.datetime, str]:
        mer = (meridiem or "").replace(".", "").lower().strip()
        h = hour
        if mer == "pm" and h < 12:
            h += 12
        elif mer == "am" and h == 12:
            h = 0
        elif not mer:
            candidate_am = now.replace(hour=h % 12, minute=minute, second=0, microsecond=0)
            candidate_pm = now.replace(hour=(h % 12) + 12, minute=minute, second=0, microsecond=0)
            if candidate_am > now:
                target = candidate_am
            elif candidate_pm > now:
                target = candidate_pm
            else:
                target = candidate_am + dt.timedelta(days=1)
            display = target.strftime("%I:%M %p").lstrip("0")
            return target, display

        target = now.replace(hour=h % 24, minute=minute % 60, second=0, microsecond=0)
        if target <= now:
            target += dt.timedelta(days=1)
        display = target.strftime("%I:%M %p").lstrip("0")
        return target, display

    # -------------------------------------------------------------------------
    # Skill: Persistent Memory (data/memory.json)
    # -------------------------------------------------------------------------
    def _try_persistent_memory(self, text: str) -> RouterResult:
        clean = text.strip(" .!?")
        low = clean.lower()

        if re.search(
            r"\b(what\s+do\s+you\s+remember(?:\s+about\s+me)?|what\s+facts\s+do\s+you\s+know(?:\s+about\s+me)?)\b",
            low,
        ):
            facts = self.memory.list_facts()
            if not facts:
                return RouterResult(
                    handled=True,
                    skill="memory",
                    reply="You haven't asked me to remember any personal facts yet, Adrian.",
                    data={"facts": []},
                )
            joined = "; ".join(str(f["fact"]) for f in facts)
            return RouterResult(
                handled=True,
                skill="memory",
                reply=f"Here's what I remember about you, Adrian: {joined}.",
                mood="happy",
                data={"facts": facts},
            )

        m_forget = re.search(r"\bforget\s+that\s+(.+)$", clean, re.IGNORECASE)
        if m_forget:
            target = m_forget.group(1).strip()
            removed = self.memory.forget(target)
            if removed:
                return RouterResult(
                    handled=True,
                    skill="memory",
                    reply=f"Got it, Adrian, I forgot that {target}.",
                )
            return RouterResult(
                handled=True,
                skill="memory",
                reply=f"I didn't have {target} in my memory.",
            )

        m_rem = re.search(
            r"\bremember\s+that\s+(.+)$",
            clean,
            re.IGNORECASE,
        )
        if m_rem:
            fact_text = m_rem.group(1).strip()
            entry = self.memory.remember(fact_text)
            return RouterResult(
                handled=True,
                skill="memory",
                reply=f"Got it. I'll remember that {fact_text}.",
                mood="happy",
                data={"memory": entry},
            )

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Reminders (SQLite)
    # -------------------------------------------------------------------------
    def _try_reminders(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")

        if re.search(r"\b(what\s+are\s+my\s+reminders|list\s+(?:my\s+)?reminders|any\s+reminders|check\s+(?:my\s+)?reminders)\b", low):
            rems = self.storage.list_reminders()
            if not rems:
                return RouterResult(handled=True, skill="reminder", reply="You don't have any upcoming reminders.")
            items = [f"{r['text']} at {r['due_display']}" for r in rems]
            return RouterResult(
                handled=True,
                skill="reminder",
                reply="Here are your reminders: " + "; ".join(items) + ".",
                data={"reminders": rems},
            )

        if re.search(r"\b(clear|delete|cancel|remove)\s+(?:all\s+)?(?:my\s+)?reminders\b", low):
            count = self.storage.clear_reminders()
            return RouterResult(
                handled=True,
                skill="reminder",
                reply=f"Cleared {count} reminder" + ("s." if count != 1 else "."),
            )

        m_at = re.search(
            r"\bremind\s+me\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\s+to\s+(.+)$",
            text,
            re.IGNORECASE,
        )
        if m_at:
            now = self._now_fn()
            target_dt, display_time = self._parse_clock_time(
                now,
                int(m_at.group(1)),
                int(m_at.group(2) or 0),
                m_at.group(3),
            )
            task_text = m_at.group(4).strip(" .!?")
            rem = self.storage.add_reminder(task_text, target_dt.timestamp(), display_time)
            return RouterResult(
                handled=True,
                skill="reminder",
                reply=f"Got it, I'll remind you at {display_time} to {task_text}.",
                mood="happy",
                data={"reminder": rem},
            )

        m_to_at = re.search(
            r"\bremind\s+me\s+to\s+(.+?)\s+at\s+(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?$",
            text.strip(" .!?"),
            re.IGNORECASE,
        )
        if m_to_at:
            now = self._now_fn()
            task_text = m_to_at.group(1).strip(" .!?")
            target_dt, display_time = self._parse_clock_time(
                now,
                int(m_to_at.group(2)),
                int(m_to_at.group(3) or 0),
                m_to_at.group(4),
            )
            rem = self.storage.add_reminder(task_text, target_dt.timestamp(), display_time)
            return RouterResult(
                handled=True,
                skill="reminder",
                reply=f"Got it, I'll remind you at {display_time} to {task_text}.",
                mood="happy",
                data={"reminder": rem},
            )

        m_in = re.search(r"\bremind\s+me\s+in\s+(.+?)\s+to\s+(.+)$", text.strip(" .!?"), re.IGNORECASE)
        if m_in:
            dur_sec = self._extract_duration_seconds(m_in.group(1))
            if dur_sec > 0:
                now = self._now_fn()
                target_dt = now + dt.timedelta(seconds=dur_sec)
                display_time = target_dt.strftime("%I:%M %p").lstrip("0")
                task_text = m_in.group(2).strip(" .!?")
                rem = self.storage.add_reminder(task_text, target_dt.timestamp(), display_time)
                human_dur = _format_duration_human(dur_sec)
                return RouterResult(
                    handled=True,
                    skill="reminder",
                    reply=f"Okay, I'll remind you in {human_dur} to {task_text}.",
                    mood="happy",
                    data={"reminder": rem},
                )

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Notes / To-Do List (data/todo.json with optional due dates)
    # -------------------------------------------------------------------------
    def _parse_relative_due_date(self, token: str) -> Optional[Tuple[str, str]]:
        """Parse 'today', 'tomorrow', 'yesterday', weekday name, or 'YYYY-MM-DD' into (iso_date, spoken_label)."""
        raw = token.strip(" .!?").lower()
        today = self._now_fn().date()
        if raw == "today":
            return today.isoformat(), "today"
        if raw == "tomorrow":
            return (today + dt.timedelta(days=1)).isoformat(), "tomorrow"
        if raw == "yesterday":
            return (today - dt.timedelta(days=1)).isoformat(), "yesterday"
        weekdays = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
        if raw in weekdays:
            target_idx = weekdays.index(raw)
            days_ahead = (target_idx - today.weekday()) % 7
            if days_ahead == 0:
                days_ahead = 7
            target_date = today + dt.timedelta(days=days_ahead)
            return target_date.isoformat(), raw.capitalize()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            return raw, raw
        return None

    def _try_todo_list(self, text: str) -> RouterResult:
        clean = text.strip(" .!?")
        low = clean.lower()

        if re.search(
            r"\b(what(?:'s|\s+is)\s+on\s+my\s+(?:to-?do\s+|shopping\s+|grocery\s+)?list|"
            r"read\s+my\s+(?:to-?do\s+)?(?:list|notes)|"
            r"show\s+(?:my\s+)?(?:to-?do\s+)?(?:list|notes)|"
            r"what\s+are\s+my\s+notes)\b",
            low,
        ):
            todos = self.storage.list_todos()
            if not todos:
                return RouterResult(
                    handled=True,
                    skill="todo",
                    reply="Your to-do list is empty.",
                    data={"todos": []},
                )
            today_iso = self._now_fn().date().isoformat()
            tomorrow_iso = (self._now_fn().date() + dt.timedelta(days=1)).isoformat()
            descriptions = []
            for t in todos:
                item_str = str(t["item"])
                due = t.get("due_date")
                if due == today_iso:
                    descriptions.append(f"{item_str} due today")
                elif due == tomorrow_iso:
                    descriptions.append(f"{item_str} for tomorrow")
                elif due and str(due) < today_iso:
                    descriptions.append(f"{item_str} which is overdue")
                elif due:
                    descriptions.append(f"{item_str} due {due}")
                else:
                    descriptions.append(item_str)

            if len(descriptions) == 1:
                joined = descriptions[0]
            else:
                joined = ", ".join(descriptions[:-1]) + f", and {descriptions[-1]}"
            return RouterResult(
                handled=True,
                skill="todo",
                reply=f"You have {len(descriptions)} item" + ("s" if len(descriptions) != 1 else "") + f" on your list: {joined}.",
                data={"todos": todos},
            )

        if re.search(r"\b(clear|empty|delete|reset)\s+my\s+(?:to-?do\s+|shopping\s+)?(?:list|notes)\b", low):
            count = self.storage.clear_todos()
            return RouterResult(
                handled=True,
                skill="todo",
                reply=f"Cleared {count} item" + ("s" if count != 1 else "") + " from your list.",
            )

        # Mark task done: "mark post TikTok done", "mark post TikTok as done", "complete post TikTok"
        m_done = re.search(
            r"\b(?:mark|set|check\s+off|complete)\s+(.+?)\s+(?:as\s+)?(?:done|complete|completed|finished)\b",
            clean,
            re.IGNORECASE,
        )
        if m_done:
            query = m_done.group(1).strip()
            done_task = self.storage.todo_json.mark_done(query)
            if done_task is not None:
                return RouterResult(
                    handled=True,
                    skill="todo",
                    reply=f"Marked {done_task['item']} done.",
                    mood="happy",
                    data={"todo": done_task},
                )
            return RouterResult(
                handled=True,
                skill="todo",
                reply=f"I couldn't find {query} on your to-do list.",
            )

        m_rem = re.search(
            r"\b(?:remove|delete|cross\s+off|take)\s+(.+?)\s+(?:from|off)\s+my\s+(?:to-?do\s+|shopping\s+)?(?:list|notes)\b",
            clean,
            re.IGNORECASE,
        )
        if m_rem:
            item = m_rem.group(1).strip()
            removed = self.storage.remove_todo(item)
            if removed:
                return RouterResult(handled=True, skill="todo", reply=f"Removed {item} from your list.")
            return RouterResult(handled=True, skill="todo", reply=f"I couldn't find {item} on your list.")

        # Add item to list with optional due date:
        # "add post TikTok to my to-do list for tomorrow"
        m_add = re.search(
            r"\b(?:add|put)\s+(.+?)\s+(?:to|on|in)\s+my\s+(?:to-?do\s+|shopping\s+|grocery\s+)?(?:list|notes)"
            r"(?:\s+(?:for|due|by|on)\s+([a-zA-Z0-9_-]+))?$",
            clean,
            re.IGNORECASE,
        )
        if not m_add:
            m_add = re.search(
                r"\b(?:take\s+a\s+note|note\s+to\s+self)[:\s]+(.+?)(?:\s+(?:for|due|by)\s+([a-zA-Z0-9_-]+))?$",
                clean,
                re.IGNORECASE,
            )
        if m_add:
            item = m_add.group(1).strip()
            due_token = m_add.group(2)
            due_iso: Optional[str] = None
            due_label = ""
            if due_token:
                parsed = self._parse_relative_due_date(due_token)
                if parsed is not None:
                    due_iso, due_label = parsed
            todo = self.storage.add_todo(item, due_date=due_iso)
            suffix = f" for {due_label}" if due_label else ""
            return RouterResult(
                handled=True,
                skill="todo",
                reply=f"Added {item} to your list{suffix}.",
                mood="happy",
                data={"todo": todo},
            )

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Time & Date
    # -------------------------------------------------------------------------
    def _try_time_and_date(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")
        now = self._now_fn()

        if re.search(r"\b(what\s+time\s+is\s+it|current\s+time|tell\s+me\s+the\s+time|what's\s+the\s+time|got\s+the\s+time)\b", low):
            t_str = now.strftime("%I:%M %p").lstrip("0")
            return RouterResult(handled=True, skill="time", reply=f"It's {t_str}.")

        if re.search(
            r"\b(what(?:'s|\s+is)\s+(?:today's\s+|the\s+)?date|what\s+day\s+is\s+(?:it|today)|today's\s+date)\b",
            low,
        ):
            d_str = f"{now.strftime('%A, %B')} {now.day}, {now.year}"
            return RouterResult(handled=True, skill="date", reply=f"Today is {d_str}.")

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Weather via Open-Meteo (free, zero API key)
    # -------------------------------------------------------------------------
    def _try_weather(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")
        if not re.search(r"\b(weather|temperature\s+outside|forecast|is\s+it\s+raining|will\s+it\s+rain|how\s+hot\s+is\s+it|how\s+cold\s+is\s+it)\b", low):
            return RouterResult(handled=False)

        w_cfg = self.config.router.weather
        city = w_cfg.city
        lat = w_cfg.latitude
        lon = w_cfg.longitude

        m_city = re.search(r"\b(?:weather|temperature|forecast|rain)\s+(?:in|for|at)\s+([a-zA-Z][a-zA-Z\s]{1,30})$", text.strip(" .!?"), re.IGNORECASE)
        if m_city:
            requested_city = m_city.group(1).strip()
            if requested_city.lower() not in ("today", "right now", "outside", "tomorrow", "this week"):
                geocoded = self._geocode_city(requested_city)
                if geocoded is not None:
                    city, lat, lon = geocoded
                else:
                    return RouterResult(
                        handled=True,
                        skill="weather",
                        reply=f"Sorry, I couldn't find weather coordinates for {requested_city}.",
                        mood="error",
                    )

        unit = "fahrenheit" if w_cfg.temperature_unit.lower().startswith("f") else "celsius"
        unit_label = "degrees Fahrenheit" if unit == "fahrenheit" else "degrees Celsius"

        try:
            resp = self._http.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                    "temperature_unit": unit,
                    "wind_speed_unit": "mph" if unit == "fahrenheit" else "kmh",
                },
            )
            resp.raise_for_status()
            payload = resp.json()
            current = payload.get("current") or {}
            temp = round(float(current.get("temperature_2m", 0.0)))
            code = int(current.get("weather_code", 0))
            condition = _WMO_WEATHER_CODES.get(code, "fair conditions")
            return RouterResult(
                handled=True,
                skill="weather",
                reply=f"Right now in {city}, it's {temp} {unit_label} with {condition}.",
                data={"city": city, "temperature": temp, "condition": condition},
            )
        except Exception:
            return RouterResult(
                handled=True,
                skill="weather",
                reply=f"I couldn't reach Open-Meteo for the {city} weather right now.",
                mood="error",
            )

    def _geocode_city(self, city_query: str) -> Optional[Tuple[str, float, float]]:
        try:
            resp = self._http.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city_query, "count": 1, "language": "en", "format": "json"},
            )
            resp.raise_for_status()
            results = (resp.json() or {}).get("results") or []
            if not results:
                return None
            top = results[0]
            return str(top["name"]), float(top["latitude"]), float(top["longitude"])
        except Exception:
            return None

    # -------------------------------------------------------------------------
    # Skill: Local Music Folder Playback
    # -------------------------------------------------------------------------
    def _try_music(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")

        if re.search(r"\b(stop|pause)\s+(?:the\s+)?(?:music|song|track)\b", low):
            if self._on_stop_audio:
                self._on_stop_audio()
            return RouterResult(handled=True, skill="music", reply="Music stopped.", action="stop")

        if re.search(r"\b(play\s+(?:some\s+)?music|play\s+a\s+song|next\s+song|next\s+track|advance\s+song|play\s+next)\b", low):
            music_dir = self.config.resolve_path(self.config.router.music_dir)
            tracks: List[Path] = []
            if music_dir.is_dir():
                for ext in ("*.wav", "*.mp3", "*.ogg", "*.flac"):
                    tracks.extend(sorted(music_dir.glob(ext)))

            if not tracks:
                return RouterResult(
                    handled=True,
                    skill="music",
                    reply=f"Your music folder at {music_dir.name} is empty. Drop some WAV or MP3 files in there and ask me again!",
                )

            track = tracks[self._music_index % len(tracks)]
            self._music_index += 1
            if self._on_play_music:
                self._on_play_music(track)
            clean_title = track.stem.replace("_", " ").replace("-", " ")
            return RouterResult(
                handled=True,
                skill="music",
                reply=f"Playing {clean_title}.",
                mood="happy",
                data={"track": str(track)},
            )

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: Unit Conversions
    # -------------------------------------------------------------------------
    def _try_unit_conversion(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")

        m = re.search(
            r"\b(?:convert\s+|how\s+many\s+([a-z\s]+?)\s+(?:are\s+)?in\s+)?(-?\d+(?:\.\d+)?)\s*"
            r"(°?f|fahrenheit|°?c|celsius|miles?|mi|kilometers?|kilometres?|km|feet|foot|ft|meters?|metres?|m|inches|inch|in|centimeters?|cm|"
            r"pounds?|lbs?|lb|kilograms?|kg|ounces?|oz|grams?|g|gallons?|gal|liters?|litres?|l|cups?)\s+"
            r"(?:to|in|into)\s+"
            r"(°?f|fahrenheit|°?c|celsius|miles?|mi|kilometers?|kilometres?|km|feet|foot|ft|meters?|metres?|m|inches|inch|in|centimeters?|cm|"
            r"pounds?|lbs?|lb|kilograms?|kg|ounces?|oz|grams?|g|gallons?|gal|liters?|litres?|l|cups?|milliliters?|ml)\b",
            low,
        )
        if not m:
            m_alt = re.search(
                r"\bhow\s+many\s+(grams?|g|kilograms?|kg|pounds?|lbs?|ounces?|oz|kilometers?|km|miles?|meters?|feet|celsius|fahrenheit|milliliters?|ml|liters?|cups?)\s+"
                r"(?:are\s+)?in\s+(-?\d+(?:\.\d+)?)\s+"
                r"(grams?|g|kilograms?|kg|pounds?|lbs?|ounces?|oz|kilometers?|km|miles?|meters?|feet|celsius|fahrenheit|milliliters?|ml|liters?|cups?)\b",
                low,
            )
            if m_alt:
                to_u = m_alt.group(1)
                val = float(m_alt.group(2))
                from_u = m_alt.group(3)
            else:
                return RouterResult(handled=False)
        else:
            val = float(m.group(2))
            from_u = m.group(3)
            to_u = m.group(4)

        result = self._convert_units(val, from_u, to_u)
        if result is None:
            return RouterResult(handled=False)

        out_val, from_label, to_label = result
        return RouterResult(
            handled=True,
            skill="unit_conversion",
            reply=f"{_format_number(val)} {from_label} is {_format_number(out_val)} {to_label}.",
            data={"value": out_val},
        )

    def _convert_units(self, val: float, from_u: str, to_u: str) -> Optional[Tuple[float, str, str]]:
        def _canon(u: str) -> str:
            u = u.strip().lower().lstrip("°")
            aliases = {
                "f": "fahrenheit", "fahrenheit": "fahrenheit",
                "c": "celsius", "celsius": "celsius",
                "mi": "miles", "mile": "miles", "miles": "miles",
                "km": "kilometers", "kilometer": "kilometers", "kilometers": "kilometers", "kilometre": "kilometers", "kilometres": "kilometers",
                "ft": "feet", "foot": "feet", "feet": "feet",
                "m": "meters", "meter": "meters", "meters": "meters", "metre": "meters", "metres": "meters",
                "in": "inches", "inch": "inches", "inches": "inches",
                "cm": "centimeters", "centimeter": "centimeters", "centimeters": "centimeters",
                "lb": "pounds", "lbs": "pounds", "pound": "pounds", "pounds": "pounds",
                "kg": "kilograms", "kilogram": "kilograms", "kilograms": "kilograms",
                "oz": "ounces", "ounce": "ounces", "ounces": "ounces",
                "g": "grams", "gram": "grams", "grams": "grams",
                "gal": "gallons", "gallon": "gallons", "gallons": "gallons",
                "l": "liters", "liter": "liters", "liters": "liters", "litre": "liters", "litres": "liters",
                "cup": "cups", "cups": "cups",
                "ml": "milliliters", "milliliter": "milliliters", "milliliters": "milliliters",
            }
            return aliases.get(u, u)

        f_c = _canon(from_u)
        t_c = _canon(to_u)

        if f_c == "fahrenheit" and t_c == "celsius":
            return (val - 32.0) * 5.0 / 9.0, "degrees Fahrenheit", "degrees Celsius"
        if f_c == "celsius" and t_c == "fahrenheit":
            return (val * 9.0 / 5.0) + 32.0, "degrees Celsius", "degrees Fahrenheit"

        factors: Dict[Tuple[str, str], float] = {
            ("miles", "kilometers"): 1.609344,
            ("kilometers", "miles"): 0.621371,
            ("feet", "meters"): 0.3048,
            ("meters", "feet"): 3.28084,
            ("inches", "centimeters"): 2.54,
            ("centimeters", "inches"): 0.393701,
            ("pounds", "kilograms"): 0.45359237,
            ("kilograms", "pounds"): 2.20462262,
            ("ounces", "grams"): 28.349523,
            ("grams", "ounces"): 0.03527396,
            ("gallons", "liters"): 3.78541,
            ("liters", "gallons"): 0.264172,
            ("cups", "milliliters"): 236.588,
            ("milliliters", "cups"): 1.0 / 236.588,
            ("liters", "milliliters"): 1000.0,
            ("milliliters", "liters"): 0.001,
            ("kilograms", "grams"): 1000.0,
            ("grams", "kilograms"): 0.001,
        }
        factor = factors.get((f_c, t_c))
        if factor is not None:
            return val * factor, f_c, t_c
        return None

    # -------------------------------------------------------------------------
    # Skill: Simple Math
    # -------------------------------------------------------------------------
    def _try_math(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")

        m_pct = re.search(r"\b(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(\d+(?:\.\d+)?)\b", low)
        if m_pct:
            pct = float(m_pct.group(1))
            base = float(m_pct.group(2))
            ans = (pct / 100.0) * base
            return RouterResult(
                handled=True,
                skill="math",
                reply=f"{_format_number(pct)} percent of {_format_number(base)} is {_format_number(ans)}.",
                data={"answer": ans},
            )

        m_sqrt = re.search(r"\bsquare\s+root\s+of\s+(\d+(?:\.\d+)?)\b", low)
        if m_sqrt:
            val = float(m_sqrt.group(1))
            ans = math.sqrt(val)
            return RouterResult(
                handled=True,
                skill="math",
                reply=f"The square root of {_format_number(val)} is {_format_number(ans)}.",
                data={"answer": ans},
            )

        expr = re.sub(r"^(?:what(?:'s|\s+is)|calculate|compute|how\s+much\s+is)\s+", "", low).strip()
        expr = re.sub(r"\bplus\b", "+", expr)
        expr = re.sub(r"\bminus\b", "-", expr)
        expr = re.sub(r"\b(?:times|multiplied\s+by)\b", "*", expr)
        expr = re.sub(r"\b(?:divided\s+by|over)\b", "/", expr)
        expr = re.sub(r"\b(?:to\s+the\s+power\s+of|raised\s+to)\b", "**", expr)
        expr = re.sub(r"\bsquared\b", "**2", expr)
        expr = re.sub(r"\bcubed\b", "**3", expr)
        expr = re.sub(r"\bx\b", "*", expr)

        if re.fullmatch(r"[\d\s().+\-*/]+", expr) and re.search(r"[+\-*/]", expr) and re.search(r"\d", expr):
            try:
                tree = ast.parse(expr, mode="eval")
                ans = _eval_math_ast(tree)
                return RouterResult(
                    handled=True,
                    skill="math",
                    reply=f"That's {_format_number(ans)}.",
                    data={"answer": ans},
                )
            except Exception:
                return RouterResult(handled=False)

        return RouterResult(handled=False)

    # -------------------------------------------------------------------------
    # Skill: "What can you do?" Help
    # -------------------------------------------------------------------------
    def _try_help(self, text: str) -> RouterResult:
        low = text.lower().strip(" .!?")
        if re.search(
            r"\b(what\s+can\s+you\s+do|help\s+me|what\s+are\s+your\s+(?:skills|commands)|how\s+can\s+you\s+help|^help$)\b",
            low,
        ):
            return RouterResult(
                handled=True,
                skill="help",
                reply=(
                    "I can control your Hubspace lights, set timers and alarms, save reminders and to-do lists, "
                    "tell you the time, date, and weather, do quick math and conversions, play music, or chat locally!"
                ),
            )
        return RouterResult(handled=False)
