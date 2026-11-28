"""Conversational Daily Brief for Tolu:
1. Tallahassee Weather from Open-Meteo (current temp, high/low, rain chance)
2. Today's Calendar Events from private iCal (.ics) URL stored ONLY in `.env` as `CALENDAR_ICS_URL`
3. Local To-Do List (`data/todo.json`): tasks due today and anything overdue
"""

from __future__ import annotations

import datetime as dt
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx
from dotenv import load_dotenv

from tolu.config import ToluConfig
from tolu.storage import JsonTodoStore

logger = logging.getLogger(__name__)

_WMO_BRIEF_CONDITIONS: Dict[int, str] = {
    0: "clear skies",
    1: "mostly clear skies",
    2: "partly cloudy skies",
    3: "overcast skies",
    45: "fog",
    48: "freezing fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    80: "rain showers",
    81: "moderate rain showers",
    82: "heavy showers",
    95: "thunderstorms",
}


def parse_ics_events_for_date(ics_text: str, target_date: dt.date) -> List[Dict[str, str]]:
    """Parse an iCalendar (.ics) string and return events occurring on `target_date`."""
    if not ics_text:
        return []

    # Unfold RFC 5545 folded lines (CRLF + space/tab)
    unfolded = re.sub(r"\r?\n[ \t]", "", ics_text)
    target_ymd = target_date.strftime("%Y%m%d")

    events: List[Dict[str, str]] = []
    in_event = False
    summary = ""
    dtstart_raw = ""

    for raw_line in unfolded.splitlines():
        line = raw_line.strip()
        if line == "BEGIN:VEVENT":
            in_event = True
            summary = ""
            dtstart_raw = ""
        elif line == "END:VEVENT" and in_event:
            in_event = False
            if summary and dtstart_raw.startswith(target_ymd):
                time_display = "all day"
                m_time = re.search(r"T(\d{2})(\d{2})", dtstart_raw)
                if m_time:
                    hour = int(m_time.group(1))
                    minute = int(m_time.group(2))
                    t_obj = dt.time(hour % 24, minute % 60)
                    time_display = t_obj.strftime("%I:%M %p").lstrip("0")
                events.append({"title": summary, "time": time_display, "raw": dtstart_raw})
        elif in_event:
            if line.startswith("SUMMARY"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    summary = parts[1].replace(r"\,", ",").replace(r"\;", ";").strip()
            elif line.startswith("DTSTART"):
                parts = line.split(":", 1)
                if len(parts) == 2:
                    dtstart_raw = parts[1].strip()

    events.sort(key=lambda e: e["raw"])
    return events


class DailyBriefBuilder:
    """Builds a natural, conversational (<30s) morning / daily brief."""

    def __init__(
        self,
        config: ToluConfig,
        todo_store: Optional[JsonTodoStore] = None,
        http_client: Optional[httpx.Client] = None,
        now_fn: Callable[[], dt.datetime] = dt.datetime.now,
        env_path: Optional[str | Path] = None,
    ) -> None:
        self._config = config
        self._todo = todo_store or JsonTodoStore(config.resolve_path(config.router.todo_file))
        self._http = http_client or httpx.Client(timeout=config.router.weather.timeout_sec)
        self._now_fn = now_fn
        self._env_path = Path(env_path) if env_path else config.resolve_path(".env")

    def _get_calendar_ics_url(self) -> str:
        """Read `CALENDAR_ICS_URL` strictly from `.env` (never logged or printed)."""
        if self._env_path.is_file():
            load_dotenv(dotenv_path=self._env_path, override=False)
        else:
            load_dotenv(override=False)
        return os.environ.get("CALENDAR_ICS_URL", "").strip()

    def _fetch_weather_sentence(self) -> str:
        w_cfg = self._config.router.weather
        city = w_cfg.city
        unit = "fahrenheit" if w_cfg.temperature_unit.lower().startswith("f") else "celsius"

        try:
            resp = self._http.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": w_cfg.latitude,
                    "longitude": w_cfg.longitude,
                    "current": "temperature_2m,weather_code",
                    "daily": "temperature_2m_max,temperature_2m_min,precipitation_probability_max",
                    "temperature_unit": unit,
                    "timezone": "auto",
                    "forecast_days": 1,
                },
            )
            resp.raise_for_status()
            data = resp.json() or {}
            current = data.get("current") or {}
            daily = data.get("daily") or {}

            curr_temp = round(float(current.get("temperature_2m", 0.0)))
            code = int(current.get("weather_code", 0))
            cond = _WMO_BRIEF_CONDITIONS.get(code, "fair conditions")

            highs = daily.get("temperature_2m_max") or []
            lows = daily.get("temperature_2m_min") or []
            rain_probs = daily.get("precipitation_probability_max") or []

            high_val = round(float(highs[0])) if highs else curr_temp
            low_val = round(float(lows[0])) if lows else curr_temp
            rain_pct = int(round(float(rain_probs[0]))) if rain_probs and rain_probs[0] is not None else 0

            rain_clause = (
                f"with a {rain_pct} percent chance of rain"
                if rain_pct >= 20
                else "and minimal chance of rain"
            )
            return (
                f"In {city}, it's currently {curr_temp} degrees with {cond}, "
                f"heading for a high of {high_val} and a low of {low_val} {rain_clause}."
            )
        except Exception as exc:
            logger.debug("Daily brief weather lookup failed: %s", exc)
            return f"I couldn't reach Open-Meteo for the {city} forecast right now."

    def _fetch_calendar_sentence(self, today: dt.date) -> str:
        ics_url = self._get_calendar_ics_url()
        if not ics_url:
            return ""
        try:
            resp = self._http.get(ics_url)
            resp.raise_for_status()
            events = parse_ics_events_for_date(resp.text, today)
            if not events:
                return "Your calendar is clear for today."
            parts = []
            for ev in events[:3]:
                if ev["time"] == "all day":
                    parts.append(f"{ev['title']} all day")
                else:
                    parts.append(f"{ev['title']} at {ev['time']}")
            if len(parts) == 1:
                return f"On your calendar today, you have {parts[0]}."
            joined = ", ".join(parts[:-1]) + f", and {parts[-1]}"
            return f"On your calendar today, you have {joined}."
        except Exception as exc:
            logger.warning("Calendar .ics fetch failed (%s)", type(exc).__name__)
            return "I couldn't load your calendar feed right now."

    def _fetch_todo_sentence(self, today: dt.date) -> str:
        cats = self._todo.categorize_by_due_date(today.isoformat())
        due_today = [str(t["item"]) for t in cats["due_today"]]
        overdue = [str(t["item"]) for t in cats["overdue"]]
        unscheduled = [str(t["item"]) for t in cats["unscheduled"]]

        clauses: List[str] = []
        if overdue:
            clauses.append(
                f"you have {len(overdue)} overdue task"
                + ("s: " if len(overdue) != 1 else ": ")
                + ", ".join(overdue[:3])
            )
        if due_today:
            clauses.append(
                f"due today: {', '.join(due_today[:4])}"
            )
        elif not overdue and unscheduled:
            clauses.append(
                f"on your to-do list: {', '.join(unscheduled[:3])}"
            )

        if not clauses:
            return "You have nothing due on your to-do list today."
        return "For tasks, " + ", and ".join(clauses) + "."

    def build_brief(self) -> str:
        """Compile the conversational morning/daily brief (<30 seconds spoken)."""
        now = self._now_fn()
        today = now.date()
        hour = now.hour
        greeting = "Morning." if hour < 12 else ("Afternoon." if hour < 17 else "Evening.")

        segments = [
            greeting,
            self._fetch_weather_sentence(),
        ]
        cal_sent = self._fetch_calendar_sentence(today)
        if cal_sent:
            segments.append(cal_sent)
        segments.append(self._fetch_todo_sentence(today))
        return " ".join(s for s in segments if s).strip()
