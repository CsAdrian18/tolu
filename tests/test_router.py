"""Unit tests for Tolu's Fast Intent Router, Hubspace smart light commands, and every built-in local skill."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from tolu.config import ToluConfig
from tolu.router import FastIntentRouter, RouterResult
from tolu.smart_light import HubspaceLightController
from tolu.storage import ToluStorage


@pytest.fixture()
def router_setup(tmp_path: Path):
    cfg = ToluConfig(base_dir=tmp_path)
    cfg.router.db_path = "data/test_tolu.db"
    cfg.router.music_dir = "music"
    cfg.router.weather.city = "Austin"
    cfg.router.weather.latitude = 30.2672
    cfg.router.weather.longitude = -97.7431
    cfg.router.weather.temperature_unit = "fahrenheit"

    fixed_now = dt.datetime(2026, 11, 21, 14, 30, 0)
    storage = ToluStorage(
        tmp_path / "data" / "test_tolu.db",
        todo_path=tmp_path / "data" / "todo.json",
        clock=lambda: fixed_now.timestamp(),
    )
    mock_http = MagicMock()
    mock_lights = MagicMock(spec=HubspaceLightController)
    mock_lights.turn_on.return_value = (True, "Turned the lights on.")
    mock_lights.turn_off.return_value = (True, "Turned the lights off.")
    mock_lights.set_brightness.side_effect = lambda pct, light_name=None: (
        True,
        f"Set the lights to {pct} percent.",
    )
    mock_lights.set_color.side_effect = lambda color, light_name=None: (
        True,
        f"Changed the lights to {color}.",
    )

    router = FastIntentRouter(
        config=cfg,
        storage=storage,
        light_controller=mock_lights,
        http_client=mock_http,
        now_fn=lambda: fixed_now,
    )
    return router, storage, mock_http, mock_lights, tmp_path


def test_strip_wake_prefix_and_mishears(router_setup) -> None:
    router, _, _, _, _ = router_setup
    assert router.strip_wake_prefix("Hey Tolu, what time is it?") == "what time is it?"
    assert router.strip_wake_prefix("Hi Tulu set a timer for 5 minutes") == "set a timer for 5 minutes"
    assert router.strip_wake_prefix("Cholu, add milk to my list") == "add milk to my list"
    assert router.strip_wake_prefix("Toolu what is 5 plus 5") == "what is 5 plus 5"
    assert router.strip_wake_prefix("Okay Tolo, stop") == "stop"


def test_hubspace_smart_light_commands_and_unreachable_fallback(router_setup) -> None:
    router, _, _, mock_lights, _ = router_setup

    r_off = router.route("Tolu, lights off")
    assert r_off.handled is True
    assert r_off.skill == "smart_light"
    assert r_off.reply == "Turned the lights off."
    assert r_off.mood == "happy"
    mock_lights.turn_off.assert_called_once()

    r_on = router.route("Hey Tolu, turn on the lights")
    assert r_on.handled is True
    assert r_on.skill == "smart_light"
    assert r_on.reply == "Turned the lights on."
    mock_lights.turn_on.assert_called_once()

    r_bright = router.route("Tolu, set the lights to 50 percent")
    assert r_bright.handled is True
    assert r_bright.skill == "smart_light"
    assert "50 percent" in r_bright.reply

    r_color = router.route("Tolu, make the lights coral")
    assert r_color.handled is True
    assert r_color.skill == "smart_light"
    assert "coral" in r_color.reply

    # Simulate unreachable light
    mock_lights.turn_off.return_value = (
        False,
        "I couldn't reach your Hubspace light right now. It might be offline or unreachable.",
    )
    r_err = router.route("Tolu, lights off")
    assert r_err.handled is True
    assert r_err.mood == "error"
    assert "couldn't reach your Hubspace light" in r_err.reply


def test_timers_and_alarms_skill(router_setup) -> None:
    router, storage, _, _, _ = router_setup

    res = router.route("Hey Tolu, set a timer for 10 minutes")
    assert res.handled is True
    assert res.skill == "timer"
    assert "10 minutes" in res.reply
    assert len(storage.list_active_timers()) == 1

    res_status = router.route("how much time is left on my timer?")
    assert res_status.handled is True
    assert "10 minutes left" in res_status.reply

    res_alarm = router.route("set an alarm for 7:30 am")
    assert res_alarm.handled is True
    assert res_alarm.skill == "alarm"
    assert "7:30 AM" in res_alarm.reply
    assert len(storage.list_active_timers()) == 2

    res_cancel = router.route("cancel the timer")
    assert res_cancel.handled is True
    assert "Canceled 2 timers" in res_cancel.reply
    assert len(storage.list_active_timers()) == 0


def test_reminders_sqlite_skill(router_setup) -> None:
    router, storage, _, _, _ = router_setup

    r1 = router.route("remind me at 6 to call mom")
    assert r1.handled is True
    assert r1.skill == "reminder"
    assert "6:00 PM" in r1.reply
    assert "call mom" in r1.reply

    r2 = router.route("remind me in 20 minutes to stretch")
    assert r2.handled is True
    assert "20 minutes" in r2.reply
    assert "stretch" in r2.reply

    rems = storage.list_reminders()
    assert len(rems) == 2

    r_list = router.route("what are my reminders?")
    assert r_list.handled is True
    assert "call mom" in r_list.reply
    assert "stretch" in r_list.reply

    r_clear = router.route("clear my reminders")
    assert r_clear.handled is True
    assert len(storage.list_reminders()) == 0


def test_time_and_date_skill(router_setup) -> None:
    router, _, _, _, _ = router_setup

    t_res = router.route("what time is it?")
    assert t_res.handled is True
    assert t_res.skill == "time"
    assert "2:30 PM" in t_res.reply

    d_res = router.route("what's today's date?")
    assert d_res.handled is True
    assert d_res.skill == "date"
    assert "Saturday, November 21, 2026" in d_res.reply


def test_weather_open_meteo_skill(router_setup) -> None:
    router, _, mock_http, _, _ = router_setup

    fake_resp = MagicMock()
    fake_resp.raise_for_status.return_value = None
    fake_resp.json.return_value = {
        "current": {
            "temperature_2m": 74.2,
            "weather_code": 1,
            "wind_speed_10m": 8.5,
        }
    }
    mock_http.get.return_value = fake_resp

    res = router.route("what's the weather outside?")
    assert res.handled is True
    assert res.skill == "weather"
    assert "Austin" in res.reply
    assert "74 degrees Fahrenheit" in res.reply
    assert "mostly clear skies" in res.reply


def test_volume_and_stop_skill(router_setup) -> None:
    router, _, _, _, _ = router_setup

    r_up = router.route("volume up")
    assert r_up.handled is True
    assert r_up.skill == "volume"
    assert "100 percent" in r_up.reply

    r_down = router.route("volume down")
    assert r_down.handled is True
    assert "85 percent" in r_down.reply

    r_set = router.route("set volume to 40 percent")
    assert r_set.handled is True
    assert "40 percent" in r_set.reply

    r_stop = router.route("stop")
    assert r_stop.handled is True
    assert r_stop.action == "stop"


def test_notes_and_todo_list_sqlite_skill(router_setup) -> None:
    router, storage, _, _, _ = router_setup

    r_add1 = router.route("Hey Tolu, add post TikTok to my to-do list for tomorrow")
    assert r_add1.handled is True
    assert r_add1.skill == "todo"
    assert "Added post TikTok to your list for tomorrow" in r_add1.reply
    assert storage.todo_json.list_open_tasks()[0]["due_date"] == "2026-11-22"

    r_add2 = router.route("put almond milk on my to-do list")
    assert r_add2.handled is True
    assert "Added almond milk" in r_add2.reply

    r_read = router.route("what's on my list?")
    assert r_read.handled is True
    assert "post TikTok for tomorrow, and almond milk" in r_read.reply

    r_done = router.route("mark post TikTok done")
    assert r_done.handled is True
    assert "Marked post TikTok done" in r_done.reply
    assert len(storage.list_todos()) == 1

    r_clear = router.route("clear my list")
    assert r_clear.handled is True
    assert len(storage.list_todos()) == 0


def test_daily_brief_weather_calendar_and_todo(router_setup) -> None:
    router, storage, mock_http, _, tmp_path = router_setup

    # Seed an overdue task and a task due today (2026-11-21)
    storage.add_todo("pay electricity bill", due_date="2026-11-20")
    storage.add_todo("post TikTok", due_date="2026-11-21")

    # Mock Open-Meteo response for Tallahassee
    router.config.router.weather.city = "Tallahassee"
    fake_weather = MagicMock()
    fake_weather.raise_for_status.return_value = None
    fake_weather.json.return_value = {
        "current": {"temperature_2m": 68.4, "weather_code": 1},
        "daily": {
            "temperature_2m_max": [75.2],
            "temperature_2m_min": [52.1],
            "precipitation_probability_max": [30],
        },
    }
    mock_http.get.return_value = fake_weather

    res = router.route("good morning")
    assert res.handled is True
    assert res.skill == "daily_brief"
    assert "Tallahassee" in res.reply
    assert "68 degrees" in res.reply
    assert "high of 75 and a low of 52" in res.reply
    assert "30 percent chance of rain" in res.reply
    assert "pay electricity bill" in res.reply
    assert "post TikTok" in res.reply


def test_music_skill(router_setup) -> None:
    router, _, _, _, tmp_path = router_setup

    r_empty = router.route("play some music")
    assert r_empty.handled is True
    assert r_empty.skill == "music"
    assert "empty" in r_empty.reply

    music_dir = tmp_path / "music"
    music_dir.mkdir(parents=True, exist_ok=True)
    track = music_dir / "lofi_chill_beats.wav"
    track.write_bytes(b"RIFF_FAKE")

    r_play = router.route("play music")
    assert r_play.handled is True
    assert "Playing lofi chill beats" in r_play.reply

    r_stop = router.route("stop music")
    assert r_stop.handled is True
    assert r_stop.action == "stop"


def test_math_and_unit_conversions_skill(router_setup) -> None:
    router, _, _, _, _ = router_setup

    r_mul = router.route("what is 25 times 14?")
    assert r_mul.handled is True
    assert r_mul.skill == "math"
    assert "350" in r_mul.reply

    r_pct = router.route("what is 15 percent of 240?")
    assert r_pct.handled is True
    assert "36" in r_pct.reply

    r_sqrt = router.route("square root of 81")
    assert r_sqrt.handled is True
    assert "9" in r_sqrt.reply

    r_conv1 = router.route("convert 10 miles to km")
    assert r_conv1.handled is True
    assert r_conv1.skill == "unit_conversion"
    assert "16.09 kilometers" in r_conv1.reply

    r_conv2 = router.route("72 fahrenheit in celsius")
    assert r_conv2.handled is True
    assert "22.22 degrees Celsius" in r_conv2.reply

    r_conv3 = router.route("how many grams in 5 ounces")
    assert r_conv3.handled is True
    assert "141.75 grams" in r_conv3.reply


def test_help_and_custom_skill_registration(router_setup) -> None:
    router, _, _, _, _ = router_setup

    r_help = router.route("what can you do?")
    assert r_help.handled is True
    assert r_help.skill == "help"
    assert "Hubspace lights" in r_help.reply

    # Persistent facts memory skill (data/memory.json)
    r_mem_add = router.route("Hey Tolu, remember that my favorite drink is an iced cortado")
    assert r_mem_add.handled is True
    assert r_mem_add.skill == "memory"
    assert "iced cortado" in r_mem_add.reply

    r_mem_list = router.route("what do you remember about me?")
    assert r_mem_list.handled is True
    assert "iced cortado" in r_mem_list.reply

    r_mem_forget = router.route("forget that my favorite drink is an iced cortado")
    assert r_mem_forget.handled is True
    assert len(router.memory.list_facts()) == 0

    router.register_skill(
        "coin_flip",
        r"\bflip\s+a\s+coin\b",
        lambda text, m: RouterResult(handled=True, skill="coin_flip", reply="It landed on heads!"),
    )
    r_custom = router.route("Hey Tolu, flip a coin")
    assert r_custom.handled is True
    assert r_custom.skill == "coin_flip"
    assert r_custom.reply == "It landed on heads!"

    r_unmatched = router.route("Tell me a bedtime story about a friendly robot")
    assert r_unmatched.handled is False
