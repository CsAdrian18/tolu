"""Local SQLite storage (timers, reminders), local JSON persistent memory (`data/memory.json`), and local JSON to-do list (`data/todo.json`)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional


class PersistentMemory:
    """Thread-safe persistent fact memory stored locally in `data/memory.json` (never synced)."""

    def __init__(
        self,
        memory_path: str | Path = "data/memory.json",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._path = Path(memory_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_data(self) -> List[Dict[str, Any]]:
        if not self._path.is_file():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("facts"), list):
                return list(raw["facts"])
            if isinstance(raw, list):
                return list(raw)
        except Exception:
            pass
        return []

    def _write_data(self, facts: List[Dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"facts": facts, "updated_at": self._clock()}
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def remember(self, fact: str) -> Dict[str, Any]:
        """Store a personal fact in `data/memory.json` (deduplicating case-insensitively)."""
        clean = fact.strip(" .!?")
        with self._lock:
            facts = self._read_data()
            for existing in facts:
                if str(existing.get("fact", "")).lower() == clean.lower():
                    return existing
            next_id = max((int(f.get("id", 0)) for f in facts), default=0) + 1
            entry = {
                "id": next_id,
                "fact": clean,
                "created_at": self._clock(),
            }
            facts.append(entry)
            self._write_data(facts)
            return entry

    def list_facts(self) -> List[Dict[str, Any]]:
        with self._lock:
            return self._read_data()

    def forget(self, query: str) -> bool:
        q = query.strip().lower()
        if not q:
            return False
        with self._lock:
            facts = self._read_data()
            remaining = [f for f in facts if q not in str(f.get("fact", "")).lower()]
            if len(remaining) == len(facts):
                return False
            self._write_data(remaining)
            return True

    def clear(self) -> int:
        with self._lock:
            facts = self._read_data()
            count = len(facts)
            self._write_data([])
            return count

    def format_for_prompt(self, user_name: str = "Adrian") -> str:
        """Format remembered facts for injection into Tolu's LLM system prompt."""
        facts = self.list_facts()
        if not facts:
            return ""
        lines = [f"- {f['fact']}" for f in facts if f.get("fact")]
        if not lines:
            return ""
        return f"\n\nThings you remember about {user_name} (use naturally when relevant):\n" + "\n".join(lines)


class JsonTodoStore:
    """Thread-safe local JSON to-do list stored in `data/todo.json` with optional ISO due dates."""

    def __init__(
        self,
        todo_path: str | Path = "data/todo.json",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._path = Path(todo_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._lock = threading.RLock()

    @property
    def path(self) -> Path:
        return self._path

    def _read_tasks(self) -> List[Dict[str, Any]]:
        if not self._path.is_file():
            return []
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("tasks"), list):
                return list(raw["tasks"])
            if isinstance(raw, list):
                return list(raw)
        except Exception:
            pass
        return []

    def _write_tasks(self, tasks: List[Dict[str, Any]]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"tasks": tasks, "updated_at": self._clock()}
        self._path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_task(self, task: str, due_date: Optional[str] = None) -> Dict[str, Any]:
        """Add a task with an optional `YYYY-MM-DD` due date to `data/todo.json`."""
        clean_task = task.strip(" .!?")
        with self._lock:
            tasks = self._read_tasks()
            next_id = max((int(t.get("id", 0)) for t in tasks), default=0) + 1
            entry: Dict[str, Any] = {
                "id": next_id,
                "item": clean_task,
                "due_date": due_date,
                "completed": False,
                "created_at": self._clock(),
            }
            tasks.append(entry)
            self._write_tasks(tasks)
            return entry

    def list_open_tasks(self) -> List[Dict[str, Any]]:
        """Return all uncompleted tasks in `data/todo.json`."""
        with self._lock:
            tasks = self._read_tasks()
            return [t for t in tasks if not t.get("completed", False)]

    def mark_done(self, query: str) -> Optional[Dict[str, Any]]:
        """Mark the first open task matching `query` as completed and return it."""
        q = query.strip(" .!?").lower()
        if not q:
            return None
        with self._lock:
            tasks = self._read_tasks()
            for t in tasks:
                if not t.get("completed", False) and q in str(t.get("item", "")).lower():
                    t["completed"] = True
                    t["completed_at"] = self._clock()
                    self._write_tasks(tasks)
                    return t
            return None

    def clear_open_tasks(self) -> int:
        """Mark all open tasks as completed and return how many were cleared."""
        with self._lock:
            tasks = self._read_tasks()
            count = 0
            for t in tasks:
                if not t.get("completed", False):
                    t["completed"] = True
                    count += 1
            self._write_tasks(tasks)
            return count

    def categorize_by_due_date(self, today_iso: Optional[str] = None) -> Dict[str, List[Dict[str, Any]]]:
        """Group open tasks into `due_today`, `overdue`, `upcoming`, and `unscheduled`."""
        today_str = today_iso or dt.date.today().isoformat()
        due_today: List[Dict[str, Any]] = []
        overdue: List[Dict[str, Any]] = []
        upcoming: List[Dict[str, Any]] = []
        unscheduled: List[Dict[str, Any]] = []

        for t in self.list_open_tasks():
            due = t.get("due_date")
            if not due:
                unscheduled.append(t)
            elif str(due) == today_str:
                due_today.append(t)
            elif str(due) < today_str:
                overdue.append(t)
            else:
                upcoming.append(t)

        return {
            "due_today": due_today,
            "overdue": overdue,
            "upcoming": upcoming,
            "unscheduled": unscheduled,
        }


class ToluStorage:
    """Thread-safe local SQLite storage for reminders, to-do notes, and active timers."""

    def __init__(
        self,
        db_path: str | Path = "data/tolu.db",
        todo_path: Optional[str | Path] = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_todo_path = Path(todo_path) if todo_path else (self._db_path.parent / "todo.json")
        self.todo_json = JsonTodoStore(resolved_todo_path, clock=clock)
        self._clock = clock
        self._lock = threading.RLock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS timers (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    label TEXT NOT NULL DEFAULT 'Timer',
                    duration_sec REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    fired INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    due_at REAL NOT NULL,
                    due_display TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    completed INTEGER NOT NULL DEFAULT 0
                );
                """
            )
            conn.commit()

    # -------------------------------------------------------------------------
    # Timers & Alarms
    # -------------------------------------------------------------------------
    def add_timer(self, duration_sec: float, label: str = "Timer") -> Dict[str, Any]:
        now = self._clock()
        expires_at = now + max(1.0, float(duration_sec))
        clean_label = (label or "Timer").strip() or "Timer"
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO timers (label, duration_sec, expires_at, created_at, fired) VALUES (?, ?, ?, ?, 0)",
                (clean_label, float(duration_sec), expires_at, now),
            )
            conn.commit()
            timer_id = int(cur.lastrowid or 0)
        return {
            "id": timer_id,
            "label": clean_label,
            "duration_sec": float(duration_sec),
            "expires_at": expires_at,
            "remaining_sec": max(0, int(round(expires_at - now))),
        }

    def list_active_timers(self) -> List[Dict[str, Any]]:
        now = self._clock()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, label, duration_sec, expires_at FROM timers WHERE fired = 0 AND expires_at > ? ORDER BY expires_at ASC",
                (now,),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "label": str(r["label"]),
                "duration_sec": float(r["duration_sec"]),
                "expires_at": float(r["expires_at"]),
                "remaining_sec": max(0, int(round(float(r["expires_at"]) - now))),
            }
            for r in rows
        ]

    def pop_expired_timers(self) -> List[Dict[str, Any]]:
        now = self._clock()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, label, duration_sec, expires_at FROM timers WHERE fired = 0 AND expires_at <= ? ORDER BY expires_at ASC",
                (now,),
            ).fetchall()
            if rows:
                ids = [int(r["id"]) for r in rows]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(f"UPDATE timers SET fired = 1 WHERE id IN ({placeholders})", ids)
                conn.commit()
        return [
            {
                "id": int(r["id"]),
                "label": str(r["label"]),
                "duration_sec": float(r["duration_sec"]),
                "expires_at": float(r["expires_at"]),
            }
            for r in rows
        ]

    def cancel_timers(self, label: Optional[str] = None) -> int:
        with self._lock, self._connect() as conn:
            if label and label.strip():
                cur = conn.execute(
                    "UPDATE timers SET fired = 1 WHERE fired = 0 AND LOWER(label) LIKE ?",
                    (f"%{label.strip().lower()}%",),
                )
            else:
                cur = conn.execute("UPDATE timers SET fired = 1 WHERE fired = 0")
            conn.commit()
            return int(cur.rowcount or 0)

    # -------------------------------------------------------------------------
    # Reminders
    # -------------------------------------------------------------------------
    def add_reminder(self, text: str, due_at: float, due_display: str) -> Dict[str, Any]:
        now = self._clock()
        clean_text = text.strip()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (text, due_at, due_display, created_at, completed) VALUES (?, ?, ?, ?, 0)",
                (clean_text, float(due_at), due_display, now),
            )
            conn.commit()
            rem_id = int(cur.lastrowid or 0)
        return {
            "id": rem_id,
            "text": clean_text,
            "due_at": float(due_at),
            "due_display": due_display,
        }

    def list_reminders(self, include_completed: bool = False) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            if include_completed:
                rows = conn.execute(
                    "SELECT id, text, due_at, due_display, completed FROM reminders ORDER BY due_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id, text, due_at, due_display, completed FROM reminders WHERE completed = 0 ORDER BY due_at ASC"
                ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "text": str(r["text"]),
                "due_at": float(r["due_at"]),
                "due_display": str(r["due_display"]),
                "completed": bool(r["completed"]),
            }
            for r in rows
        ]

    def pop_due_reminders(self) -> List[Dict[str, Any]]:
        now = self._clock()
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, text, due_at, due_display FROM reminders WHERE completed = 0 AND due_at <= ? ORDER BY due_at ASC",
                (now,),
            ).fetchall()
            if rows:
                ids = [int(r["id"]) for r in rows]
                placeholders = ",".join("?" for _ in ids)
                conn.execute(f"UPDATE reminders SET completed = 1 WHERE id IN ({placeholders})", ids)
                conn.commit()
        return [
            {
                "id": int(r["id"]),
                "text": str(r["text"]),
                "due_at": float(r["due_at"]),
                "due_display": str(r["due_display"]),
            }
            for r in rows
        ]

    def clear_reminders(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE reminders SET completed = 1 WHERE completed = 0")
            conn.commit()
            return int(cur.rowcount or 0)

    # -------------------------------------------------------------------------
    # Notes / To-Do List (delegated to local data/todo.json via self.todo_json)
    # -------------------------------------------------------------------------
    def add_todo(self, item: str, due_date: Optional[str] = None) -> Dict[str, Any]:
        return self.todo_json.add_task(item, due_date=due_date)

    def list_todos(self) -> List[Dict[str, Any]]:
        return self.todo_json.list_open_tasks()

    def remove_todo(self, item_query: str) -> bool:
        return self.todo_json.mark_done(item_query) is not None

    def clear_todos(self) -> int:
        return self.todo_json.clear_open_tasks()
