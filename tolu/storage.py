"""Local SQLite storage (timers, reminders, to-dos) and local JSON persistent memory (`data/memory.json`)."""

from __future__ import annotations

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


class ToluStorage:
    """Thread-safe local SQLite storage for reminders, to-do notes, and active timers."""

    def __init__(
        self,
        db_path: str | Path = "data/tolu.db",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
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

                CREATE TABLE IF NOT EXISTS todos (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item TEXT NOT NULL,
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
    # Notes / To-Do List
    # -------------------------------------------------------------------------
    def add_todo(self, item: str) -> Dict[str, Any]:
        now = self._clock()
        clean_item = item.strip()
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO todos (item, created_at, completed) VALUES (?, ?, 0)",
                (clean_item, now),
            )
            conn.commit()
            todo_id = int(cur.lastrowid or 0)
        return {"id": todo_id, "item": clean_item}

    def list_todos(self) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT id, item, created_at FROM todos WHERE completed = 0 ORDER BY id ASC"
            ).fetchall()
        return [{"id": int(r["id"]), "item": str(r["item"])} for r in rows]

    def remove_todo(self, item_query: str) -> bool:
        q = item_query.strip().lower()
        if not q:
            return False
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM todos WHERE completed = 0 AND LOWER(item) LIKE ? ORDER BY id ASC LIMIT 1",
                (f"%{q}%",),
            ).fetchone()
            if not row:
                return False
            conn.execute("UPDATE todos SET completed = 1 WHERE id = ?", (int(row["id"]),))
            conn.commit()
            return True

    def clear_todos(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("UPDATE todos SET completed = 1 WHERE completed = 0")
            conn.commit()
            return int(cur.rowcount or 0)
