import os
import sqlite3
from datetime import datetime
from random import randint
from threading import Lock


_DB_LOCK = Lock()


def _get_db_path() -> str:
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(base_dir, "chat_history.sqlite3")


def _connect() -> sqlite3.Connection:
    path = _get_db_path()
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db() -> None:
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chats (
                    chat_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    message_id INTEGER NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('human','ai')),
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY(chat_id) REFERENCES chats(chat_id)
                );
                """
            )
            conn.commit()
        finally:
            conn.close()


def new_chat_id() -> str:
    # Use timestamp plus random segment to keep it human-readable and unique
    ts = datetime.utcnow().strftime("%Y%m%d%H%M%S%f")
    return f"{ts}-{randint(100000, 999999)}"


def ensure_chat(chat_id: str) -> None:
    now = datetime.utcnow().isoformat()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                "INSERT OR IGNORE INTO chats(chat_id, created_at) VALUES(?, ?)",
                (chat_id, now),
            )
            conn.commit()
        finally:
            conn.close()


def save_message(chat_id: str, role: str, content: str) -> int:
    """Persist a message and return its randint-based message_id."""
    if role not in ("human", "ai"):
        raise ValueError("role must be 'human' or 'ai'")
    message_id = randint(100000, 999999)
    ts = datetime.utcnow().isoformat()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO messages(chat_id, message_id, role, content, timestamp)
                VALUES(?, ?, ?, ?, ?)
                """,
                (chat_id, message_id, role, content, ts),
            )
            conn.commit()
        finally:
            conn.close()
    return message_id


