"""SQLite access layer.

The demo shop deliberately uses a real relational schema instead of fixtures in
memory: order, logistics, invoice and inventory tools all read from the same
database, which makes the agent's tool results consistent and auditable.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from .config import get_settings

CST = timezone(timedelta(hours=8))

SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS customers (
    id            TEXT PRIMARY KEY,
    name          TEXT NOT NULL,
    phone         TEXT NOT NULL,
    member_level  TEXT NOT NULL DEFAULT '普通会员',
    points        INTEGER NOT NULL DEFAULT 0,
    joined_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS products (
    sku             TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    category        TEXT NOT NULL,
    brand           TEXT NOT NULL,
    price           REAL NOT NULL,
    original_price  REAL NOT NULL,
    stock           INTEGER NOT NULL,
    emoji           TEXT NOT NULL DEFAULT '📦',
    highlights      TEXT NOT NULL DEFAULT '[]',
    specs           TEXT NOT NULL DEFAULT '{}',
    description     TEXT NOT NULL DEFAULT '',
    warranty_months INTEGER NOT NULL DEFAULT 12
);

CREATE TABLE IF NOT EXISTS orders (
    id                 TEXT PRIMARY KEY,
    customer_id        TEXT NOT NULL REFERENCES customers(id),
    status             TEXT NOT NULL,
    total              REAL NOT NULL,
    discount           REAL NOT NULL DEFAULT 0,
    payable            REAL NOT NULL,
    created_at         TEXT NOT NULL,
    paid_at            TEXT,
    shipped_at         TEXT,
    delivered_at       TEXT,
    estimated_delivery TEXT,
    receiver           TEXT NOT NULL,
    phone              TEXT NOT NULL,
    address            TEXT NOT NULL,
    carrier            TEXT,
    tracking_no        TEXT,
    invoice_status     TEXT NOT NULL DEFAULT '未申请',
    invoice_title      TEXT,
    note               TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL REFERENCES orders(id),
    sku      TEXT NOT NULL REFERENCES products(sku),
    name     TEXT NOT NULL,
    qty      INTEGER NOT NULL,
    price    REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS logistics_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    TEXT NOT NULL REFERENCES orders(id),
    happened_at TEXT NOT NULL,
    status      TEXT NOT NULL,
    description TEXT NOT NULL,
    location    TEXT
);

CREATE TABLE IF NOT EXISTS sessions (
    id          TEXT PRIMARY KEY,
    customer_id TEXT NOT NULL,
    title       TEXT NOT NULL DEFAULT '新的对话',
    summary     TEXT NOT NULL DEFAULT '',
    facts_json  TEXT NOT NULL DEFAULT '{}',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id         TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role       TEXT NOT NULL,
    content    TEXT NOT NULL,
    meta_json  TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id          TEXT PRIMARY KEY,
    session_id  TEXT,
    customer_id TEXT NOT NULL,
    order_id    TEXT,
    subject     TEXT NOT NULL,
    description TEXT NOT NULL,
    priority    TEXT NOT NULL DEFAULT 'normal',
    status      TEXT NOT NULL DEFAULT 'open',
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS feedback (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    message_id TEXT,
    session_id TEXT,
    rating     TEXT NOT NULL,
    comment    TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, created_at);
CREATE INDEX IF NOT EXISTS idx_logistics_order ON logistics_events(order_id, happened_at);
"""


def now_local() -> datetime:
    return datetime.now(CST).replace(microsecond=0)


def iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt else None


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=CST)
    return parsed.astimezone(CST)


def db_path() -> Path:
    return Path(get_settings().database_path)


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(SCHEMA)


def reset_db() -> None:
    path = db_path()
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(str(path) + suffix)
        if candidate.exists():
            candidate.unlink()
    init_db()
