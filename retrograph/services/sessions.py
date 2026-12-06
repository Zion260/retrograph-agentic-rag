"""Conversation persistence and lightweight memory."""

from __future__ import annotations

import json
import uuid
from typing import Any

from ..database import get_connection, now_local


def _new_id(prefix: str) -> str:
    return prefix + uuid.uuid4().hex[:12].upper()


def create_session(customer_id: str, title: str = "新的对话") -> dict[str, Any]:
    session_id = _new_id("S")
    now = now_local().isoformat()
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO sessions (id,customer_id,title,summary,facts_json,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?)""",
            (session_id, customer_id, title, "", "{}", now, now),
        )
    return {
        "id": session_id,
        "session_id": session_id,
        "customer_id": customer_id,
        "title": title,
        "summary": "",
        "facts": {},
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }


def get_session(session_id: str) -> dict[str, Any] | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        try:
            data["facts"] = json.loads(data.pop("facts_json") or "{}")
        except json.JSONDecodeError:
            data["facts"] = {}
        data["session_id"] = data["id"]
    return data


def get_or_create_session(session_id: str | None, customer_id: str) -> dict[str, Any]:
    if session_id:
        session = get_session(session_id)
        if session and session["customer_id"] == customer_id:
            return session
    return create_session(customer_id)


def list_sessions(customer_id: str, limit: int = 15) -> list[dict[str, Any]]:
    with get_connection() as conn:
        rows = conn.execute(
            """SELECT s.*, 
                      (SELECT COUNT(*) FROM messages m WHERE m.session_id=s.id) AS message_count,
                      (SELECT content FROM messages m WHERE m.session_id=s.id ORDER BY created_at DESC LIMIT 1) AS last_message
               FROM sessions s
               WHERE s.customer_id=?
               ORDER BY s.updated_at DESC LIMIT ?""",
            (customer_id, limit),
        ).fetchall()
    sessions = []
    for row in rows:
        data = dict(row)
        try:
            data["facts"] = json.loads(data.pop("facts_json") or "{}")
        except json.JSONDecodeError:
            data["facts"] = {}
        data["session_id"] = data["id"]
        data["last_message"] = (data.get("last_message") or "")[:60]
        sessions.append(data)
    return sessions


def save_message(
    session_id: str,
    role: str,
    content: str,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message_id = _new_id("M")
    now = now_local().isoformat()
    meta_json = json.dumps(meta or {}, ensure_ascii=False)
    with get_connection() as conn:
        conn.execute(
            """INSERT INTO messages (id,session_id,role,content,meta_json,created_at)
               VALUES (?,?,?,?,?,?)""",
            (message_id, session_id, role, content, meta_json, now),
        )
        conn.execute(
            "UPDATE sessions SET updated_at=? WHERE id=?",
            (now, session_id),
        )
    return {
        "id": message_id,
        "message_id": message_id,
        "role": role,
        "content": content,
        "meta": meta or {},
        "created_at": now,
    }


def get_messages(session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
    sql = "SELECT * FROM messages WHERE session_id=? ORDER BY created_at ASC"
    params: list[Any] = [session_id]
    if limit:
        sql = (
            "SELECT * FROM (SELECT * FROM messages WHERE session_id=? "
            "ORDER BY created_at DESC LIMIT ?) ORDER BY created_at ASC"
        )
        params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(sql, tuple(params)).fetchall()
    result = []
    for row in rows:
        data = dict(row)
        try:
            data["meta"] = json.loads(data.pop("meta_json") or "{}")
        except json.JSONDecodeError:
            data["meta"] = {}
        data["message_id"] = data["id"]
        result.append(data)
    return result


def update_session(
    session_id: str,
    *,
    title: str | None = None,
    summary: str | None = None,
    facts: dict[str, Any] | None = None,
) -> None:
    session = get_session(session_id)
    if not session:
        return
    merged_facts = {**session.get("facts", {}), **(facts or {})}
    now = now_local().isoformat()
    with get_connection() as conn:
        conn.execute(
            """UPDATE sessions
               SET title=?, summary=?, facts_json=?, updated_at=?
               WHERE id=?""",
            (
                title if title is not None else session["title"],
                summary if summary is not None else session["summary"],
                json.dumps(merged_facts, ensure_ascii=False),
                now,
                session_id,
            ),
        )


def delete_session(session_id: str, customer_id: str) -> bool:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT id FROM sessions WHERE id=? AND customer_id=?",
            (session_id, customer_id),
        ).fetchone()
        if not row:
            return False
        conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
    return True


def add_feedback(
    session_id: str, message_id: str | None, rating: str, comment: str = ""
) -> None:
    with get_connection() as conn:
        conn.execute(
            "INSERT INTO feedback (message_id,session_id,rating,comment,created_at) VALUES (?,?,?,?,?)",
            (message_id, session_id, rating, comment, now_local().isoformat()),
        )
