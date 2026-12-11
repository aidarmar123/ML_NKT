"""SQLite storage for users, sessions, and ML inference run history."""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "app.db"


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def hash_password(password: str, salt: str | None = None) -> str:
    salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt, hex_hash = stored_hash.split("$", 1)
    except ValueError:
        return False
    return secrets.compare_digest(hash_password(password, salt), f"{salt}${hex_hash}")


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                display_name TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('admin', 'engineer', 'director')),
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                uploaded_by TEXT NOT NULL,
                created_at TEXT NOT NULL,
                total_wells INTEGER NOT NULL,
                red_count INTEGER NOT NULL,
                yellow_count INTEGER NOT NULL,
                green_count INTEGER NOT NULL,
                reg_model_loaded INTEGER NOT NULL,
                elapsed_ms REAL,
                payload_json TEXT NOT NULL
            );
            """
        )

        # Seed default accounts if users table is empty
        count = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        if count == 0:
            now = datetime.now(timezone.utc).isoformat()
            defaults = [
                ("admin", "Администратор (ML)", "admin", hash_password("admin123"), now),
                ("engineer", "Инженер-технолог", "engineer", hash_password("eng123"), now),
                ("director", "Руководитель", "director", hash_password("dir123"), now),
            ]
            conn.executemany(
                "INSERT INTO users (username, display_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
                defaults,
            )


def get_user_by_username(username: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None


def get_user_by_token(token: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute(
            """
            SELECT u.id, u.username, u.display_name, u.role, u.created_at
            FROM sessions s
            JOIN users u ON u.id = s.user_id
            WHERE s.token = ?
            """,
            (token,),
        ).fetchone()
        return dict(row) if row else None


def create_session(user_id: int) -> str:
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO sessions (token, user_id, created_at) VALUES (?, ?, ?)",
            (token, user_id, now),
        )
    return token


def delete_session(token: str) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE token = ?", (token,))


def list_users() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT id, username, display_name, role, created_at FROM users ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]


def create_user(username: str, display_name: str, role: str, password: str) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    pw_hash = hash_password(password)
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO users (username, display_name, role, password_hash, created_at) VALUES (?, ?, ?, ?, ?)",
            (username.strip(), display_name.strip(), role, pw_hash, now),
        )
        uid = cur.lastrowid
        row = conn.execute(
            "SELECT id, username, display_name, role, created_at FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
        return dict(row)


def delete_user(user_id: int) -> bool:
    with get_conn() as conn:
        conn.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return cur.rowcount > 0


def save_run(filename: str, uploaded_by: str, result: dict[str, Any]) -> int:
    preds = result.get("predictions", [])
    def _eff_zone(r: dict[str, Any]) -> str:
        return str(r.get("risk_zone") or r.get("failure_risk_zone") or "").lower()

    red = sum(1 for r in preds if _eff_zone(r) in ("critical", "high", "red"))
    yellow = sum(1 for r in preds if _eff_zone(r) in ("medium", "yellow"))
    green = sum(1 for r in preds if _eff_zone(r) in ("low", "green"))
    now = datetime.now(timezone.utc).isoformat()

    payload_to_store = {
        **result,
        "filename": filename,
        "uploaded_by": uploaded_by,
        "created_at": now,
    }

    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO runs (
                filename, uploaded_by, created_at, total_wells,
                red_count, yellow_count, green_count, reg_model_loaded,
                elapsed_ms, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                filename,
                uploaded_by,
                now,
                len(preds),
                red,
                yellow,
                green,
                1 if result.get("reg_model_loaded") else 0,
                result.get("elapsed_ms"),
                json.dumps(payload_to_store, ensure_ascii=False),
            ),
        )
        # Keep only last 15 runs to avoid bloating SQLite
        conn.execute(
            "DELETE FROM runs WHERE id NOT IN (SELECT id FROM runs ORDER BY id DESC LIMIT 15)"
        )
        return int(cur.lastrowid)


def get_latest_run() -> dict[str, Any] | None:
    with get_conn() as conn:
        row = conn.execute("SELECT payload_json FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not row:
            return None
        return json.loads(row["payload_json"])


def list_runs_history(limit: int = 15) -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, uploaded_by, created_at, total_wells,
                   red_count, yellow_count, green_count, reg_model_loaded, elapsed_ms
            FROM runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(r) for r in rows]
