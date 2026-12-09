"""Database access: one shared connection plus small row helpers.

Why share one connection? Opening a new connection to Supabase costs a network
handshake (often 200-500 ms). The old code opened one for every tool call and
every log row. Reusing a single connection makes each step much faster.
"""

import atexit
from datetime import date
from decimal import Decimal
from typing import Any

import psycopg

from ai_learning_8dec.config import DATABASE_URL

_shared_conn: psycopg.Connection | None = None


def connect(autocommit: bool = False) -> psycopg.Connection:
    """Open a NEW connection. Use this for one-off jobs such as seeding."""
    if not DATABASE_URL:
        raise RuntimeError("DATABASE_URL is not set. Add it to your .env file.")
    return psycopg.connect(DATABASE_URL, autocommit=autocommit)


def get_conn() -> psycopg.Connection:
    """Return the shared connection, reconnecting if it was closed or broken.

    It runs in autocommit mode, so every statement is saved straight away.
    Do NOT wrap it in `with get_conn() as conn:` -- that would close it.
    Use `with get_conn().cursor() as cur:` instead.
    """
    global _shared_conn
    if _shared_conn is None or _shared_conn.closed or _shared_conn.broken:
        _shared_conn = connect(autocommit=True)
    return _shared_conn


@atexit.register
def close_conn() -> None:
    """Close the shared connection when the program exits."""
    if _shared_conn is not None and not _shared_conn.closed:
        _shared_conn.close()


def to_json_safe(value: Any) -> Any:
    """Convert Postgres Decimal and date values, which json.dumps cannot handle."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, date):
        return value.isoformat()
    return value


def row_to_dict(cursor: psycopg.Cursor, row: tuple) -> dict[str, Any]:
    """Turn one DB row into {column_name: json_safe_value}."""
    columns = [col.name for col in cursor.description]
    return {name: to_json_safe(value) for name, value in zip(columns, row)}
