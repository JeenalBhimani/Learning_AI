"""Tracing: save one row per agent step to the agent_logs table."""

import time
from typing import Any

from psycopg.types.json import Jsonb

from ai_learning_8dec.console import print_warning
from ai_learning_8dec.db import get_conn


def ms_since(start: float) -> int:
    """Milliseconds elapsed since a time.perf_counter() reading."""
    return round((time.perf_counter() - start) * 1000)


def log_step(
    *,
    run_id: str,
    application_id: int | None,
    step: int,
    tool_name: str,
    input_data: dict[str, Any],
    output_data: dict[str, Any],
    tokens: int | None,
    duration_ms: int,
) -> None:
    """Insert one trace row. A logging failure must NEVER stop the agent."""
    try:
        with get_conn().cursor() as cur:
            cur.execute(
                """insert into agent_logs
                       (run_id, application_id, step, tool_name, input, output,
                        tokens, duration_ms)
                   values (%s, %s, %s, %s, %s, %s, %s, %s)""",
                (
                    run_id,
                    application_id,
                    step,
                    tool_name,
                    Jsonb(input_data),
                    Jsonb(output_data),
                    tokens,
                    duration_ms,
                ),
            )
    except Exception as exc:  # noqa: BLE001 -- logging must never stop the agent
        print_warning(f"Could not write log: {type(exc).__name__}: {exc}")
