"""Terminal output: every print the agent makes goes through here.

Keeping formatting in one file means the agent loop stays readable, and the
output style can be changed in one place.
"""

import json
from typing import Any

from ai_learning_8dec.config import PREVIEW_CHARS

RULE = "─" * 72


def _preview(data: Any, limit: int = PREVIEW_CHARS) -> str:
    """Compact one-line JSON, cut to `limit` characters."""
    text = json.dumps(data, ensure_ascii=False, separators=(", ", ": "))
    return text if len(text) <= limit else text[:limit] + " …"


def print_run_header(task: str, run_id: str) -> None:
    print(f"\n{RULE}\nTask:   {task}\nRun ID: {run_id}\n{RULE}", flush=True)


def print_step(step: int, max_steps: int, tokens: int | None, model_ms: int) -> None:
    tokens_text = f"{tokens:,}" if tokens is not None else "n/a"
    print(
        f"\n[Step {step}/{max_steps}]  tokens: {tokens_text}  ·  model: {model_ms:,} ms",
        flush=True,
    )


def print_tool_call(name: str, arguments: str | None) -> None:
    print(f"  → call    {name}({arguments or ''})", flush=True)


def print_tool_result(result: dict[str, Any], tool_ms: int) -> None:
    label = "✗ error " if "error" in result else "✓ result"
    print(f"  {label}  {_preview(result)}", flush=True)
    print(f"  ⏱ time    {tool_ms:,} ms", flush=True)


def print_final_answer(answer: str) -> None:
    print(f"\n{RULE}\nFinal answer\n{RULE}\n{answer}\n", flush=True)


def print_warning(message: str) -> None:
    print(f"  ⚠️  {message}", flush=True)


def print_json(title: str, data: Any, limit: int = 1200) -> None:
    """Pretty-print a dict for manual tests."""
    text = json.dumps(data, indent=2, ensure_ascii=False)
    if len(text) > limit:
        text = text[:limit] + "\n…"
    print(f"\n=== {title}\n{text}", flush=True)
