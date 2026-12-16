"""Day 5 extra: "Ask the agent" – questions about ONE customer.

An underwriter asks things like "How many bounced EMIs does this customer have?"
or "Which documents should they submit?" and the agent answers from the tools,
with policy citations.

It is the same MCP agent as the assessment, with three limits set in CODE:
    READ_ONLY_TOOLS  the chat cannot draft memos (draft_credit_memo is removed)
    scope            the chat can only read the selected customer
    history          follow-up questions ("and what about the DSR?") keep context

Try it from the terminal (project folder):
    uv run python -m ai_learning_11dec.ask 207 "How many bounced EMIs, and what does the policy say?"
"""

import asyncio
import contextlib
import io
import sys
import time
from typing import Any

import openai

from ai_learning_8dec.db import get_conn
from ai_learning_10dec.mcp_agent import run_agent

# The chat may only READ. No draft_credit_memo, and the MCP server has no decide tool.
READ_ONLY_TOOLS = {
    "get_application",
    "get_transactions",
    "compute_cashflow_metrics",
    "check_hard_rules",
    "search_policy",
}
TASK = "Question about application {application_id} (applicant_id {applicant_id}): {question}"
MAX_HISTORY_MESSAGES = 6  # last 3 questions + answers: enough context, fewer tokens
MAX_QUESTION_CHARS = 500
RETRY_WAIT_S = 30
MAX_ATTEMPTS = 3
RETRYABLE = (openai.RateLimitError, openai.InternalServerError)  # 429 and 5xx (model busy)


def applicant_id_for(application_id: int) -> int:
    """Each application belongs to one applicant; the scope needs both ids."""
    with get_conn().cursor() as cur:
        cur.execute("select applicant_id from loan_applications where id = %s", (application_id,))
        row = cur.fetchone()
    if row is None:
        raise ValueError(f"Application {application_id} was not found.")
    return row[0]


def ask_agent(
    application_id: int,
    question: str,
    history: list[dict[str, str]] | None = None,
    quiet: bool = True,
) -> dict[str, Any]:
    """Ask one question about one application.

    history: earlier turns, [{"role": "user"|"assistant", "content": "..."}]
    Returns {run_id, steps, answer[, error], seconds}.
    """
    question = " ".join(question.split())[:MAX_QUESTION_CHARS]
    if not question:
        raise ValueError("Please type a question.")

    applicant_id = applicant_id_for(application_id)
    task = TASK.format(application_id=application_id, applicant_id=applicant_id, question=question)

    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            start = time.perf_counter()
            sink = io.StringIO() if quiet else sys.stdout  # hide the agent's console output
            with contextlib.redirect_stdout(sink):
                result = asyncio.run(
                    run_agent(
                        task,
                        application_id=application_id,
                        history=(history or [])[-MAX_HISTORY_MESSAGES:],
                        allowed_tools=READ_ONLY_TOOLS,
                        scope={"application_id": application_id, "applicant_id": applicant_id},
                    )
                )
            result["seconds"] = round(time.perf_counter() - start, 1)
            return result
        except RETRYABLE:
            if attempt == MAX_ATTEMPTS:
                raise
            time.sleep(RETRY_WAIT_S)
    raise RuntimeError("unreachable")


def tools_used(run_id: str) -> list[dict[str, Any]]:
    """The tool calls behind one answer (for the "tools used" list under it)."""
    with get_conn().cursor() as cur:
        cur.execute(
            """select tool_name, input, output, duration_ms from agent_logs
               where run_id = %s and tool_name not in ('final_answer', 'step_limit_reached')
               order by id""",
            (run_id,),
        )
        return [
            {"tool": name, "input": args or {}, "error": (out or {}).get("error"), "ms": ms}
            for name, args, out, ms in cur.fetchall()
        ]


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit('Usage: uv run python -m ai_learning_11dec.ask 207 "your question"')
    reply = ask_agent(int(sys.argv[1]), " ".join(sys.argv[2:]), quiet=False)
    print(f"\n({reply['seconds']} s, {reply['steps']} model calls)")
