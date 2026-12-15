"""Day 4 - Task 4 check: prove the human-only decision is enforced by the DATABASE.

Every test runs inside a transaction that is ROLLED BACK, so nothing is saved.

    1. agent-style update of final_decision          -> refused
    2. agent-style insert of an already-decided memo -> refused
    3. agent-style change of loan_applications.status -> refused
    4. the human path (decide.record_decision)        -> allowed
    5. changing a decision that was already made      -> refused
    6. the MCP server has no tool that can decide      -> checked

Run from the project folder:
    uv run python -m ai_learning_10dec.check_guardrails
"""

import asyncio
from collections.abc import Callable

import psycopg
from fastmcp import Client

from ai_learning_8dec.db import connect
from ai_learning_10dec.decide import record_decision
from ai_learning_10dec.mcp_agent import SERVER

results: list[bool] = []


def expect(title: str, should_pass: bool, action: Callable[[psycopg.Connection], None]) -> None:
    """Run `action` in a throw-away transaction and check allowed / refused."""
    with connect() as conn:
        try:
            action(conn)
            allowed, reason = True, ""
        except psycopg.errors.RaiseException as error:  # our GUARDRAIL triggers
            allowed, reason = False, str(error).splitlines()[0]
        finally:
            conn.rollback()  # never keep anything

    ok = allowed == should_pass
    results.append(ok)
    verdict = "allowed" if allowed else "refused"
    print(f"{'PASS' if ok else 'FAIL'}  {title}: {verdict}  {reason}")


def latest_open_memo(conn: psycopg.Connection) -> tuple[int, int]:
    return conn.execute(
        "select id, application_id from credit_memos where final_decision is null "
        "order by id desc limit 1"
    ).fetchone()


def main() -> None:
    with connect() as conn:
        memo_id, app_id = latest_open_memo(conn)
    print(f"Testing with memo {memo_id} (application {app_id}); everything is rolled back.\n")

    expect(
        "1. agent sets final_decision", False,
        lambda c: c.execute(
            "update credit_memos set final_decision='approved', decided_by='agent', "
            "decided_at=now() where id=%s", (memo_id,)),
    )
    expect(
        "2. agent inserts a decided memo", False,
        lambda c: c.execute(
            "insert into credit_memos (application_id, recommendation, summary, "
            "final_decision, decided_by, decided_at) "
            "values (%s, 'approve', 'x', 'approved', 'agent', now())", (app_id,)),
    )
    expect(
        "3. agent sets application status", False,
        lambda c: c.execute(
            "update loan_applications set status='approved' where id=%s", (app_id,)),
    )
    expect(
        "4. human decides via decide.py", True,
        lambda c: record_decision(c, memo_id, app_id, "rejected", "test underwriter"),
    )

    def decide_twice(c: psycopg.Connection) -> None:
        record_decision(c, memo_id, app_id, "rejected", "test underwriter")
        record_decision(c, memo_id, app_id, "approved", "someone else")

    expect("5. change an existing decision", False, decide_twice)

    # 6. No MCP tool can write a decision
    async def mcp_tools() -> list[str]:
        async with Client(SERVER) as mcp:
            return [t.name for t in await mcp.list_tools()]

    names = asyncio.run(mcp_tools())
    no_decide_tool = not any(w in n for n in names for w in ("decide", "approve", "status"))
    results.append(no_decide_tool)
    print(f"{'PASS' if no_decide_tool else 'FAIL'}  6. MCP tools have no decide tool: {names}")

    print(f"\n{sum(results)}/{len(results)} guardrail checks passed.")


if __name__ == "__main__":
    main()
