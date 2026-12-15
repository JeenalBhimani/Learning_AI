"""Day 4 - Task 4: the HUMAN underwriter's decision.

This is the ONLY way to set a final decision. The agent and the MCP server
have no tool for it, and the database triggers (guardrails.sql) refuse any
other write to the decision fields.

    AI agent   ->  credit_memos.recommendation        (approve / reject / review)
    Human      ->  credit_memos.final_decision        (approved / rejected)
                   + decided_by, decided_at
                   + loan_applications.status

Usage (from the project folder):
    uv run python -m ai_learning_10dec.decide                         # list drafts waiting
    uv run python -m ai_learning_10dec.decide 24 rejected --by "Asha"  # decide memo 24
    uv run python -m ai_learning_10dec.decide --apply-schema          # install guardrails.sql
"""

import argparse
from pathlib import Path
from typing import Literal

import psycopg

from ai_learning_8dec.db import connect

Decision = Literal["approved", "rejected"]
SCHEMA_FILE = Path(__file__).with_name("guardrails.sql")
SUMMARY_PREVIEW = 700  # characters of the AI summary to show the human


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: show what is waiting for a human
# ─────────────────────────────────────────────────────────────────────────────
def list_pending(conn: psycopg.Connection) -> None:
    rows = conn.execute(
        """select m.id, m.application_id, m.recommendation, m.created_at::date
           from credit_memos m
           join loan_applications a on a.id = m.application_id
           where m.final_decision is null and a.status in ('pending', 'review')
           order by m.id"""
    ).fetchall()
    print(f"Draft memos waiting for a human decision: {len(rows)}")
    for memo_id, app_id, rec, created in rows:
        print(f"  memo {memo_id:>3}  application {app_id}  AI recommends: {rec:<8} ({created})")


def show_memo(conn: psycopg.Connection, memo_id: int) -> tuple[int, str]:
    """Print the AI's draft so the human reads it before deciding."""
    row = conn.execute(
        """select m.application_id, m.recommendation, m.summary, m.final_decision,
                  a.status
           from credit_memos m join loan_applications a on a.id = m.application_id
           where m.id = %s""",
        (memo_id,),
    ).fetchone()
    if row is None:
        raise SystemExit(f"Memo {memo_id} was not found.")
    app_id, rec, summary, final, status = row
    if final is not None:
        raise SystemExit(f"Memo {memo_id} is already decided: {final}. Decisions are final.")
    if status in ("approved", "rejected"):
        raise SystemExit(f"Application {app_id} is already {status}.")

    print(f"\nMemo {memo_id}  ·  application {app_id}  ·  AI recommends: {rec.upper()}")
    print("-" * 72)
    print(summary[:SUMMARY_PREVIEW] + (" …" if len(summary) > SUMMARY_PREVIEW else ""))
    print("-" * 72)
    return app_id, rec


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: record the decision (one transaction, caller commits)
# ─────────────────────────────────────────────────────────────────────────────
def record_decision(
    conn: psycopg.Connection, memo_id: int, app_id: int, decision: Decision, decided_by: str
) -> None:
    """Write the human decision. Does NOT commit: the caller commits or rolls back.

    set_config(..., true) turns the human flag on for THIS transaction only,
    so the guardrail triggers allow these two updates and nothing else.
    """
    conn.execute("select set_config('app.human_decision', 'on', true)")
    conn.execute(
        """update credit_memos
           set final_decision = %s, decided_by = %s, decided_at = now()
           where id = %s""",
        (decision, decided_by, memo_id),
    )
    conn.execute(
        "update loan_applications set status = %s where id = %s", (decision, app_id)
    )


def record_referral(conn: psycopg.Connection, app_id: int) -> None:
    """Refer the case to a senior / credit committee. Does NOT commit.

    "Refer" is not a final decision, so the memo stays undecided (final_decision
    allows only approved / rejected). Only the application moves to 'review',
    which keeps it in the list of cases waiting for a human.
    """
    conn.execute("select set_config('app.human_decision', 'on', true)")
    conn.execute("update loan_applications set status = 'review' where id = %s", (app_id,))


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: command line
# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Human underwriter decision.")
    parser.add_argument("memo_id", nargs="?", type=int, help="credit memo to decide")
    parser.add_argument("decision", nargs="?", choices=["approved", "rejected"])
    parser.add_argument("--by", help="underwriter name (required to decide)")
    parser.add_argument("--apply-schema", action="store_true", help="install guardrails.sql")
    args = parser.parse_args()

    with connect() as conn:  # a NEW connection with a normal transaction
        if args.apply_schema:
            conn.execute(SCHEMA_FILE.read_text())
            conn.commit()
            print("Guardrails installed (columns, constraints, triggers).")
            return

        if args.memo_id is None:
            list_pending(conn)
            return

        if args.decision is None or not (args.by or "").strip():
            parser.error("to decide, give: MEMO_ID approved|rejected --by NAME")

        app_id, rec = show_memo(conn, args.memo_id)
        ai_as_decision = {"approve": "approved", "reject": "rejected"}.get(rec)
        if args.decision != ai_as_decision:  # includes every "review" recommendation
            print(f"Note: you are overriding the AI recommendation ({rec}).")

        answer = input(
            f"Type YES to record '{args.decision}' for memo {args.memo_id} "
            f"by {args.by.strip()}: "
        )
        if answer.strip() != "YES":
            print("Cancelled. Nothing was saved.")
            return

        record_decision(conn, args.memo_id, app_id, args.decision, args.by.strip())
        conn.commit()
        print(f"Saved: memo {args.memo_id} -> {args.decision}; application {app_id} -> {args.decision}.")


if __name__ == "__main__":
    main()
