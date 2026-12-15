"""Day 2 - Step 4: The four lending tools (plain Python functions, no AI).

Each tool does ONE job and returns a SMALL, JSON-safe dict. A "not found"
problem is returned as {"error": "..."} instead of raising, so the model can
read it and recover.

Input validation (types, ranges, allowed values) happens BEFORE these
functions run -- see schemas.py and registry.run_tool().

Test by hand (no AI):
    uv run python -m ai_learning_8dec.tools
"""

import statistics
from typing import Any

from psycopg.types.json import Jsonb

from ai_learning_7dec.tool_calling import calculate_emi  # reuse Day 1
from ai_learning_8dec.config import DEFAULT_TXN_MONTHS, MAX_TXN_ROWS
from ai_learning_8dec.db import get_conn, row_to_dict


def _pct(ratio: float | None) -> float | None:
    """0.4567 -> 45.7"""
    return round(ratio * 100, 1) if ratio is not None else None


# ---------------------------------------------------------------------------
# Tool 1: get_application
# ---------------------------------------------------------------------------
def get_application(application_id: int) -> dict[str, Any]:
    """Return the loan request and basic applicant details for one application."""
    with get_conn().cursor() as cur:
        cur.execute(
            """select la.id as application_id, la.applicant_id,
                      a.business_name, a.owner_name, a.industry, a.city,
                      a.years_in_business, a.credit_score,
                      la.amount, la.tenure_months, la.annual_rate,
                      la.purpose, la.status
               from loan_applications la
               join applicants a on a.id = la.applicant_id
               where la.id = %s""",
            (application_id,),
        )
        row = cur.fetchone()
        if row is None:
            return {"error": f"Application {application_id} was not found."}
        return row_to_dict(cur, row)


# ---------------------------------------------------------------------------
# Tool 2: get_transactions
# ---------------------------------------------------------------------------
def get_transactions(
    applicant_id: int,
    months: int = DEFAULT_TXN_MONTHS,
    limit: int = MAX_TXN_ROWS,
) -> dict[str, Any]:
    """Return recent transactions for an applicant, capped so the model is not flooded.

    One query does everything: it finds the cut-off date (counting back from the
    applicant's LATEST month of data, not from today), counts all matching rows
    with a window function, and returns only the newest `limit` rows.
    """
    with get_conn().cursor() as cur:
        cur.execute(
            """with cutoff as (
                   select (date_trunc('month', max(txn_date))
                           - make_interval(months => %s - 1))::date as from_date
                   from bank_transactions
                   where applicant_id = %s
               )
               select t.txn_date, t.description, t.amount, t.type, t.category,
                      t.is_bounce, c.from_date, count(*) over () as total
               from bank_transactions t
               cross join cutoff c
               where t.applicant_id = %s and t.txn_date >= c.from_date
               order by t.txn_date desc
               limit %s""",
            (months, applicant_id, applicant_id, limit),
        )
        rows = [row_to_dict(cur, r) for r in cur.fetchall()]

    if not rows:
        # Common model mistake: passing the APPLICATION id. Tell it the right id
        # so it can retry (found by the Day 5 evals: case 207 gave up here).
        with get_conn().cursor() as cur:
            cur.execute(
                "select applicant_id from loan_applications where id = %s", (applicant_id,)
            )
            match = cur.fetchone()
        hint = (
            f" Note: {applicant_id} is an APPLICATION id; its applicant_id is {match[0]}."
            f" Call get_transactions again with applicant_id={match[0]}."
            if match
            else ""
        )
        return {"error": f"No transactions were found for applicant {applicant_id}.{hint}"}

    from_date, total = rows[0]["from_date"], rows[0]["total"]
    for row in rows:  # these two columns are the same on every row
        del row["from_date"], row["total"]

    return {
        "applicant_id": applicant_id,
        "from_date": from_date,
        "total_transactions": total,
        "returned": len(rows),
        "truncated": total > len(rows),  # tells the model it did not get everything
        "transactions": rows,
    }


# ---------------------------------------------------------------------------
# Tool 3: compute_cashflow_metrics  (ALL the maths lives here, never in the model)
# ---------------------------------------------------------------------------
def compute_cashflow_metrics(application_id: int) -> dict[str, Any]:
    """Return cash-flow metrics and the debt-service ratio (DSR) for one application."""
    app = get_application(application_id)
    if "error" in app:
        return app
    applicant_id = app["applicant_id"]

    with get_conn().cursor() as cur:
        # Money in, money out and bounces per month. Bounced EMIs moved no money,
        # so they are excluded from outflow.
        cur.execute(
            """select coalesce(sum(amount) filter (where type = 'credit'), 0),
                      coalesce(sum(amount) filter (where type = 'debit' and not is_bounce), 0),
                      count(*) filter (where is_bounce)
               from bank_transactions
               where applicant_id = %s
               group by date_trunc('month', txn_date)
               order by date_trunc('month', txn_date)""",
            (applicant_id,),
        )
        monthly = cur.fetchall()
        if not monthly:
            return {"error": f"No transactions were found for applicant {applicant_id}."}

        cur.execute(
            """select coalesce(sum(monthly_emi), 0), count(*)
               from existing_loans
               where applicant_id = %s""",
            (applicant_id,),
        )
        existing_emi, existing_loan_count = cur.fetchone()

    inflows = [float(inflow) for inflow, _, _ in monthly]
    outflows = [float(outflow) for _, outflow, _ in monthly]
    bounce_count = sum(bounces for _, _, bounces in monthly)
    avg_inflow = statistics.mean(inflows)
    avg_outflow = statistics.mean(outflows)
    existing_emi = float(existing_emi)

    # Day 1's EMI function: code does the maths, not the model
    new_emi = calculate_emi(app["amount"], app["annual_rate"], app["tenure_months"])["emi"]

    # Income stability: how much monthly income swings (0 = perfectly steady)
    volatility = statistics.pstdev(inflows) / avg_inflow if avg_inflow else None

    return {
        "application_id": app["application_id"],
        "applicant_id": applicant_id,
        "months_of_data": len(monthly),
        "avg_monthly_inflow": round(avg_inflow, 2),
        "avg_monthly_outflow": round(avg_outflow, 2),
        "avg_monthly_surplus": round(avg_inflow - avg_outflow, 2),
        "lowest_month_inflow": round(min(inflows), 2),
        "highest_month_inflow": round(max(inflows), 2),
        "income_volatility_pct": _pct(volatility),
        "bounce_count": bounce_count,
        "existing_loan_count": existing_loan_count,
        "existing_monthly_emi": round(existing_emi, 2),
        "new_loan_emi": new_emi,
        "dsr_existing_pct": _pct(existing_emi / avg_inflow) if avg_inflow else None,
        "dsr_with_new_loan_pct": (
            _pct((existing_emi + new_emi) / avg_inflow) if avg_inflow else None
        ),
    }


# ---------------------------------------------------------------------------
# Tool 4: draft_credit_memo  (saves a DRAFT -- never makes the final decision)
# ---------------------------------------------------------------------------
def draft_credit_memo(
    application_id: int,
    recommendation: str,
    summary: str,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Save the agent's recommendation. This does NOT change the application status."""
    with get_conn().cursor() as cur:
        # Insert only if the application exists -- one round trip instead of two
        cur.execute(
            """insert into credit_memos (application_id, recommendation, summary, metrics)
               select id, %s, %s, %s from loan_applications where id = %s
               returning id""",
            (
                recommendation,
                summary,
                Jsonb(metrics) if metrics is not None else None,
                application_id,
            ),
        )
        row = cur.fetchone()
    # NOTE: loan_applications.status is NOT touched -- only a human decides.

    if row is None:
        return {"error": f"Application {application_id} was not found."}
    return {
        "memo_id": row[0],
        "application_id": application_id,
        "recommendation": recommendation,
        "status": "Draft saved. Awaiting the human underwriter's decision.",
    }


# ---------------------------------------------------------------------------
# Manual test (no AI). Goes through run_tool() so validation is tested too.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from ai_learning_8dec.console import print_json
    from ai_learning_8dec.registry import run_tool

    checks = [
        ("get_application", '{"application_id": 207}'),
        ("get_application", '{"application_id": 999}'),  # error: not found
        ("get_application", '{"application_id": -1}'),  # error: validation
        ("get_transactions", '{"applicant_id": 7, "months": 12}'),  # error: validation
        ("draft_credit_memo", '{"application_id": 207, "recommendation": "maybe", "summary": "x"}'),
        ("get_transactions", '{"applicant_id": 7, "months": 3}'),
        ("compute_cashflow_metrics", '{"application_id": 207}'),
        # A real memo is only saved when the agent calls it -- not in this test.
    ]
    for name, arguments in checks:
        print_json(f"{name}({arguments})", run_tool(name, arguments))
