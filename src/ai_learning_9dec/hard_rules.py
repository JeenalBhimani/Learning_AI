"""Day 3 – Rules in code vs rules in documents.

HARD rules  = simple number checks (credit score, loan amount, DSR, ...).
              Python decides them here. Same input -> same answer, every time.
              The model can NOT override them.
JUDGEMENT   = rules that need context or wording (Restaurant + red flag,
              cash-heavy income, which documents to ask for, fair lending).
              The model decides them from search_policy and cites them.

Every threshold below names the policy section it comes from, so the code and
the documents stay linked. If you change a policy .md file, change it here too.

Test by hand (no AI):
    uv run python -m ai_learning_9dec.hard_rules
"""

from typing import Any

from ai_learning_8dec.tools import (
    compute_cashflow_metrics,
    draft_credit_memo,
    get_application,
)

# ---------------------------------------------------------------------------
# Step 1: the thresholds, in ONE place, each linked to its policy section
# ---------------------------------------------------------------------------
# 01_eligibility.md – 1.1 Minimum credit score
CREDIT_SCORE_MEETS = 700   # 700+ meets
CREDIT_SCORE_REVIEW = 650  # 650-699 review, below 650 reject

# 01_eligibility.md – 1.2 Years in business
YEARS_MEETS = 3   # 3+ meets
YEARS_REVIEW = 2  # 2 to <3 review, below 2 reject

# 01_eligibility.md – 1.3 Loan amount
LOAN_MIN = 200_000    # ₹2,00,000
LOAN_MAX = 1_500_000  # ₹15,00,000

# 01_eligibility.md – 1.4 Loan tenure
ALLOWED_TENURES = (12, 24, 36)

# 01_eligibility.md – 1.5 Eligible industries
ELIGIBLE_INDUSTRIES = ("Retail", "Restaurant", "Manufacturing", "Trading", "Services", "Pharmacy")

# 02_dsr_thresholds.md – 2.2 DSR including the new loan
DSR_NEW_MEETS_MAX = 40.0   # <= 40 meets
DSR_NEW_REVIEW_MAX = 55.0  # > 40 and <= 55 review, above 55 reject

# 02_dsr_thresholds.md – 2.3 Existing DSR before the new loan
DSR_EXISTING_REJECT_ABOVE = 50.0

# 02_dsr_thresholds.md – 2.4 Monthly surplus cover
SURPLUS_COVER_MIN = 1.25  # surplus must be >= 1.25 x new EMI

# 04_red_flags.md – 4.1 Bounced EMIs
BOUNCES_REVIEW = 2  # 2 review
BOUNCES_REJECT = 3  # 3+ reject

# 04_red_flags.md – 4.2 Irregular income
VOLATILITY_REVIEW_ABOVE = 30.0

# 04_red_flags.md – 4.3 Very weak months
WEAK_MONTH_RATIO = 0.5  # lowest month < 50% of average -> review

# 04_red_flags.md – 4.5 Too many existing loans
EXISTING_LOANS_REVIEW = 3

# Strictness order, used to combine rules (01_eligibility.md – 1.6)
SEVERITY = {"meets": 0, "review": 1, "reject": 2}
OUTCOME_FOR = {"meets": "approve", "review": "review", "reject": "reject"}
RANK = {"approve": 0, "review": 1, "reject": 2}  # recommendation strictness


# ---------------------------------------------------------------------------
# Step 2: the checks
# ---------------------------------------------------------------------------
def _check(rule: str, citation: str, value: Any, limit: str, result: str, note: str = "") -> dict:
    """One rule result, in the shape the model and the memo both use."""
    row = {"rule": rule, "value": value, "limit": limit, "result": result, "citation": citation}
    if note:
        row["note"] = note
    return row


def _band(value: float | None, meets_if, review_if) -> str:
    """meets / review / reject from two tests. Missing value -> review (a human must look)."""
    if value is None:
        return "review"
    if meets_if(value):
        return "meets"
    if review_if(value):
        return "review"
    return "reject"


def check_hard_rules(application_id: int) -> dict[str, Any]:
    """Run every numeric policy check in Python and combine them (§1.6)."""
    app = get_application(application_id)
    if "error" in app:
        return app
    m = compute_cashflow_metrics(application_id)
    if "error" in m:
        return m

    checks = []

    # --- 01 Eligibility ---------------------------------------------------
    score = app["credit_score"]
    checks.append(_check(
        "credit_score", "[01_eligibility.md – 1.1 Minimum credit score]", score,
        f">= {CREDIT_SCORE_MEETS} meets; {CREDIT_SCORE_REVIEW}-{CREDIT_SCORE_MEETS - 1} review; "
        f"< {CREDIT_SCORE_REVIEW} reject",
        _band(score, lambda v: v >= CREDIT_SCORE_MEETS, lambda v: v >= CREDIT_SCORE_REVIEW),
    ))

    years = float(app["years_in_business"])
    checks.append(_check(
        "years_in_business", "[01_eligibility.md – 1.2 Years in business]", years,
        f">= {YEARS_MEETS} meets; {YEARS_REVIEW} to <{YEARS_MEETS} review; < {YEARS_REVIEW} reject",
        _band(years, lambda v: v >= YEARS_MEETS, lambda v: v >= YEARS_REVIEW),
        note="Review: ask for extra documents (Required Documents §3.4)."
        if YEARS_REVIEW <= years < YEARS_MEETS else "",
    ))

    amount = float(app["amount"])
    checks.append(_check(
        "loan_amount", "[01_eligibility.md – 1.3 Loan amount]", amount,
        f"₹{LOAN_MIN:,} to ₹{LOAN_MAX:,}",
        "meets" if LOAN_MIN <= amount <= LOAN_MAX else "reject",
    ))

    tenure = app["tenure_months"]
    checks.append(_check(
        "loan_tenure", "[01_eligibility.md – 1.4 Loan tenure]", tenure,
        f"one of {ALLOWED_TENURES} months",
        "meets" if tenure in ALLOWED_TENURES else "review",
        note="" if tenure in ALLOWED_TENURES
        else "Applicant must change the tenure before assessment.",
    ))

    industry = app["industry"]
    checks.append(_check(
        "industry", "[01_eligibility.md – 1.5 Eligible industries]", industry,
        ", ".join(ELIGIBLE_INDUSTRIES),
        "meets" if industry in ELIGIBLE_INDUSTRIES else "reject",
    ))

    # --- 02 DSR -----------------------------------------------------------
    dsr_new = m["dsr_with_new_loan_pct"]
    checks.append(_check(
        "dsr_with_new_loan_pct", "[02_dsr_thresholds.md – 2.2 DSR including the new loan]",
        dsr_new,
        f"<= {DSR_NEW_MEETS_MAX}% meets; <= {DSR_NEW_REVIEW_MAX}% review; above reject",
        _band(dsr_new, lambda v: v <= DSR_NEW_MEETS_MAX, lambda v: v <= DSR_NEW_REVIEW_MAX),
    ))

    dsr_old = m["dsr_existing_pct"]
    checks.append(_check(
        "dsr_existing_pct", "[02_dsr_thresholds.md – 2.3 Existing DSR before the new loan]",
        dsr_old, f"above {DSR_EXISTING_REJECT_ABOVE}% reject",
        "review" if dsr_old is None
        else "reject" if dsr_old > DSR_EXISTING_REJECT_ABOVE else "meets",
    ))

    surplus, new_emi = m["avg_monthly_surplus"], m["new_loan_emi"]
    needed = round(SURPLUS_COVER_MIN * new_emi, 2)
    checks.append(_check(
        "surplus_cover", "[02_dsr_thresholds.md – 2.4 Monthly surplus cover]", surplus,
        f"needs >= ₹{needed:,} ({SURPLUS_COVER_MIN} x new EMI ₹{new_emi:,}); <= 0 reject",
        "reject" if surplus <= 0 else "review" if surplus < needed else "meets",
    ))

    # --- 04 Red flags (the numeric ones) -----------------------------------
    bounces = m["bounce_count"]
    checks.append(_check(
        "bounce_count", "[04_red_flags.md – 4.1 Bounced EMIs]", bounces,
        f"{BOUNCES_REVIEW} review; {BOUNCES_REJECT}+ reject",
        "reject" if bounces >= BOUNCES_REJECT else "review" if bounces >= BOUNCES_REVIEW else "meets",
        note="1 bounce: mention it in the memo and ask the applicant why." if bounces == 1 else "",
    ))

    vol = m["income_volatility_pct"]
    checks.append(_check(
        "income_volatility_pct", "[04_red_flags.md – 4.2 Irregular income]", vol,
        f"above {VOLATILITY_REVIEW_ABOVE}% review",
        "review" if vol is None or vol > VOLATILITY_REVIEW_ABOVE else "meets",
    ))

    lowest, avg_in = m["lowest_month_inflow"], m["avg_monthly_inflow"]
    floor = round(WEAK_MONTH_RATIO * avg_in, 2)
    checks.append(_check(
        "lowest_month_inflow", "[04_red_flags.md – 4.3 Very weak months]", lowest,
        f"below {int(WEAK_MONTH_RATIO * 100)}% of average inflow (₹{floor:,}) review",
        "review" if lowest < floor else "meets",
    ))

    loans = m["existing_loan_count"]
    checks.append(_check(
        "existing_loan_count", "[04_red_flags.md – 4.5 Too many existing loans]", loans,
        f"{EXISTING_LOANS_REVIEW}+ review",
        "review" if loans >= EXISTING_LOANS_REVIEW else "meets",
    ))

    # --- Combine (01_eligibility.md – 1.6): any reject -> reject, any review -> review
    worst = max((c["result"] for c in checks), key=SEVERITY.__getitem__)
    outcome = OUTCOME_FOR[worst]

    return {
        "application_id": application_id,
        "hard_rule_outcome": outcome,
        "combining_rule": "[01_eligibility.md – 1.6 How to combine the rules into one recommendation]",
        "triggered": [c["rule"] for c in checks if c["result"] != "meets"],
        "checks": checks,
        "reminder": (
            f"These checks are final. Your recommendation may be STRICTER than "
            f"'{outcome}' because of judgement rules, but never looser."
        ),
    }


# ---------------------------------------------------------------------------
# Step 5: the guard -- the model can never save a looser memo than the code allows
# ---------------------------------------------------------------------------
def guarded_draft_credit_memo(
    application_id: int,
    recommendation: str,
    summary: str,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-run the hard rules, refuse a looser recommendation, then save the memo."""
    hard = check_hard_rules(application_id)
    if "error" in hard:
        return hard

    floor = hard["hard_rule_outcome"]
    if RANK[recommendation] < RANK[floor]:
        reasons = "; ".join(
            f"{c['rule']} = {c['value']} -> {c['result']} {c['citation']}"
            for c in hard["checks"] if c["result"] != "meets"
        )
        return {
            "error": (
                f"Memo NOT saved. The hard rules say '{floor}', so the recommendation "
                f"cannot be '{recommendation}'. Triggered: {reasons}. "
                f"Use '{floor}' or stricter and call draft_credit_memo again."
            )
        }

    # Save the code's results next to the model's metrics, for the audit trail
    stored = {**(metrics or {}), "hard_rules": {
        "outcome": floor, "triggered": hard["triggered"],
    }}
    return draft_credit_memo(application_id, recommendation, summary, stored)


# ---------------------------------------------------------------------------
# Step 6: manual test (no AI). Goes through run_tool() so validation is tested too.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from ai_learning_8dec.registry import run_tool

    for app_id in range(201, 216):
        result = run_tool("check_hard_rules", f'{{"application_id": {app_id}}}')
        if "error" in result:
            print(f"{app_id}: ERROR {result['error']}")
            continue
        print(f"\n=== {app_id}: {result['hard_rule_outcome'].upper()}")
        for c in result["checks"]:
            if c["result"] != "meets" or "note" in c:
                print(f"  {c['result']:<6} {c['rule']} = {c['value']}  ({c['limit']})  {c['citation']}")
                if "note" in c:
                    print(f"         note: {c['note']}")

    # Guard test: try to save 'approve' on 207 WITHOUT the AI. Expect an error, no memo.
    print("\n=== guard test: approve on 207")
    print(run_tool(
        "draft_credit_memo",
        '{"application_id": 207, "recommendation": "approve", "summary": "guard test"}',
    ))
