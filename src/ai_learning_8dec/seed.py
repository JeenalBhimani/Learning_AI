"""Day 2 - Step 3: Seed Supabase with FAKE SME loan data.

Creates 15 applicants (applications 201-215) with 6 months of bank
transactions each, including risky profiles on purpose.

Run with:  uv run python -m ai_learning_8dec.seed
WARNING: this wipes all six tables first (fake data only!).
"""

import random
from datetime import date, timedelta

from faker import Faker

from ai_learning_8dec.db import connect

fake = Faker("en_IN")
random.seed(42)
Faker.seed(42)

# ---------------------------------------------------------------------------
# Part 1: The plan -- which application ID gets which risk profile.
# Applicant N -> application 200+N, so this list maps directly to 201..215.
# ---------------------------------------------------------------------------
PROFILES = [
    "healthy",  # 201
    "healthy",  # 202
    "bounced",  # 203  (1 bounce)
    "healthy",  # 204
    "irregular",  # 205
    "healthy",  # 206
    "bounced",  # 207  (2 bounces) <- roadmap's test application
    "healthy",  # 208
    "high_debt",  # 209
    "healthy",  # 210
    "irregular",  # 211
    "healthy",  # 212
    "bounced",  # 213  (3 bounces)
    "healthy",  # 214
    "healthy",  # 215
]
BOUNCES = {203: 1, 207: 2, 213: 3}  # application_id -> number of bounced EMIs

INDUSTRIES = ["Retail", "Restaurant", "Manufacturing", "Trading", "Services", "Pharmacy"]
LENDERS = ["HDFC Bank", "ICICI Bank", "Bajaj Finance", "Axis Bank", "Tata Capital", "Lendingkart"]
PURPOSES = [
    "Working capital",
    "Equipment purchase",
    "Shop renovation",
    "Inventory stocking",
    "Business expansion",
]


def last_six_months(today: date) -> list[date]:
    """First day of each of the last 6 COMPLETE months, oldest first."""
    first = today.replace(day=1)
    months = []
    for _ in range(6):
        first = (first - timedelta(days=1)).replace(day=1)
        months.append(first)
    return months[::-1]


def day_in(month_start: date, low: int = 1, high: int = 28) -> date:
    """A random day between `low` and `high` in the given month."""
    return month_start.replace(day=random.randint(low, high))


# ---------------------------------------------------------------------------
# Part 2 + 3: applicant, loan application, existing loans
# ---------------------------------------------------------------------------
def make_applicant(profile: str) -> dict:
    risky = profile != "healthy"
    return {
        "business_name": fake.company(),
        "owner_name": fake.name(),
        "industry": random.choice(INDUSTRIES),
        "city": fake.city(),
        "years_in_business": random.randint(1, 4) if risky else random.randint(3, 15),
        "credit_score": random.randint(560, 680) if risky else random.randint(700, 840),
        # Typical monthly business income (sales credits)
        "monthly_income": random.randrange(150_000, 600_001, 5_000),
    }


def make_existing_loans(profile: str, income: float, months: list[date]) -> list[dict]:
    """Share of monthly income already going to EMIs, by profile."""
    if profile == "healthy":
        count, emi_share = random.choice([0, 1, 1]), random.uniform(0.05, 0.18)
    elif profile == "irregular":
        count, emi_share = 1, random.uniform(0.15, 0.25)
    elif profile == "bounced":
        count, emi_share = random.choice([1, 2]), random.uniform(0.28, 0.38)
    else:  # high_debt
        count, emi_share = 3, random.uniform(0.62, 0.70)

    loans = []
    for lender in random.sample(LENDERS, count):
        emi = round(income * emi_share / count, -2)
        remaining = random.choice([12, 18, 24, 36])
        start = months[0] - timedelta(days=30 * random.randint(3, 20))
        loans.append(
            {
                "lender": lender,
                "monthly_emi": emi,
                "outstanding": round(emi * remaining * 0.9, -2),
                "start_date": start,
                "end_date": months[-1] + timedelta(days=30 * remaining),
            }
        )
    return loans


# ---------------------------------------------------------------------------
# Part 4: 6 months of bank transactions
# ---------------------------------------------------------------------------
def make_transactions(
    profile: str, application_id: int, income: float, loans: list[dict], months: list[date]
) -> list[dict]:
    txns = []

    def add(d, desc, amount, typ, category, bounce=False):
        txns.append(
            {
                "txn_date": d,
                "description": desc,
                "amount": round(amount, 2),
                "type": typ,
                "category": category,
                "is_bounce": bounce,
            }
        )

    # Irregular income: big swings month to month
    swing = [1.8, 0.25, 1.5, 0.2, 1.7, 0.45]
    random.shuffle(swing)

    # Which months have a bounced EMI (always on the first loan)
    bounce_months = set(random.sample(range(6), BOUNCES.get(application_id, 0)))

    rent = round(income * random.uniform(0.08, 0.12), -2)
    supplies_share = 0.20 if profile == "high_debt" else random.uniform(0.35, 0.45)

    for m, month in enumerate(months):
        # --- Money in: sales receipts ---
        factor = swing[m] if profile == "irregular" else random.uniform(0.92, 1.08)
        month_income = income * factor
        n_sales = random.randint(6, 10)
        weights = [random.random() for _ in range(n_sales)]
        for w in weights:
            amt = month_income * w / sum(weights)
            payer = fake.company() if random.random() < 0.5 else fake.name()
            channel = random.choice(["UPI/CR", "NEFT-CR", "IMPS-CR"])
            add(day_in(month), f"{channel}/{payer}/sales", amt, "credit", "sales")

        # --- Money out: rent, supplies, utilities ---
        add(month.replace(day=5), f"NEFT-DR/{fake.name()}/shop rent", rent, "debit", "rent")
        n_supplies = random.randint(3, 6)
        for _ in range(n_supplies):
            amt = month_income * supplies_share / n_supplies
            add(day_in(month), f"UPI/DR/{fake.company()}/supplies", amt, "debit", "supplies")
        add(
            day_in(month, 10, 20),
            random.choice(
                ["BESCOM ELECTRICITY", "MSEB BILL PAY", "TATA POWER BILL", "AIRTEL BROADBAND"]
            ),
            income * random.uniform(0.01, 0.02),
            "debit",
            "utilities",
        )

        # --- Money out: EMIs on existing loans ---
        for i, loan in enumerate(loans):
            emi_date = month.replace(day=7)
            if i == 0 and m in bounce_months:
                # Bounced: the EMI did NOT go through (no money moved),
                # and the bank charged a penalty instead.
                add(
                    emi_date,
                    f"ACH-DR RETURN/{loan['lender']} EMI/INSUFFICIENT FUNDS",
                    loan["monthly_emi"],
                    "debit",
                    "emi",
                    bounce=True,
                )
                add(
                    emi_date + timedelta(days=1),
                    f"{loan['lender']} EMI BOUNCE CHARGES",
                    590,
                    "debit",
                    "bank_charges",
                )
            else:
                add(emi_date, f"ACH-DR/{loan['lender']} EMI", loan["monthly_emi"], "debit", "emi")

    # Running balance, in date order (bounced rows don't move money)
    txns.sort(key=lambda t: t["txn_date"])
    balance = income * random.uniform(0.8, 1.5)  # opening balance
    for t in txns:
        if not t["is_bounce"]:
            balance += t["amount"] if t["type"] == "credit" else -t["amount"]
        t["balance"] = round(balance, 2)
    return txns


# ---------------------------------------------------------------------------
# Main: wipe, insert everything, commit once
# ---------------------------------------------------------------------------
def main() -> None:
    months = last_six_months(date.today())
    print(f"Seeding {len(PROFILES)} applicants, months {months[0]:%b %Y} - {months[-1]:%b %Y}")

    # The "with" block commits at the end, or rolls back if anything fails
    with connect() as conn, conn.cursor() as cur:
        cur.execute("""truncate agent_logs, credit_memos, bank_transactions, existing_loans,
                       loan_applications, applicants restart identity cascade""")

        all_txns = []
        for profile in PROFILES:
            a = make_applicant(profile)
            cur.execute(
                """insert into applicants (business_name, owner_name, industry, city,
                       years_in_business, annual_revenue, credit_score)
                   values (%s, %s, %s, %s, %s, %s, %s) returning id""",
                (
                    a["business_name"],
                    a["owner_name"],
                    a["industry"],
                    a["city"],
                    a["years_in_business"],
                    a["monthly_income"] * 12,
                    a["credit_score"],
                ),
            )
            applicant_id = cur.fetchone()[0]

            cur.execute(
                """insert into loan_applications (applicant_id, amount, tenure_months,
                       annual_rate, purpose) values (%s, %s, %s, %s, %s) returning id""",
                (
                    applicant_id,
                    random.randrange(200_000, 1_500_001, 50_000),
                    random.choice([12, 24, 36]),
                    random.choice([12, 13.5, 14, 15, 16, 18]),
                    random.choice(PURPOSES),
                ),
            )
            application_id = cur.fetchone()[0]

            loans = make_existing_loans(profile, a["monthly_income"], months)
            cur.executemany(
                """insert into existing_loans (applicant_id, lender, outstanding,
                       monthly_emi, start_date, end_date) values (%s, %s, %s, %s, %s, %s)""",
                [
                    (
                        applicant_id,
                        l["lender"],
                        l["outstanding"],
                        l["monthly_emi"],
                        l["start_date"],
                        l["end_date"],
                    )
                    for l in loans
                ],
            )

            txns = make_transactions(profile, application_id, a["monthly_income"], loans, months)
            all_txns += [
                (
                    applicant_id,
                    t["txn_date"],
                    t["description"],
                    t["amount"],
                    t["type"],
                    t["balance"],
                    t["is_bounce"],
                    t["category"],
                )
                for t in txns
            ]

            print(
                f"  application {application_id}  applicant {applicant_id:>2}  "
                f"{profile:<10} loans={len(loans)}  txns={len(txns)}"
            )

        # All transactions in one batch (much faster than one-by-one)
        cur.executemany(
            """insert into bank_transactions (applicant_id, txn_date, description, amount,
                   type, balance, is_bounce, category) values (%s, %s, %s, %s, %s, %s, %s, %s)""",
            all_txns,
        )
    print(f"Done. Inserted {len(all_txns):,} transactions (committed).")


if __name__ == "__main__":
    main()
