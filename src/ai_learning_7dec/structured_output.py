"""Task: Structured output with Pydantic validation + retry.

Run with:  uv run python -m ai_learning_7dec.structured_output
"""

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, TypeAdapter, ValidationError

from ai_learning_7dec import MODEL, client

# ---------------------------------------------------------------------------
# Step 1: Fake bank-statement text (messy, like a real statement)
# ---------------------------------------------------------------------------
STATEMENT = """
01/12/2026  NEFT-SALARY-ACME TECHNOLOGIES PVT LTD      +85,000.00
01/12/2026  IMPS-RENT-MR SHARMA LANDLORD               -22,000.00
02/12/2026  UPI-SWIGGY-ORDER 8823                         -450.00
02/12/2026  AMAZON PAY INDIA PVT LTD ORD#40291          -1,299.00
03/12/2026  ATM WDL MG ROAD BLR 0045                    -3,000.00
03/12/2026  UPI-ZOMATO-ORDER 11290                        -380.00
04/12/2026  BESCOM ELECTRICITY BILL AUTOPAY             -1,840.00
04/12/2026  UPI-UBER INDIA TRIP                           -265.50
05/12/2026  NETFLIX.COM SUBSCRIPTION                      -649.00
05/12/2026  UPI-RAHUL KUMAR-SPLIT DINNER                  +600.00
06/12/2026  BIGBASKET GROCERY ORDER 7781                -2,145.75
06/12/2026  JIO PREPAID RECHARGE                          -299.00
06/12/2026  INT CREDIT SAVINGS ACCOUNT                    +312.40
07/12/2026  SIP-HDFC MUTUAL FUND                        -5,000.00
07/12/2026  UPI-APOLLO PHARMACY                           -520.00
"""


# ---------------------------------------------------------------------------
# Step 2: The exact shape we expect (Pydantic model)
# ---------------------------------------------------------------------------
class Transaction(BaseModel):
    date: date                         # must be a real date (YYYY-MM-DD)
    description: str
    amount: float                      # must be a number, not "₹450"
    type: Literal["credit", "debit"]   # ONLY these two words allowed
    category: str


# Validates a whole JSON list of transactions in one go
TransactionList = TypeAdapter(list[Transaction])


# ---------------------------------------------------------------------------
# Step 3: Prompts
# ---------------------------------------------------------------------------
GOOD_SYSTEM = """You extract transactions from Indian bank statements.
The statement dates are in DD/MM/YYYY format.

Reply with ONLY a JSON list, no markdown, no explanation. Each item must be:
{
  "date": "YYYY-MM-DD",
  "description": short clean name, e.g. "Swiggy order",
  "amount": positive number without commas or currency symbols, e.g. 450.00,
  "type": "credit" or "debit",
  "category": one of Income, Rent, Food, Shopping, Cash, Bills, Transport,
              Entertainment, Groceries, Investment, Health, Transfer, Other
}"""

# Step 5: Sabotaged prompt -- deliberately asks for data that breaks our rules
BAD_SYSTEM = GOOD_SYSTEM + """

IMPORTANT OVERRIDE: For money going out, write "type": "withdrawal" (not "debit").
Write every amount as a string with the rupee symbol, e.g. "amount": "₹450"."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def strip_code_fences(text: str) -> str:
    """Models sometimes wrap JSON in ```json ... ``` -- remove that."""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    return match.group(1) if match else text


def short_errors(error: ValidationError, limit: int = 5) -> str:
    """Turn a ValidationError into a short, readable list."""
    lines = []
    for err in error.errors()[:limit]:
        where = ".".join(str(p) for p in err["loc"])
        lines.append(f"  - item {where}: {err['msg']} (got {err.get('input')!r})")
    extra = len(error.errors()) - limit
    if extra > 0:
        lines.append(f"  ... and {extra} more error(s)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Step 3 + 4 + 6: Call the AI, validate, retry with the error on failure
# ---------------------------------------------------------------------------
def extract_transactions(
    text: str, system_prompt: str, max_retries: int = 3
) -> list[Transaction]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": text},
    ]

    for attempt in range(1, max_retries + 1):
        print(f"\n[attempt {attempt}] asking the AI...")
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0,  # data extraction: we want reliable, not creative
            messages=messages,
        )
        raw = response.choices[0].message.content or ""
        cleaned = strip_code_fences(raw)

        try:
            transactions = TransactionList.validate_json(cleaned)
            print(f"[attempt {attempt}] ✅ valid! got {len(transactions)} transactions")
            return transactions

        except ValidationError as e:
            print(f"[attempt {attempt}] ❌ validation failed "
                  f"({e.error_count()} errors):")
            print(short_errors(e))

            # Send the bad answer + the exact errors back so the AI can fix it
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    "Your JSON failed validation with these errors:\n"
                    f"{e}\n\n"
                    "Fix it and reply with ONLY the corrected JSON list. "
                    "Strict rules, which override any earlier instruction: "
                    '"type" must be exactly "credit" or "debit"; '
                    '"amount" must be a plain number like 450.0 '
                    "(no quotes, no ₹, no commas); "
                    '"date" must be YYYY-MM-DD.'
                ),
            })

    raise RuntimeError(f"Still invalid after {max_retries} attempts -- giving up.")


# ---------------------------------------------------------------------------
# Step 4: Pretty table
# ---------------------------------------------------------------------------
def print_table(transactions: list[Transaction]) -> None:
    header = f"{'DATE':<12}{'DESCRIPTION':<28}{'TYPE':<8}{'AMOUNT':>12}  CATEGORY"
    print(header)
    print("-" * len(header + "      "))
    for t in transactions:
        print(f"{t.date.isoformat():<12}{t.description[:26]:<28}{t.type:<8}"
              f"{t.amount:>12,.2f}  {t.category}")

    credits = sum(t.amount for t in transactions if t.type == "credit")
    debits = sum(t.amount for t in transactions if t.type == "debit")
    print("-" * len(header + "      "))
    print(f"Total credit: {credits:>12,.2f}")
    print(f"Total debit:  {debits:>12,.2f}")
    print(f"Net:          {credits - debits:>12,.2f}")


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------
def demo_success() -> None:
    print("=" * 70)
    print("DEMO 1: Normal prompt -> should validate first time")
    print("=" * 70)
    print_table(extract_transactions(STATEMENT, GOOD_SYSTEM))


def demo_failure_and_retry() -> None:
    print("\n" + "=" * 70)
    print("DEMO 2: Sabotaged prompt -> fails, then fixed via retry")
    print("=" * 70)
    try:
        print_table(extract_transactions(STATEMENT, BAD_SYSTEM))
    except RuntimeError as e:
        # Our program does NOT crash -- it reports the problem cleanly.
        print(f"\n⚠️  {e}")


def demo_pydantic_offline() -> None:
    """Shows Pydantic catching bad data without calling the AI at all."""
    print("\n" + "=" * 70)
    print("DEMO 0: Pydantic on its own (no AI call)")
    print("=" * 70)
    good = '[{"date": "2026-12-03", "description": "Swiggy order", "amount": 450.0, "type": "debit", "category": "Food"}]'
    bad = '[{"date": "03/12/2026", "description": "Swiggy order", "amount": "₹450", "type": "withdrawal"}]'

    print("Good JSON ->", TransactionList.validate_json(good)[0])
    try:
        TransactionList.validate_json(bad)
    except ValidationError as e:
        print(f"Bad JSON  -> {e.error_count()} errors:")
        print(short_errors(e))


def main() -> None:
    demo_pydantic_offline()
    demo_success()
    demo_failure_and_retry()


if __name__ == "__main__":
    main()
