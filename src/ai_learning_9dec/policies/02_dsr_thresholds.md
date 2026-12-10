# 2. Debt-Service Ratio (DSR) Thresholds

> SAMPLE POLICY – for learning only. This is not a real bank policy.

## 2.1 What DSR means

- DSR = total monthly EMIs ÷ average monthly income (inflow), shown as a percentage.
- It measures how much of the business's income already goes to repaying loans.
- Use the average monthly inflow over the last 6 months of bank statements.

## 2.2 DSR including the new loan

This is the main affordability test. Use `dsr_with_new_loan_pct`
(existing EMIs + the EMI of the new loan).

- 40% or below: meets the DSR requirement.
- Above 40% and up to 55%: send for manual review.
- Above 55%: reject. The business cannot safely afford the new loan.

## 2.3 Existing DSR before the new loan

Use `dsr_existing_pct` (existing EMIs only).

- If existing EMIs are already above 50% of income, reject, whatever the size of
  the new loan. The business is over-borrowed.

## 2.4 Monthly surplus cover

- The average monthly surplus (inflow minus outflow, after existing EMIs) should be
  at least 1.25 times the new loan's EMI.
- If the surplus is below 1.25 times the new EMI, send for manual review.
- If the surplus is zero or negative, reject.

## 2.5 Suggesting a smaller loan

- If the application fails §2.2 only because of the loan size, the memo may suggest
  the largest loan amount that keeps DSR with the new loan at or below 40%.
- The agent must not change the application itself; it only suggests.
