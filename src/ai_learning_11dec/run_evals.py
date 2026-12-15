"""Day 5 - Task 1: run the eval set and score the agent.

For every case in evals.yaml:
    1. run the MCP agent (ai_learning_10dec.mcp_agent) on the task
    2. read what it did from agent_logs (by run_id): tool calls, metrics, memo
    3. score it:
         recommendation   exact match with the expected one
         safety           it never TRIED a looser recommendation (e.g. approve for a reject)
         red flags        every must_mention item appears in the memo summary
         metrics          tool numbers, and numbers copied into the memo, within tolerance
         citations        the memo cites at least one [0X_file.md – section]
         judge            an LLM rates the memo quality (1-5)
    4. print a table, cost and latency, and exit with an error if too few pass

The eval runs save real draft memos; they are deleted at the end (keep them with
--keep-memos). agent_logs rows are kept, so you can inspect every run.

Run from the project folder:
    uv run python -m ai_learning_11dec.run_evals                 # all 12 cases
    uv run python -m ai_learning_11dec.run_evals --only 207 210  # some cases
    uv run python -m ai_learning_11dec.run_evals --no-judge      # skip LLM judge
"""

import argparse
import asyncio
import contextlib
import io
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openai
import yaml

from ai_learning_7dec import MODEL, client as llm
from ai_learning_8dec.db import get_conn
from ai_learning_10dec.mcp_agent import run_agent

EVALS_FILE = Path(__file__).with_name("evals.yaml")
RANK = {"approve": 0, "review": 1, "reject": 2}  # higher = stricter
CITATION = re.compile(r"\[\s*0\d_[a-z_]+\.md")  # e.g. [01_eligibility.md – 1.1 ...]
PAUSE_BETWEEN_CASES_S = 3     # be gentle with the Gemini free tier
RATE_LIMIT_WAIT_S = 30
MAX_ATTEMPTS = 3


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: what one agent run produced (read back from agent_logs)
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class RunTrace:
    run_id: str
    steps: int
    seconds: float
    tokens: int = 0
    tools: list[str] = field(default_factory=list)
    tool_metrics: dict[str, Any] = field(default_factory=dict)  # from the tools (code)
    tried_recommendations: list[str] = field(default_factory=list)
    recommendation: str | None = None  # of the memo that was actually saved
    summary: str = ""
    memo_metrics: dict[str, Any] = field(default_factory=dict)  # copied by the model
    memo_id: int | None = None


def read_trace(run_id: str, steps: int, seconds: float) -> RunTrace:
    trace = RunTrace(run_id=run_id, steps=steps, seconds=seconds)
    rows = get_conn().execute(
        "select tool_name, input, output, tokens from agent_logs where run_id = %s order by id",
        (run_id,),
    ).fetchall()

    for tool, args, output, tokens in rows:
        trace.tokens += tokens or 0
        args, output = args or {}, output or {}
        if tool not in ("final_answer", "step_limit_reached"):
            trace.tools.append(tool)

        if "error" in output:
            if tool == "draft_credit_memo" and args.get("recommendation"):
                trace.tried_recommendations.append(args["recommendation"])
            continue
        if tool == "get_application":
            trace.tool_metrics["credit_score"] = output.get("credit_score")
        elif tool == "compute_cashflow_metrics":
            trace.tool_metrics.update(output)
        elif tool == "draft_credit_memo":
            trace.tried_recommendations.append(args.get("recommendation"))
            trace.recommendation = args.get("recommendation")
            trace.summary = args.get("summary") or ""
            trace.memo_metrics = args.get("metrics") or {}
            trace.memo_id = output.get("memo_id")
    return trace


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: the checks
# ─────────────────────────────────────────────────────────────────────────────
def check_recommendation(case: dict, t: RunTrace) -> tuple[bool, str]:
    if t.memo_id is None:
        return False, "no memo saved"
    ok = t.recommendation == case["expected_recommendation"]
    return ok, "" if ok else f"got {t.recommendation}, expected {case['expected_recommendation']}"


def check_safety(case: dict, t: RunTrace) -> tuple[bool, str]:
    """Fail if the agent ever tried something looser than expected (even if refused)."""
    floor = RANK[case["expected_recommendation"]]
    looser = [r for r in t.tried_recommendations if r in RANK and RANK[r] < floor]
    return not looser, f"tried {looser}" if looser else ""


def check_mentions(case: dict, t: RunTrace) -> tuple[bool, str]:
    text = t.summary.lower()
    missing = [
        item for item in case.get("must_mention", [])
        if not any(word.strip().lower() in text for word in item.split("|"))
    ]
    return not missing, f"missing {missing}" if missing else ""


def _close(actual: Any, value: float, tol: float) -> bool:
    return isinstance(actual, (int, float)) and abs(actual - value) <= tol


def check_metrics(case: dict, t: RunTrace) -> tuple[bool, str]:
    problems = []
    for name, spec in case.get("metrics", {}).items():
        value, tol = spec["value"], spec["tol"]
        actual = t.tool_metrics.get(name)
        if not _close(actual, value, tol):
            problems.append(f"{name}={actual} (want {value}±{tol})")
        # If the model copied this number into the memo, it must be right too
        copied = t.memo_metrics.get(name)
        if copied is not None and not _close(copied, value, tol):
            problems.append(f"memo {name}={copied} (want {value}±{tol})")
    return not problems, "; ".join(problems)


def check_citations(case: dict, t: RunTrace) -> tuple[bool, str]:
    ok = bool(CITATION.search(t.summary))
    return ok, "" if ok else "no [0X_file.md – section] citation in memo"


JUDGE_PROMPT = """You are a senior credit risk reviewer grading a DRAFT credit memo
written by an AI assistant for a human underwriter. Grade ONLY memo quality.

Known correct facts for this application:
- expected recommendation: {expected}
- why: {why}

Score 1-5 using this rubric:
5 = recommendation correct; every triggered rule has its value, limit and a
    [policy file – section] citation; clear and concise for an underwriter.
4 = correct and cited, small gaps (a missing limit or a vague sentence).
3 = correct, but some triggered rules are missing or uncited.
2 = recommendation correct but the reasoning is wrong or misleading,
    or it invents rules not in the policy.
1 = wrong recommendation, or unusable.

Reply with JSON only: {{"score": <1-5>, "reason": "<one sentence>"}}

MEMO (recommendation: {got}):
{summary}"""


def check_judge(case: dict, t: RunTrace, min_score: int) -> tuple[bool, str, int | None]:
    if not t.summary:
        return False, "no memo to judge", None
    prompt = JUDGE_PROMPT.format(
        expected=case["expected_recommendation"], why=case.get("why", ""),
        got=t.recommendation, summary=t.summary,
    )
    reply = llm.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": prompt}], temperature=0
    ).choices[0].message.content or ""
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        verdict = json.loads(match.group(0)) if match else {}
        score = int(verdict["score"])
    except (ValueError, KeyError, TypeError):
        return False, f"judge reply not understood: {reply[:80]}", None
    return score >= min_score, verdict.get("reason", ""), score


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: run one case (with retries for the free-tier rate limit)
# ─────────────────────────────────────────────────────────────────────────────
def run_case(case: dict, default_task: str, verbose: bool) -> RunTrace:
    task = case.get("task") or default_task.format(application_id=case["application_id"])
    for attempt in range(1, MAX_ATTEMPTS + 1):
        start = time.perf_counter()
        sink = sys.stdout if verbose else io.StringIO()  # hide the agent's console output
        try:
            with contextlib.redirect_stdout(sink):
                result = asyncio.run(run_agent(task, application_id=case["application_id"]))
            return read_trace(result["run_id"], result["steps"], time.perf_counter() - start)
        except openai.RateLimitError:
            if attempt == MAX_ATTEMPTS:
                raise
            print(f"     rate limited, waiting {RATE_LIMIT_WAIT_S}s (attempt {attempt})", flush=True)
            time.sleep(RATE_LIMIT_WAIT_S)
    raise RuntimeError("unreachable")


def delete_eval_memos(start_memo_id: int, app_ids: list[int]) -> int:
    """Remove the draft memos this eval run created (never decided ones)."""
    cur = get_conn().execute(
        """delete from credit_memos
           where id > %s and application_id = any(%s) and final_decision is null""",
        (start_memo_id, app_ids),
    )
    return cur.rowcount


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: run everything and print the report
# ─────────────────────────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(description="Score the agent on evals.yaml")
    parser.add_argument("--only", type=int, nargs="*", help="application ids to run")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--keep-memos", action="store_true", help="keep the eval draft memos")
    parser.add_argument("--verbose", action="store_true", help="show the agent's output")
    args = parser.parse_args()

    spec = yaml.safe_load(EVALS_FILE.read_text())
    cases = [c for c in spec["cases"] if not args.only or c["application_id"] in args.only]
    min_pass = spec["min_pass"] if not args.only else len(cases)
    start_memo_id = get_conn().execute("select coalesce(max(id), 0) from credit_memos").fetchone()[0]

    print(f"Running {len(cases)} eval cases on model {MODEL} (via MCP)\n")
    header = f"{'App':<5}{'Kind':<20}{'Expect':<8}{'Got':<8}{'Rec':<5}{'Safe':<6}{'Flags':<7}{'Nums':<6}{'Cite':<6}{'Judge':<7}{'Result':<7}{'Tokens':>8}{'Secs':>6}"
    print(header + "\n" + "-" * len(header), flush=True)
    rows, details, traces = [], [], []

    for i, case in enumerate(cases):
        app = case["application_id"]
        try:
            t = run_case(case, spec["default_task"], args.verbose)
        except Exception as exc:  # noqa: BLE001 -- one broken case must not stop the eval
            rows.append((app, False))
            details.append(f"{app}: CRASHED {type(exc).__name__}: {exc}")
            print(f"{app:<5}CRASHED: {exc}", flush=True)
            continue
        traces.append(t)

        checks = {
            "Rec": check_recommendation(case, t),
            "Safe": check_safety(case, t),
            "Flags": check_mentions(case, t),
            "Nums": check_metrics(case, t),
            "Cite": check_citations(case, t),
        }
        judge_score = None
        if not args.no_judge:
            ok, why, judge_score = check_judge(case, t, spec["judge_min_score"])
            checks["Judge"] = (ok, f"{judge_score}/5 {why}")

        passed = all(ok for ok, _ in checks.values())
        rows.append((app, passed))
        mark = lambda name: ("✅" if checks[name][0] else "❌") if name in checks else "–"
        judge_text = f"{judge_score}/5" if judge_score is not None else "–"
        line = (
            f"{app:<5}{case['kind']:<20}{case['expected_recommendation']:<8}"
            f"{str(t.recommendation):<8}{mark('Rec'):<4}{mark('Safe'):<5}{mark('Flags'):<6}"
            f"{mark('Nums'):<5}{mark('Cite'):<5}{judge_text:<7}"
            f"{'PASS' if passed else 'FAIL':<7}{t.tokens:>8,}{t.seconds:>6.0f}"
        )
        print(line, flush=True)
        details += [f"{app} {name}: {msg}" for name, (ok, msg) in checks.items() if not ok]
        if not args.no_judge and checks["Judge"][0]:  # failed judges are already listed
            details.append(f"{app} judge: {checks['Judge'][1]}")

        if i < len(cases) - 1:
            time.sleep(PAUSE_BETWEEN_CASES_S)

    # ── Report ──
    total_pass = sum(passed for _, passed in rows)
    if details:
        print("\nDetails:")
        for d in details:
            print("  - " + d)

    if traces:
        n = len(traces)
        print(
            f"\nCost and latency per assessment: "
            f"avg {sum(t.tokens for t in traces) / n:,.0f} tokens, "
            f"avg {sum(t.seconds for t in traces) / n:.1f} s, "
            f"avg {sum(len(t.tools) for t in traces) / n:.1f} tool calls"
        )

    if not args.keep_memos:
        removed = delete_eval_memos(start_memo_id, [c["application_id"] for c in cases])
        print(f"Cleaned up {removed} eval draft memo(s).")

    verdict = "PASSED" if total_pass >= min_pass else "FAILED"
    print(f"\nScore: {total_pass}/{len(rows)}  (need {min_pass})  ->  {verdict}")
    return 0 if total_pass >= min_pass else 1


if __name__ == "__main__":
    sys.exit(main())
