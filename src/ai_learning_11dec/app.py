"""Day 5 – Task 2: Streamlit UI for the underwriter.

RUN (from the project folder)
    uv run streamlit run src/ai_learning_11dec/app.py

HOW STREAMLIT WORKS (important!)
    Streamlit runs this WHOLE file from top to bottom every time the user
    clicks or changes anything. So:
      - slow things (database reads) are cached with @st.cache_data
      - things we must remember between clicks go in st.session_state
"""

import asyncio
import contextlib
import io
import re
import time
from datetime import timedelta, timezone

import openai
import psycopg
import streamlit as st

from ai_learning_8dec.db import connect, get_conn
from ai_learning_10dec.decide import record_decision, record_referral
from ai_learning_10dec.mcp_agent import run_agent
from ai_learning_11dec.ask import ask_agent, tools_used

# Times are stored in UTC. Show them in India time, wherever the app runs
# (Streamlit Cloud's servers use UTC). India has no daylight saving, so a fixed offset is exact.
LOCAL_TZ = timezone(timedelta(hours=5, minutes=30), "IST")

st.set_page_config(page_title="SME Loan Underwriting", page_icon="🏦", layout="wide")
st.title("SME Loan Underwriting Assistant")


# ---------------------------------------------------------------------------
# Step 2: pick an application in the sidebar
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60)  # remember the list for 60 s instead of querying on every click
def load_applications() -> list[dict]:
    """Read every loan application with its business name, in id order."""
    with get_conn().cursor() as cur:
        cur.execute(
            """select la.id, a.business_name, a.industry, la.amount, la.status
               from loan_applications la
               join applicants a on a.id = la.applicant_id
               order by la.id"""
        )
        columns = [col.name for col in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def label(app: dict) -> str:
    """How one application looks in the dropdown, e.g. '207 – Sharma Textiles – ₹800,000'."""
    return f"{app['id']} – {app['business_name']} – ₹{app['amount']:,.0f}"


applications = load_applications()

if not applications:
    st.warning("No loan applications found. Run the Day 2 seed script first.")
    st.stop()  # nothing else on the page makes sense without applications

# The dropdown stores only the id; we always look the application up in the
# freshly loaded list, so the status shown is never a stale copy from before a decision.
by_id = {app["id"]: app for app in applications}

with st.sidebar:
    st.header("Application")
    application_id: int = st.selectbox(  # Step 3 (Assess button) uses this
        "Pick an application",
        options=list(by_id),
        format_func=lambda app_id: label(by_id[app_id]),  # what the user sees
    )
    chosen = by_id[application_id]
    st.caption(f"Industry: {chosen['industry']}  ·  Status: {chosen['status']}")
    ASK_VIEW = "💬 Ask the agent"
    view = st.radio("View", ["📋 Assessment", ASK_VIEW], horizontal=True, key="view")


# ---------------------------------------------------------------------------
# Day 5 extra: "Ask the agent" – questions about the selected customer
# ---------------------------------------------------------------------------
# Same MCP agent, but READ-ONLY and limited to this customer (enforced in code
# by ask.py / mcp_agent.guard_call): it cannot draft memos or make decisions.
SUGGESTED_QUESTIONS = [
    "What are the main risks for this customer?",
    "How many bounced EMIs are there, and what does the policy say?",
    "What is the DSR with the new loan, and is it within policy?",
    "Which documents should this applicant submit?",
]


@st.cache_data  # a finished run never changes
def cached_tools_used(run_id: str) -> list[dict]:
    return tools_used(run_id)


def show_tools_used(turn: dict) -> None:
    """Small expander under an answer: which tools the agent used, and how long it took."""
    calls = cached_tools_used(turn["run_id"])
    with st.expander(f"🔧 {len(calls)} tool call(s) · {turn['seconds']} s"):
        for call in calls:
            args = ", ".join(f"{k}={v}" for k, v in call["input"].items())
            line = f"`{call['tool']}`({args})"
            st.markdown(f"- {line}  ❌ {call['error']}" if call["error"] else f"- {line}")
        st.caption(f"run_id: `{turn['run_id']}`")


if view == ASK_VIEW:
    st.subheader(f"💬 Ask about application {application_id} – {chosen['business_name']}")
    st.caption(
        "Answers come from the same tools as the assessment, with policy citations. "
        "The chat can only **read** this customer's data: it cannot draft memos or decide."
    )

    # One conversation per application, kept between clicks
    chats: dict[int, list[dict]] = st.session_state.setdefault("chats", {})
    chat = chats.setdefault(application_id, [])

    picked = None
    if not chat:  # a new conversation: offer some starting questions
        st.markdown("**Try a question:**")
        cols = st.columns(2)
        for i, suggestion in enumerate(SUGGESTED_QUESTIONS):
            if cols[i % 2].button(suggestion, key=f"suggest_{i}", width="stretch"):
                picked = suggestion
    elif st.sidebar.button("🧹 Clear this chat", width="stretch"):
        chat.clear()
        st.rerun()

    for turn in chat:  # the conversation so far
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("run_id"):
                show_tools_used(turn)

    question = st.chat_input("Ask about this customer, e.g. “Why is the DSR a problem?”") or picked
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        history = [{"role": t["role"], "content": t["content"]} for t in chat]
        with st.chat_message("assistant"):
            try:
                with st.spinner("The agent is looking it up (10–40 s)…"):
                    reply = ask_agent(application_id, question, history)
            except Exception as exc:  # rate limit, server asleep, ... -> message, not a crash
                st.error(f"Could not get an answer: {exc}. Wait a moment and try again.")
                st.stop()
        chat.append({"role": "user", "content": question})
        chat.append({
            "role": "assistant",
            "content": reply.get("answer") or reply.get("error") or "No answer.",
            "run_id": reply["run_id"],
            "seconds": reply["seconds"],
        })
        st.rerun()  # redraw the chat with the new answer in it

    st.stop()  # the assessment page below is not shown in this view


# ---------------------------------------------------------------------------
# Step 3: run the assessment (the same MCP agent our evals tested)
# ---------------------------------------------------------------------------
TASK = "Assess application {application_id} and draft a credit memo."  # same as evals.yaml
RETRY_WAIT_S = 30
MAX_ATTEMPTS = 3
# Worth retrying: 429 (too many requests) and 5xx such as 503 (model busy)
RETRYABLE = (openai.RateLimitError, openai.InternalServerError)


def assess(application_id: int) -> dict:
    """Run the agent once and return {run_id, steps, answer[, error]}, plus seconds."""
    task = TASK.format(application_id=application_id)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            start = time.perf_counter()
            # run_agent prints its steps to the terminal; hide that from the web page
            with contextlib.redirect_stdout(io.StringIO()):
                result = asyncio.run(run_agent(task, application_id=application_id))
            result["seconds"] = round(time.perf_counter() - start, 1)
            return result
        except RETRYABLE as exc:
            if attempt == MAX_ATTEMPTS:
                raise
            st.toast(f"Model busy ({exc.status_code}) – waiting {RETRY_WAIT_S}s (try {attempt})")
            time.sleep(RETRY_WAIT_S)
    raise RuntimeError("unreachable")


# Results survive reruns (every click reruns this file) in session_state,
# one per application, so switching applications does not lose earlier results.
if "assessments" not in st.session_state:
    st.session_state["assessments"] = {}  # {application_id: result}
assessments: dict[int, dict] = st.session_state["assessments"]

with st.sidebar:
    already_done = application_id in assessments
    clicked = st.button(
        "Re-run assessment" if already_done else "Assess application",
        type="primary",
        width="stretch",
    )

if clicked:
    try:
        with st.spinner(f"Agent is assessing application {application_id} (20–60 s)…"):
            assessments[application_id] = assess(application_id)
    except RETRYABLE:
        st.error("The model is still busy or rate limited. Wait a minute and try again.")
    except Exception as exc:  # show any other problem on the page instead of a crash
        st.error(f"The assessment failed: {exc}")

result = assessments.get(application_id)

st.subheader(f"Application {application_id} – {chosen['business_name']}")

if result is None:
    st.info("Click **Assess application** in the sidebar to run the agent.")
    st.stop()  # nothing more to show until there is a result

if result.get("error"):
    st.error(result["error"])
else:
    st.success(f"Assessment finished in {result['seconds']} s, {result['steps']} agent steps.")

st.caption(f"run_id: `{result['run_id']}`")


# ---------------------------------------------------------------------------
# Step 4: show the metrics and the hard rules
# ---------------------------------------------------------------------------
# We read the tool outputs from agent_logs, NOT from the agent's text answer:
# these are the exact numbers our code calculated, so the underwriter can trust them.
@st.cache_data  # a finished run never changes, so cache it forever by run_id
def load_run(run_id: str) -> list[dict]:
    """Every logged step of one agent run, in order."""
    with get_conn().cursor() as cur:
        cur.execute(
            """select step, tool_name, input, output, tokens, duration_ms
               from agent_logs where run_id = %s order by id""",
            (run_id,),
        )
        columns = [col.name for col in cur.description]
        return [dict(zip(columns, row)) for row in cur.fetchall()]


def last_output(steps: list[dict], tool_name: str) -> dict | None:
    """Output of the LAST call to a tool in this run (None if it was never called)."""
    outputs = [s["output"] for s in steps if s["tool_name"] == tool_name]
    return outputs[-1] if outputs else None


def rupees(amount: float) -> str:
    return f"₹{amount:,.0f}"


RESULT_ICON = {"meets": "🟢 meets", "review": "🟠 review", "reject": "🔴 reject"}

steps = load_run(result["run_id"])
metrics = last_output(steps, "compute_cashflow_metrics")
rules = last_output(steps, "check_hard_rules")

st.markdown("### Cash-flow metrics")
if not metrics or "error" in metrics:
    st.warning("The agent did not compute the cash-flow metrics in this run.")
else:
    st.caption(f"Calculated in code from {metrics['months_of_data']} months of bank transactions.")
    row1 = st.columns(4)
    row1[0].metric("Avg monthly inflow", rupees(metrics["avg_monthly_inflow"]))
    row1[1].metric("Avg monthly outflow", rupees(metrics["avg_monthly_outflow"]))
    row1[2].metric("Avg monthly surplus", rupees(metrics["avg_monthly_surplus"]))
    row1[3].metric("New loan EMI", rupees(metrics["new_loan_emi"]))
    row2 = st.columns(4)
    row2[0].metric("DSR with new loan", f"{metrics['dsr_with_new_loan_pct']}%")
    row2[1].metric("Existing DSR", f"{metrics['dsr_existing_pct']}%")
    row2[2].metric("Bounced payments", metrics["bounce_count"])
    row2[3].metric("Income volatility", f"{metrics['income_volatility_pct']}%")

st.markdown("### Hard rules")
if not rules or "error" in rules:
    st.warning("The agent did not run the hard-rule checks in this run.")
else:
    outcome = rules["hard_rule_outcome"]
    show = {"approve": st.success, "review": st.warning, "reject": st.error}[outcome]
    show(f"Hard-rule outcome: **{outcome.upper()}**  ·  the agent may be stricter, never looser.")
    st.dataframe(
        [
            {
                "Rule": check["rule"].replace("_", " ").capitalize(),
                "Value": str(check["value"]),  # str: values mix numbers and text
                "Limit": check["limit"],
                "Result": RESULT_ICON.get(check["result"], check["result"]),
                "Policy": check["citation"],
            }
            for check in rules["checks"]
        ],
        hide_index=True,
        width="stretch",
    )



# ---------------------------------------------------------------------------
# Step 5: show the credit memo the agent saved, with its citations
# ---------------------------------------------------------------------------
# The chain that makes this an audit trail:
#   run_id -> agent_logs (draft_credit_memo row) -> memo_id -> credit_memos
CITATION = re.compile(r"\[\s*0\d_[a-z_]+\.md[^\]]*\]")  # e.g. [01_eligibility.md – 1.1 ...]
RANK = {"approve": 0, "review": 1, "reject": 2}  # higher = stricter
BADGE = {"approve": st.success, "review": st.warning, "reject": st.error}


def saved_memo_id(steps: list[dict]) -> int | None:
    """memo_id from the last SUCCESSFUL draft_credit_memo call of this run.

    A call can be refused by the guardrail (looser than the hard rules); those
    outputs have no memo_id, so we skip them.
    """
    ids = [
        s["output"]["memo_id"]
        for s in steps
        if s["tool_name"] == "draft_credit_memo" and "memo_id" in (s["output"] or {})
    ]
    return ids[-1] if ids else None


def load_memo(memo_id: int) -> dict | None:
    """One memo. Not cached: the underwriter's decision (Step 7) changes it."""
    with get_conn().cursor() as cur:
        cur.execute(
            """select id, recommendation, summary, created_at,
                      final_decision, decided_by, decided_at
               from credit_memos where id = %s""",
            (memo_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return dict(zip([col.name for col in cur.description], row))


def show_memo(memo: dict) -> None:
    """Badge, comparison with the hard rules, memo text and the policies it cites."""
    recommendation = memo["recommendation"]

    # 1. The AI's recommendation as a coloured badge
    BADGE[recommendation](f"AI recommendation: **{recommendation.upper()}**  ·  memo #{memo['id']}")

    # 2. Compare it with the hard rules from Step 4 (AI may be stricter, never looser)
    if rules and "hard_rule_outcome" in rules:
        rule_outcome = rules["hard_rule_outcome"]
        if recommendation == rule_outcome:
            st.caption(f"✅ Agrees with the hard-rule outcome ({rule_outcome}).")
        elif RANK[recommendation] > RANK[rule_outcome]:
            st.caption(
                f"⚠️ Stricter than the hard rules ({rule_outcome} → {recommendation}). "
                "Read the memo to see the judgement behind it."
            )
        else:  # should never happen: the guarded memo tool refuses this
            st.error(f"🚨 Looser than the hard rules ({rule_outcome} → {recommendation}). Do not rely on it.")

    # 3. The memo text, and 4. the policies it relies on
    memo_col, sources_col = st.columns([3, 1])
    with memo_col, st.container(border=True):
        st.markdown(memo["summary"])
    with sources_col:
        st.markdown("**Policy sources cited**")
        citations = list(dict.fromkeys(CITATION.findall(memo["summary"])))  # unique, in order
        if citations:
            for citation in citations:
                st.markdown(f"- {citation.strip('[]')}")
        else:
            st.warning("No policy citations found in this memo.")
        drafted = memo["created_at"].astimezone(LOCAL_TZ)  # database stores UTC
        st.caption(f"Drafted {drafted:%d %b %Y, %H:%M} IST")


st.markdown("### Credit memo (AI draft)")
memo_id = saved_memo_id(steps)
memo = load_memo(memo_id) if memo_id else None

if memo is None:
    # No st.stop() here: the tool trace below is exactly what helps you see why.
    st.warning(
        "The agent did not save a credit memo in this run "
        "(or the guardrail refused it). Check the tool trace below, then re-run."
    )
else:
    show_memo(memo)


# ---------------------------------------------------------------------------
# Step 6: the tool trace – how the agent reached its recommendation
# ---------------------------------------------------------------------------
def short_result(tool_name: str, output: dict | None) -> str:
    """One readable line per tool result, for the trace table."""
    output = output or {}
    if "error" in output:
        return f"❌ {output['error']}"
    if tool_name == "get_application":
        return f"{output.get('business_name')} · ₹{output.get('amount', 0):,.0f} · score {output.get('credit_score')}"
    if tool_name == "get_transactions":
        return f"{len(output.get('transactions', []))} transactions"
    if tool_name == "compute_cashflow_metrics":
        return f"DSR {output.get('dsr_with_new_loan_pct')}% · surplus ₹{output.get('avg_monthly_surplus', 0):,.0f}"
    if tool_name == "check_hard_rules":
        triggered = output.get("triggered") or []
        return f"outcome {output.get('hard_rule_outcome')} · {len(triggered)} rule(s) triggered"
    if tool_name == "search_policy":
        if output.get("no_policy_found"):
            return "no policy found"
        sources = dict.fromkeys(r.get("source") for r in output.get("results", []))
        return f"{len(output.get('results', []))} chunks from " + ", ".join(filter(None, sources))
    if tool_name == "draft_credit_memo":
        return f"memo #{output.get('memo_id')} saved · {output.get('recommendation')}"
    if tool_name == "final_answer":
        answer = " ".join((output.get("answer") or "").split())  # newlines -> spaces
        return answer[:80] + "…"
    return str(output)[:80]


def short_input(tool_name: str, data: dict | None) -> str:
    """What the agent asked for, in one line."""
    data = data or {}
    if tool_name == "search_policy":
        return f'"{data.get("query")}"'
    if tool_name == "draft_credit_memo":
        return f"recommendation={data.get('recommendation')}"
    if tool_name == "final_answer":
        return "—"
    return ", ".join(f"{k}={v}" for k, v in data.items())


with st.expander("🔍 How the agent reached this – tool trace", expanded=memo is None):
    tool_calls = [s for s in steps if s["tool_name"] != "final_answer"]
    total_tokens = sum(s["tokens"] or 0 for s in steps)
    total_seconds = sum(s["duration_ms"] or 0 for s in steps) / 1000

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model calls", max((s["step"] for s in steps), default=0))
    c2.metric("Tool calls", len(tool_calls))
    c3.metric("Tokens", f"{total_tokens:,}")
    c4.metric("Logged time", f"{total_seconds:.1f} s")

    st.dataframe(
        [
            {
                "Step": s["step"],
                "Tool": s["tool_name"],
                "Asked for": short_input(s["tool_name"], s["input"]),
                "Result": short_result(s["tool_name"], s["output"]),
                "Time (ms)": s["duration_ms"],
            }
            for s in steps
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Step = one model call; tools in the same step were requested together. "
        "The first tool of a step also includes the model's thinking time."
    )

    # Full input/output of one call (expanders cannot be nested, so we use a picker)
    picked = st.selectbox(
        "See the full input and output of one call",
        options=range(len(steps)),
        format_func=lambda i: f"{i + 1}. step {steps[i]['step']} – {steps[i]['tool_name']}",
    )
    in_col, out_col = st.columns(2)
    with in_col:
        st.markdown("**Input**")
        st.json(steps[picked]["input"] or {}, expanded=True)
    with out_col:
        st.markdown("**Output**")
        st.json(steps[picked]["output"] or {}, expanded=False)


# ---------------------------------------------------------------------------
# Step 7: the underwriter's decision – the AI recommends, a HUMAN decides
# ---------------------------------------------------------------------------
# We do NOT write SQL here. Day 4's decide.py is the only code allowed to save
# a human decision: the database triggers (guardrails.sql) refuse anything else.
#   Approve -> final_decision 'approved', application 'approved'   (final)
#   Reject  -> final_decision 'rejected', application 'rejected'   (final)
#   Refer   -> memo stays undecided,      application 'review'     (senior decides)
def application_status(application_id: int) -> str:
    """Fresh from the database (the sidebar list is cached for 60 s)."""
    with get_conn().cursor() as cur:
        cur.execute("select status from loan_applications where id = %s", (application_id,))
        return cur.fetchone()[0]


def save_decision(choice: str, memo: dict, underwriter: str) -> None:
    """One transaction through decide.py; commits only if every step worked."""
    with connect() as conn:  # a NEW connection with a normal transaction
        if choice == "refer":
            record_referral(conn, application_id)
        else:
            record_decision(conn, memo["id"], application_id, choice, underwriter)
        conn.commit()


AI_AS_DECISION = {"approve": "approved", "reject": "rejected"}  # "review" has no match

st.markdown("### Underwriter decision")

if memo is None:
    st.info("There is no AI memo to decide on. Re-run the assessment first.")
    st.stop()

status = application_status(application_id)

# Show the result of the last click (it would be lost when the page refreshes)
if flash := st.session_state.pop("flash", None):
    st.success(flash)

if memo["final_decision"]:  # already decided: decisions are final (audit trail)
    decided = memo["decided_at"].astimezone(LOCAL_TZ)
    BADGE[{"approved": "approve", "rejected": "reject"}[memo["final_decision"]]](
        f"Final decision: **{memo['final_decision'].upper()}** by **{memo['decided_by']}** "
        f"on {decided:%d %b %Y, %H:%M} IST. Decisions are final and cannot be changed."
    )
    st.stop()

if status in ("approved", "rejected"):  # decided earlier on another memo
    st.info(f"Application {application_id} is already **{status}** (decided on another memo).")
    st.stop()

if status == "review":
    st.warning("This case was **referred** for senior review. A senior underwriter can decide below.")

with st.container(border=True):
    underwriter = st.text_input("Your name (underwriter)", key="underwriter").strip()
    confirmed = st.checkbox(
        "I have read the memo, the metrics and the hard-rule results, "
        "and I take responsibility for this decision."
    )
    st.caption(
        f"AI recommends **{memo['recommendation']}**. Approve and Reject are final; "
        "Refer sends the case to a senior underwriter."
    )

    ready = bool(underwriter) and confirmed
    approve_col, reject_col, refer_col = st.columns(3)
    choice = None
    if approve_col.button("✅ Approve", disabled=not ready, width="stretch"):
        choice = "approved"
    if reject_col.button("❌ Reject", disabled=not ready, width="stretch"):
        choice = "rejected"
    if refer_col.button(
        "↪️ Refer to senior", disabled=not ready or status == "review", width="stretch"
    ):
        choice = "refer"

    if not ready:
        st.caption("Enter your name and tick the box to enable the buttons.")

    # Going against the AI is allowed (that is why a human decides), but make it visible
    if choice in ("approved", "rejected") and choice != AI_AS_DECISION.get(memo["recommendation"]):
        st.toast(f"You overrode the AI recommendation ({memo['recommendation']}).")

if choice:
    try:
        save_decision(choice, memo, underwriter)
    except psycopg.Error as exc:  # e.g. a guardrail trigger refused the write
        st.error(f"Not saved: {exc.diag.message_primary or exc}")
    else:
        load_applications.clear()  # the sidebar shows the status: refresh it
        st.session_state["flash"] = (
            f"Referred application {application_id} for senior review."
            if choice == "refer"
            else f"Saved: memo #{memo['id']} → {choice} by {underwriter}."
        )
        st.rerun()  # redraw the page with the saved decision
