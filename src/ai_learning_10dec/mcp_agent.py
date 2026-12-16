"""Day 4 - Task 3: the agent as an MCP CLIENT.

Same agent loop as Day 2 (ai_learning_8dec/agent.py), with ONE big difference:
the agent no longer imports the tools. It talks to our MCP server instead.

    Day 2:   agent.py ──────────────► registry.py ──► tools
    Day 4:   mcp_agent.py ──MCP──► server.py ──► tools
             Claude Desktop ──MCP──┘   (the same server, the same guardrails)

The three changes:
    1. LIST    ask the server which tools it has         (client.list_tools)
    2. CONVERT turn each MCP tool into Gemini's format     (mcp_tool_to_llm_tool)
    3. ROUTE   send every tool call to the server          (client.call_tool)

Everything else (the prompt, the model, the step limit, the logging and the
console output) is unchanged, so both agents should give the same answers.

Run from the project folder:
    uv run python -m ai_learning_10dec.mcp_agent          # starts server.py over stdio

Use a running HTTP server instead (Day 5, e.g. on Render):
    MCP_SERVER_URL=https://<app>.onrender.com/mcp uv run python -m ai_learning_10dec.mcp_agent
    (MCP_API_KEY from .env / platform secrets is sent as the Bearer token)
"""

import asyncio
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport
from mcp.types import CallToolResult, TextContent, Tool

from ai_learning_7dec import MODEL, client as llm
from ai_learning_8dec import console
from ai_learning_8dec.config import MAX_AGENT_STEPS
from ai_learning_8dec.prompts import SYSTEM_PROMPT
from ai_learning_8dec.registry import _clean_schema, parse_arguments
from ai_learning_8dec.tracing import log_step, ms_since

# ─────────────────────────────────────────────────────────────────────────────
# Step 1: how to reach our MCP server
#   MCP_SERVER_URL not set -> start server.py ourselves over stdio (local, as before)
#   MCP_SERVER_URL set     -> connect to the running server over HTTP (Render),
#                             sending MCP_API_KEY as "Authorization: Bearer <key>"
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../AI LEARNING 7DEC

# Render's free tier sleeps when idle and needs 30-60 s to wake up,
# so give the first connection (and each call) plenty of time.
CONNECT_TIMEOUT_S = 90

# What server.py needs. NOT MCP_TRANSPORT: the child we start must always use stdio.
SERVER_ENV_KEYS = ("DATABASE_URL", "GEMINI_API_KEY", "GEMINI_BASE_URL", "GEMINI_MODEL")


def make_transport() -> StdioTransport | StreamableHttpTransport:
    """Pick how to reach the server from the environment (.env or platform secrets)."""
    url = os.getenv("MCP_SERVER_URL")
    if not url:
        return StdioTransport(
            command="uv",
            args=["run", "python", "-m", "ai_learning_10dec.server"],
            cwd=str(PROJECT_ROOT),  # so .env and the packages are found
            # A stdio server inherits only a few safe variables (PATH, HOME...).
            # Where there is no .env (GitHub Actions), pass it the settings it needs.
            # MCP_TRANSPORT is forced to stdio: server.py loads .env, and a local
            # .env with MCP_TRANSPORT=http (for testing Render settings) would make
            # the child start a web server instead and the connection would fail.
            # load_dotenv never overrides a variable that is already set.
            env={key: os.environ[key] for key in SERVER_ENV_KEYS if key in os.environ}
            | {"MCP_TRANSPORT": "stdio"},
        )

    api_key = os.getenv("MCP_API_KEY")
    if not api_key:
        raise RuntimeError("MCP_SERVER_URL is set, so MCP_API_KEY is needed to call the server.")
    return StreamableHttpTransport(url, auth=api_key)  # a string = Bearer token


SERVER = make_transport()
SERVER_LABEL = os.getenv("MCP_SERVER_URL") or "local server.py (stdio)"  # never shows the key


# ─────────────────────────────────────────────────────────────────────────────
# Step 2: CONVERT an MCP tool into the format the LLM understands
# ─────────────────────────────────────────────────────────────────────────────
def mcp_tool_to_llm_tool(tool: Tool) -> dict[str, Any]:
    """MCP tool  ->  OpenAI-style tool definition (what Gemini reads).

    MCP gives:     name, description, input_schema (a JSON schema)
    Gemini wants:  {"type": "function", "function": {name, description, parameters}}

    _clean_schema (from Day 2) removes keys Gemini rejects, such as "title",
    "default" and "additionalProperties", and simplifies Optional fields.
    """
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": _clean_schema(tool.input_schema),
        },
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 3: ROUTE one tool call through MCP (never crashes the agent)
# ─────────────────────────────────────────────────────────────────────────────
def _result_text(result: CallToolResult) -> str:
    """Join the text parts of an MCP result (used for error messages)."""
    return " ".join(part.text for part in result.content if isinstance(part, TextContent))


async def call_mcp_tool(mcp: Client, name: str, raw_arguments: str | None) -> dict[str, Any]:
    """Run ONE tool on the MCP server. Always returns a dict; never raises.

    Like run_tool() on Day 2: every problem comes back as {"error": "..."},
    so the model can read it, fix its input and try again.
    """
    # The model sends arguments as a JSON STRING; MCP wants a dict
    try:
        args = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return {"error": f"Arguments for {name} are not valid JSON: {raw_arguments}"}
    if not isinstance(args, dict):
        return {"error": f"Arguments for {name} must be a JSON object."}

    try:
        # raise_on_error=False: a bad input comes back as a result, not an exception
        result = await mcp.call_tool(name, args, raise_on_error=False)
    except Exception as exc:  # noqa: BLE001 -- server crashed / connection lost
        return {"error": f"{name} failed over MCP: {type(exc).__name__}: {exc}"}

    # The server refused the call (validation error, unknown tool, tool crashed)
    if result.is_error:
        return {"error": _result_text(result) or f"{name} failed on the MCP server."}

    # Success: our tools return dicts, which FastMCP gives back as structured data
    if isinstance(result.structured_content, dict):
        return result.structured_content
    return {"result": _result_text(result)}


# ─────────────────────────────────────────────────────────────────────────────
# Step 3b (Day 5 "Ask the agent"): limits enforced in CODE, not only in the prompt
# ─────────────────────────────────────────────────────────────────────────────
def guard_call(
    name: str, raw_arguments: str | None, allowed_tools: set[str] | None, scope: dict[str, int] | None
) -> dict[str, Any] | None:
    """Return {"error": ...} if this call is not allowed, else None.

    allowed_tools  only these tools may run (e.g. no draft_credit_memo in chat)
    scope          the ids the agent may look at, e.g. {"application_id": 207,
                   "applicant_id": 7}: the chat cannot read another customer
    """
    if allowed_tools is not None and name not in allowed_tools:
        return {"error": f"{name} is not available here. Only: {', '.join(sorted(allowed_tools))}."}
    if scope:
        args = parse_arguments(raw_arguments)
        for key, allowed in scope.items():
            if key in args and args[key] != allowed:
                ids = ", ".join(f"{k}={v}" for k, v in scope.items())
                return {"error": f"Only the selected customer can be used here ({ids})."}
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: the agent loop (same as Day 2, but async and talking to MCP)
# ─────────────────────────────────────────────────────────────────────────────
async def run_agent(
    task: str,
    application_id: int | None = None,
    max_steps: int = MAX_AGENT_STEPS,
    *,
    history: list[dict[str, str]] | None = None,
    allowed_tools: set[str] | None = None,
    scope: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run the agent on one task and return {run_id, steps, answer[, error]}.

    The keyword-only options are used by "Ask the agent" (ai_learning_11dec/ask.py):
        history        earlier chat turns [{"role": "user"|"assistant", "content": ...}]
        allowed_tools  tool names the model may see and call (None = all)
        scope          ids the tools may be called with (None = any)
    An assessment passes none of them, so it works exactly as before.
    """
    run_id = str(uuid.uuid4())  # groups all steps of this run in agent_logs
    console.print_run_header(task, run_id)
    mode = "ask" if allowed_tools is not None else "assess"

    # ONE MCP session for the whole run: the server starts once, stops at the end
    async with Client(SERVER, init_timeout=CONNECT_TIMEOUT_S, timeout=CONNECT_TIMEOUT_S) as mcp:
        # 1. LIST the server's tools, 2. CONVERT them for the LLM
        mcp_tools = await mcp.list_tools()
        if allowed_tools is not None:  # the model never even sees the other tools
            mcp_tools = [t for t in mcp_tools if t.name in allowed_tools]
        llm_tools = [mcp_tool_to_llm_tool(t) for t in mcp_tools]
        print(f"MCP server: {SERVER_LABEL}", flush=True)
        print(f"MCP tools: {', '.join(t.name for t in mcp_tools)}", flush=True)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *(history or []),  # earlier questions and answers (text only)
            {"role": "user", "content": task},
        ]

        for step in range(1, max_steps + 1):
            model_start = time.perf_counter()
            response = llm.chat.completions.create(
                model=MODEL,
                messages=messages,
                tools=llm_tools,  # <- from the MCP server, not registry.py
                temperature=0,
            )
            model_ms = ms_since(model_start)
            msg = response.choices[0].message
            tokens = response.usage.total_tokens if response.usage else None
            console.print_step(step, max_steps, tokens, model_ms)

            # No tool requested -> this is the final answer
            if not msg.tool_calls:
                answer = (msg.content or "").strip()
                console.print_final_answer(answer)
                log_step(
                    run_id=run_id,
                    application_id=application_id,
                    step=step,
                    tool_name="final_answer",
                    input_data={"task": task, "via": "mcp", "mode": mode},
                    output_data={"answer": answer},
                    tokens=tokens,
                    duration_ms=model_ms,
                )
                return {"run_id": run_id, "steps": step, "answer": answer}

            # Keep the model's tool request in the history (its working memory)
            messages.append(msg.model_dump(exclude_none=True))

            for i, call in enumerate(msg.tool_calls):
                name, arguments = call.function.name, call.function.arguments
                console.print_tool_call(name, arguments)

                # 3. ROUTE the call through MCP (was: run_tool(name, arguments))
                tool_start = time.perf_counter()
                blocked = guard_call(name, arguments, allowed_tools, scope)
                result = blocked or await call_mcp_tool(mcp, name, arguments)
                tool_ms = ms_since(tool_start)
                console.print_tool_result(result, tool_ms)

                is_first = i == 0  # tokens belong to the model call: log them once
                log_step(
                    run_id=run_id,
                    application_id=application_id,
                    step=step,
                    tool_name=name,
                    input_data=parse_arguments(arguments),
                    output_data=result,
                    tokens=tokens if is_first else None,
                    duration_ms=(model_ms if is_first else 0) + tool_ms,
                )

                # Errors go back as a normal tool result so the model can recover
                messages.append(
                    {"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)}
                )

    # Hit the step cap without a final answer -- stop instead of looping forever
    error = f"No final answer after {max_steps} steps."
    console.print_warning(f"Stopped: {error}")
    log_step(
        run_id=run_id,
        application_id=application_id,
        step=max_steps,
        tool_name="step_limit_reached",
        input_data={"task": task, "via": "mcp", "mode": mode},
        output_data={"error": error},
        tokens=None,
        duration_ms=0,
    )
    return {"run_id": run_id, "steps": max_steps, "answer": None, "error": error}


if __name__ == "__main__":
    asyncio.run(
        run_agent("Assess application 207 and draft a credit memo.", application_id=207)
    )
