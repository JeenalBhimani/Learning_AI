"""Day 4 – Task 1 check: talk to our MCP server the way a real app does.

It starts server.py as a CHILD PROCESS over stdio (exactly like Claude Desktop
will), then:
    1. lists the tools                      -> expect 6 names
    2. calls each read tool for app 207     -> expect real data
    3. sends bad input (application_id -1)  -> expect a validation error
    4. tries to save "approve" for 207      -> expect the safety lock to refuse
                                               (nothing is saved)

Run from the project folder:
    uv run python -m ai_learning_10dec.check_server
"""

import asyncio
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # .../AI LEARNING 7DEC

# The command an MCP app runs to start our server
server = StdioTransport(
    command="uv",
    args=["run", "python", "-m", "ai_learning_10dec.server"],
    cwd=str(PROJECT_ROOT),  # so .env and the packages are found
)


def show(title: str, value: object) -> None:
    text = str(value)
    print(f"\n--- {title}\n{text[:300]}{' ...' if len(text) > 300 else ''}")


async def main() -> None:
    async with Client(server) as client:
        # 1. Which tools does the server offer?
        tool_list = await client.list_tools()
        show(f"1. tools ({len(tool_list)})", [t.name for t in tool_list])

        # 2. Read tools with good input
        for name, args in [
            ("get_application", {"application_id": 207}),
            ("compute_cashflow_metrics", {"application_id": 207}),
            ("check_hard_rules", {"application_id": 207}),
            ("search_policy", {"query": "How many bounced EMIs are a red flag?", "k": 2}),
        ]:
            result = await client.call_tool(name, args)
            show(f"2. {name}({args})", result.data)

        # 3. Bad input -> FastMCP rejects it before our code runs
        try:
            await client.call_tool("get_application", {"application_id": -1})
            show("3. bad input", "NOT rejected  <-- problem!")
        except Exception as error:
            show("3. bad input rejected (good)", error)

        # 4. Safety lock through MCP: 207's hard rules say "reject"
        result = await client.call_tool(
            "draft_credit_memo",
            {"application_id": 207, "recommendation": "approve", "summary": "MCP guard test"},
        )
        show("4. approve for 207 (should be refused, nothing saved)", result.data)


if __name__ == "__main__":
    asyncio.run(main())
