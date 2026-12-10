"""The tool registry: what the model sees, and how its requests are run safely.

Each Tool links four things together:
    name         -> what the model asks for
    description  -> when the model should use it
    args_model   -> Pydantic model that validates the arguments (schemas.py)
    func         -> the real Python function (tools.py)

The JSON schema the model reads is generated from args_model, so the rules
that are enforced and the rules that are described can never drift apart.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from pydantic import ValidationError

from ai_learning_8dec.schemas import (
    ApplicationIdArgs,
    DraftCreditMemoArgs,
    GetTransactionsArgs,
    SearchPolicyArgs,
    ToolArgs,
)
from ai_learning_8dec.tools import (
    compute_cashflow_metrics,
    get_application,
    get_transactions,
)
from ai_learning_9dec.hard_rules import check_hard_rules, guarded_draft_credit_memo
from ai_learning_9dec.retrieve import search_policy

# Schema keys some providers (e.g. Gemini) reject or do not need
_UNSUPPORTED_SCHEMA_KEYS = {"title", "default", "additionalProperties"}


def _clean_schema(node: Any) -> Any:
    """Make a Pydantic JSON schema simple enough for every provider.

    - drops keys listed in _UNSUPPORTED_SCHEMA_KEYS
    - turns Optional fields ({"anyOf": [X, {"type": "null"}]}) into just X
    """
    if isinstance(node, list):
        return [_clean_schema(item) for item in node]
    if not isinstance(node, dict):
        return node

    if "anyOf" in node:
        options = [opt for opt in node["anyOf"] if opt.get("type") != "null"]
        if len(options) == 1:
            merged = {**node, **options[0]}
            merged.pop("anyOf")
            node = merged

    return {k: _clean_schema(v) for k, v in node.items() if k not in _UNSUPPORTED_SCHEMA_KEYS}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[ToolArgs]
    func: Callable[..., dict[str, Any]]

    @cached_property
    def spec(self) -> dict[str, Any]:
        """The OpenAI-style tool definition the model reads."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": _clean_schema(self.args_model.model_json_schema()),
            },
        }


_TOOL_LIST = [
    Tool(
        name="get_application",
        description=(
            "Get the loan request (amount, tenure, rate and purpose) and basic "
            "applicant details (business, industry, years in business and credit "
            "score) for one application. Returns applicant_id, which other tools need."
        ),
        args_model=ApplicationIdArgs,
        func=get_application,
    ),
    Tool(
        name="get_transactions",
        description=(
            "Get recent raw bank transactions for an applicant (at most 50 rows). "
            "Use this only to look at specific examples; for totals and ratios, "
            "use compute_cashflow_metrics instead."
        ),
        args_model=GetTransactionsArgs,
        func=get_transactions,
    ),
    Tool(
        name="compute_cashflow_metrics",
        description=(
            "Compute all underwriting numbers for an application: average monthly "
            "inflow and outflow, surplus, income volatility, bounced payment count, "
            "existing EMI load, the new loan's EMI and the debt-service ratio (DSR). "
            "Always use these numbers; never calculate them yourself."
        ),
        args_model=ApplicationIdArgs,
        func=compute_cashflow_metrics,
    ),
    Tool(
        name="draft_credit_memo",
        description=(
            "Save a DRAFT credit memo with your recommendation. It does not approve "
            "or reject the loan; a human underwriter makes the final decision. Call "
            "this once, at the end, after you have the metrics. It is refused if your "
            "recommendation is looser than check_hard_rules allows."
        ),
        args_model=DraftCreditMemoArgs,
        # Day 3: the hard rules are re-checked in code before anything is saved
        func=guarded_draft_credit_memo,
    ),
    Tool(
        name="search_policy",
        description=(
            "Search the bank's written lending policies (eligibility, DSR thresholds, "
            "required documents, red flags, fair lending). Returns the top-k most "
            "relevant policy chunks, each with its source file and heading. Use it "
            "before deciding, and cite the source and heading in your memo."
        ),
        args_model=SearchPolicyArgs,
        func=search_policy,
    ),
    Tool(
        name="check_hard_rules",
        description=(
            "Run the bank's fixed numeric policy checks in code (credit score, years in "
            "business, loan amount, tenure, industry, DSR, surplus cover, bounces, income "
            "volatility, weak months, number of loans). Returns each rule's value, limit, "
            "result (meets/review/reject) and citation, plus hard_rule_outcome. These "
            "results are FINAL: do not re-judge them."
        ),
        args_model=ApplicationIdArgs,
        func=check_hard_rules,
    ),
]

TOOLS: dict[str, Tool] = {tool.name: tool for tool in _TOOL_LIST}
TOOL_SPECS: list[dict[str, Any]] = [tool.spec for tool in _TOOL_LIST]


def _format_validation_error(tool_name: str, exc: ValidationError) -> str:
    """Turn Pydantic's error list into one sentence the model can act on."""
    problems = []
    for err in exc.errors():
        field = ".".join(str(part) for part in err["loc"]) or "arguments"
        problems.append(f"{field}: {err['msg']}")
    return f"Invalid arguments for {tool_name}. " + "; ".join(problems) + "."


def run_tool(name: str, raw_arguments: str | None) -> dict[str, Any]:
    """Validate and run ONE tool call. Always returns a dict; never raises.

    Every problem comes back as {"error": "..."} so the model can read it,
    fix its input and try again.
    """
    tool = TOOLS.get(name)
    if tool is None:
        return {"error": f"Unknown tool: {name}. Available tools: {', '.join(TOOLS)}."}

    try:
        args = tool.args_model.model_validate_json(raw_arguments or "{}")
    except ValidationError as exc:
        return {"error": _format_validation_error(name, exc)}

    try:
        return tool.func(**args.model_dump())
    except Exception as exc:  # noqa: BLE001 -- DB down, bad data: tell the model, never crash
        return {"error": f"{name} failed: {type(exc).__name__}: {exc}"}


def parse_arguments(raw_arguments: str | None) -> dict[str, Any]:
    """Parse the model's arguments for logging; keep the raw text if it is not valid JSON."""
    try:
        parsed = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError:
        return {"raw": raw_arguments}
    return parsed if isinstance(parsed, dict) else {"raw": parsed}
