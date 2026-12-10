"""Pydantic models that validate the model's tool arguments.

Each model does two jobs:
  1. Validation: bad input is rejected with a clear message BEFORE any SQL runs.
  2. Documentation: registry.py turns these models into the JSON schema the
     model reads, so field rules and descriptions live in ONE place.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ai_learning_8dec.config import (
    DEFAULT_TXN_MONTHS,
    MAX_SUMMARY_CHARS,
    MAX_TXN_MONTHS,
)
from ai_learning_9dec.retrieve import DEFAULT_K, MAX_K


class ToolArgs(BaseModel):
    """Base for all tool arguments: unknown keys are rejected, text is trimmed."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# Used by get_application and compute_cashflow_metrics
class ApplicationIdArgs(ToolArgs):
    application_id: int = Field(ge=1, description="Loan application ID, e.g. 207.")


class GetTransactionsArgs(ToolArgs):
    applicant_id: int = Field(ge=1, description="Applicant ID (NOT the application ID).")
    months: int = Field(
        default=DEFAULT_TXN_MONTHS,
        ge=1,
        le=MAX_TXN_MONTHS,
        description=f"How many recent months to return, 1 to {MAX_TXN_MONTHS}. "
        f"Default {DEFAULT_TXN_MONTHS}.",
    )


class DraftCreditMemoArgs(ToolArgs):
    application_id: int = Field(ge=1, description="Loan application ID.")
    recommendation: Literal["approve", "reject", "review"] = Field(
        description="Your recommendation for the human underwriter."
    )
    summary: str = Field(
        min_length=1,
        max_length=MAX_SUMMARY_CHARS,
        description="Short memo: key numbers, risks and the reason for the recommendation.",
    )
    metrics: dict[str, Any] | None = Field(
        default=None,
        description="The key metrics you relied on, copied from compute_cashflow_metrics.",
    )

    @field_validator("recommendation", mode="before")
    @classmethod
    def lowercase_recommendation(cls, value: Any) -> Any:
        """Accept 'Approve' or ' REVIEW ' as well as 'approve'."""
        return value.strip().lower() if isinstance(value, str) else value


# Day 3: search_policy (see ai_learning_9dec/retrieve.py)
class SearchPolicyArgs(ToolArgs):
    query: str = Field(
        min_length=3,
        max_length=500,
        description="A plain-English question about lending policy, "
        "e.g. 'maximum DSR allowed' or 'how many bounced EMIs are a red flag'.",
    )
    k: int = Field(
        default=DEFAULT_K,
        ge=1,
        le=MAX_K,
        description=f"How many policy chunks to return, 1 to {MAX_K}. Default {DEFAULT_K}.",
    )
