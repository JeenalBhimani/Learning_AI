"""Settings and limits for Day 2, in one place.

Change a number here and every file that uses it picks up the new value.
"""

import os

from dotenv import load_dotenv

load_dotenv()

# Database
DATABASE_URL: str | None = os.getenv("DATABASE_URL")

# Agent loop
MAX_AGENT_STEPS = 12  # hard cap on model calls per run, so the loop can never run forever

# Tool limits
MAX_TXN_MONTHS = 6  # the seed script creates exactly 6 months of data
DEFAULT_TXN_MONTHS = 3
MAX_TXN_ROWS = 50  # cap on rows returned, so the model is not flooded
MAX_SUMMARY_CHARS = 4000

# Allowed credit memo recommendations
RECOMMENDATIONS = ("approve", "reject", "review")

# Console output
PREVIEW_CHARS = 300  # how much of each tool result to print
