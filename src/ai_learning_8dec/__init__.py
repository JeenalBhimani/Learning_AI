"""Day 2: An agent loop on Supabase for SME loan underwriting.

Package layout (one job per file):

    config.py    Settings and limits, read once from .env
    db.py        One shared database connection plus row helpers
    schemas.py   Pydantic models that validate every tool's arguments
    tools.py     The four lending tools (plain Python, no AI)
    registry.py  Tool specs for the model, and the safe run_tool() dispatcher
    prompts.py   The system prompt
    tracing.py   Writes one agent_logs row per step
    console.py   Terminal output formatting
    agent.py     The agent loop
    seed.py      Fills Supabase with fake data

Run:
    uv run python -m ai_learning_8dec.seed      # reset fake data
    uv run python -m ai_learning_8dec.tools     # test tools by hand (no AI)
    uv run python -m ai_learning_8dec.agent     # run the agent
"""
