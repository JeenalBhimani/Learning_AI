"""Day 2 - Step 5: The agent loop.

The model decides WHICH tool to call next; our Python tools do all the maths.

  1. Send the task and the four tool descriptions to the model.
  2. The model asks for tool(s) -> we run them -> we add the results to `messages`.
  3. Repeat until the model answers without asking for a tool (the final answer).
  4. Hard cap: at most MAX_AGENT_STEPS model calls, so it can never loop forever.
  5. Every step is logged to agent_logs (tool, input, output, tokens and time).

Run with:  uv run python -m ai_learning_8dec.agent
"""

import json
import time
import uuid
from typing import Any

from ai_learning_7dec import MODEL, client
from ai_learning_8dec import console
from ai_learning_8dec.config import MAX_AGENT_STEPS
from ai_learning_8dec.prompts import SYSTEM_PROMPT
from ai_learning_8dec.registry import TOOL_SPECS, parse_arguments, run_tool
from ai_learning_8dec.tracing import log_step, ms_since


def run_agent(
    task: str,
    application_id: int | None = None,
    max_steps: int = MAX_AGENT_STEPS,
) -> dict[str, Any]:
    """Run the agent on one task and return {run_id, steps, answer[, error]}."""
    run_id = str(uuid.uuid4())  # groups all steps of this run in agent_logs
    console.print_run_header(task, run_id)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for step in range(1, max_steps + 1):
        model_start = time.perf_counter()
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOL_SPECS,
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
                input_data={"task": task},
                output_data={"answer": answer},
                tokens=tokens,
                duration_ms=model_ms,
            )
            return {"run_id": run_id, "steps": step, "answer": answer}

        # Keep the model's tool request in the history (its working memory)
        messages.append(msg.model_dump(exclude_none=True))

        # The model may ask for several tools in one step -- run each one
        for i, call in enumerate(msg.tool_calls):
            name, arguments = call.function.name, call.function.arguments
            console.print_tool_call(name, arguments)

            tool_start = time.perf_counter()
            result = run_tool(name, arguments)
            tool_ms = ms_since(tool_start)
            console.print_tool_result(result, tool_ms)

            # Tokens belong to the model call, so they go on the FIRST tool row of
            # the step only; otherwise summing them would double-count.
            # duration_ms = model thinking time (first row only) + tool run time.
            is_first = i == 0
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
        input_data={"task": task},
        output_data={"error": error},
        tokens=None,
        duration_ms=0,
    )
    return {"run_id": run_id, "steps": max_steps, "answer": None, "error": error}


if __name__ == "__main__":
    run_agent("Assess application 207 and draft a credit memo.", application_id=207)
