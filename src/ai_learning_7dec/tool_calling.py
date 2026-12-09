"""Task: One tool (calculate_emi) + the full tool-calling round trip.

  1. You send the question + a list of tools
  2. The model replies: "please call calculate_emi(...)"
  3. YOU run the Python function
  4. You send the result back -> the model writes the final answer

Run with:  uv run python -m ai_learning_7dec.tool_calling
"""

import json

from pydantic import BaseModel, Field, ValidationError

from ai_learning_7dec import MODEL, client


# ---------------------------------------------------------------------------
# Step 1: The real Python function (the AI never runs this -- WE do)
# ---------------------------------------------------------------------------
def calculate_emi(principal: float, annual_rate: float, months: int) -> dict:
    """Monthly EMI using the standard reducing-balance formula."""
    if months <= 0:
        raise ValueError("months must be greater than 0")
    if principal <= 0:
        raise ValueError("principal must be greater than 0")
    if annual_rate < 0:
        raise ValueError("annual_rate cannot be negative")

    r = annual_rate / 12 / 100  # monthly interest rate
    if r == 0:
        emi = principal / months  # 0% interest: just split it evenly
    else:
        growth = (1 + r) ** months
        emi = principal * r * growth / (growth - 1)

    total = emi * months
    return {
        "emi": round(emi, 2),
        "total_payment": round(total, 2),
        "total_interest": round(total - principal, 2),
    }


# Pydantic checks the AI's arguments BEFORE we run anything
class EmiArgs(BaseModel):
    principal: float = Field(gt=0)
    annual_rate: float = Field(ge=0)
    months: int = Field(gt=0)


# ---------------------------------------------------------------------------
# Step 2: The tool description the AI reads (name, purpose, parameters)
# ---------------------------------------------------------------------------
EMI_TOOL = {
    "type": "function",
    "function": {
        "name": "calculate_emi",
        "description": (
            "Calculate the monthly EMI (equated monthly instalment) for a loan, "
            "plus total payment and total interest. Use this for ANY EMI or "
            "loan-repayment maths -- never calculate it yourself."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "principal": {
                    "type": "number",
                    "description": "Loan amount in rupees, e.g. 500000 for 5 lakh",
                },
                "annual_rate": {
                    "type": "number",
                    "description": "Yearly interest rate in percent, e.g. 9 for 9%",
                },
                "months": {
                    "type": "integer",
                    "description": "Loan tenure in months, e.g. 60 for 5 years",
                },
            },
            "required": ["principal", "annual_rate", "months"],
        },
    },
}

TOOLS = [EMI_TOOL]

# Maps the name the AI asks for -> the real Python function
AVAILABLE_FUNCTIONS = {"calculate_emi": calculate_emi}

SYSTEM = (
    "You are a helpful Indian loan assistant. Always use the calculate_emi tool "
    "for EMI numbers. Convert years to months and lakh/crore to rupees before "
    "calling it. Show amounts in rupees (₹) and keep answers short."
)


# ---------------------------------------------------------------------------
# Step 3: Run one tool call safely -> always returns a JSON string
# ---------------------------------------------------------------------------
def run_tool(name: str, raw_arguments: str) -> str:
    if name not in AVAILABLE_FUNCTIONS:
        return json.dumps({"error": f"Unknown tool: {name}"})
    try:
        args = EmiArgs.model_validate_json(raw_arguments)
        result = AVAILABLE_FUNCTIONS[name](**args.model_dump())
        return json.dumps(result)
    except ValidationError as e:
        # Don't crash -- tell the AI what was wrong so it can explain to the user
        problems = "; ".join(
            f"{'.'.join(map(str, err['loc']))}: {err['msg']}" for err in e.errors()
        )
        return json.dumps({"error": f"Invalid arguments: {problems}"})
    except ValueError as e:
        return json.dumps({"error": str(e)})


# ---------------------------------------------------------------------------
# Step 4: The full round trip
# ---------------------------------------------------------------------------
def chat(question: str, max_steps: int = 5) -> str:
    print(f"\nUSER: {question}")
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]

    for step in range(1, max_steps + 1):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            temperature=0,
        )
        msg = response.choices[0].message
        # Only print the message at this point.
        print(f"AI:   {msg}")

        # No tool requested -> this is the final answer
        if not msg.tool_calls:
            print(f"  [step {step}] model answered directly (no tool needed)"
                  if step == 1 else f"  [step {step}] model wrote the final answer")
            print(f"AI:   {msg.content.strip()}")
            return msg.content

        # The model asked for tool(s). Keep its message in the history
        # (model_dump keeps any extra fields Gemini needs, e.g. thought signatures)
        messages.append(msg.model_dump(exclude_none=True))

        for call in msg.tool_calls:
            name = call.function.name
            arguments = call.function.arguments
            print(f"  [step {step}] model asks -> {name}({arguments})")

            result = run_tool(name, arguments)
            print(f"  [step {step}] we ran it  -> {result}")

            # Send the result back, linked to the exact call via tool_call_id
            messages.append({
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            })

    raise RuntimeError(f"No final answer after {max_steps} steps -- giving up.")


# ---------------------------------------------------------------------------
# Demos
# ---------------------------------------------------------------------------
def demo_function_offline() -> None:
    """Check our maths without the AI (known answer: ~₹10,379 for 5L/9%/60m)."""
    print("=" * 70)
    print("DEMO 0: calculate_emi on its own (no AI)")
    print("=" * 70)
    print("5,00,000 at 9% for 60 months ->", calculate_emi(500000, 9, 60))
    print("1,20,000 at 0% for 12 months ->", calculate_emi(120000, 0, 12))

    # Safety net: what happens if the AI ever sends bad arguments
    print("\nrun_tool with months=0        ->",
          run_tool("calculate_emi", '{"principal": 300000, "annual_rate": 10, "months": 0}'))
    print("run_tool with missing field   ->",
          run_tool("calculate_emi", '{"principal": 300000}'))
    print("run_tool with unknown tool    ->",
          run_tool("get_weather", '{}'))


DEMO_QUESTIONS = [
    # 1. Normal round trip (model must convert lakh -> rupees, years -> months)
    "What is the EMI on a 5 lakh loan at 9% for 5 years?",
    # 2. No tool needed -- model should answer directly
    "What does EMI stand for? One sentence.",
    # 3. Two tool calls in one question
    "Compare EMI for 20 lakh at 8.5% for 20 years vs 15 years. Which saves more interest?",
    # 4. Bad input -- our validation rejects it, model explains the problem
    "What's the EMI on 3 lakh at 10% for 0 months?",
]


def main() -> None:
    # demo_function_offline()
    for i, question in enumerate(DEMO_QUESTIONS, start=1):
        print("\n" + "=" * 70)
        print(f"DEMO {i}")
        print("=" * 70)
        try:
            chat(question)
        except Exception as e:  # never crash the whole demo
            print(f"⚠️  {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
