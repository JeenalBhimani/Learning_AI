# ai learning_7dec

1. **System prompts** set how the AI behaves (tone, role, length), and **temperature** sets how random it is: 0 for reliable answers, 1+ for creative ones.
2. **Tokens** are what you pay for. `response.usage` shows prompt, completion and total tokens, and the system prompt is counted on every request.
3. **Structured output** turns messy text (like a bank statement) into clean JSON that code can use, and **Pydantic** checks it matches the exact shape.
4. **Validation + retry** keeps bad data out: when the AI returns wrong data, send it the exact errors and it fixes itself instead of the program crashing.
5. **Tool calling** lets the AI ask our code to run a function (`calculate_emi`). We run it, send the result back, and the AI answers with exact numbers. This is the basis of AI agents.

# ai learning_8dec (Day 2: agent loop on Supabase)

1. **An agent is a loop**: send the task and tool list to the model, run the tools it asks for, add the results to `messages`, and repeat until it answers without asking for a tool. The model decides *what* to do next; our Python code does all the maths.
2. **Never let a tool crash the agent**: `run_tool` checks the input with Pydantic and turns every problem (unknown tool, bad input, database error) into `{"error": ...}`. The model reads the error, fixes its input and tries again.
3. **Always set a step limit** (`MAX_AGENT_STEPS`) so a confused model cannot loop forever and burn tokens.
4. **Log every step** to `agent_logs` (tool, input, output, tokens, time) grouped by `run_id`, so we can see later exactly why the agent made a decision. Logging must never stop the agent.
5. **Seed data with known-bad cases** (bounced EMIs, irregular income, high debt) lets us test the agent: application 207 has 2 bounces, so the agent should say "review", not "approve". Fixed random seeds make the data the same on every run.
6. **Reuse one database connection**: opening a new Supabase connection takes 200-500 ms, so one shared connection makes each step much faster.
