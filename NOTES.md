# ai learning_7dec

1. **System prompts** set how the AI behaves (tone, role, length), and **temperature** sets how random it is: 0 for reliable answers, 1+ for creative ones.
2. **Tokens** are what you pay for. `response.usage` shows prompt, completion and total tokens, and the system prompt is counted on every request.
3. **Structured output** turns messy text (like a bank statement) into clean JSON that code can use, and **Pydantic** checks it matches the exact shape.
4. **Validation + retry** keeps bad data out: when the AI returns wrong data, send it the exact errors and it fixes itself instead of the program crashing.
5. **Tool calling** lets the AI ask our code to run a function (`calculate_emi`). We run it, send the result back, and the AI answers with exact numbers. This is the basis of AI agents.
