import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL"),
)
MODEL = os.getenv("GEMINI_MODEL")

QUESTION = "What is the moon?"

SYSTEM_PROMPTS = [
    None,  # baseline: no system prompt
    "You are a pirate. Talk like one.",
    "Reply in exactly one sentence.",
    "You are a teacher explaining to a 5-year-old.",
]


# Temperature experiment: a creative prompt so differences are easy to see
TEMP_SYSTEM = "Reply with only the answer, no explanation."
TEMP_QUESTION = "Suggest a name for a futuristic coffee shop."
TEMPERATURES = [0, 0.7, 1.5]
RUNS_PER_TEMP = 3


def ask(system_prompt, question, temperature=None):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})

    kwargs = {"model": MODEL, "messages": messages}
    if temperature is not None:
        kwargs["temperature"] = temperature

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content


def demo_system_prompts() -> None:
    for sp in SYSTEM_PROMPTS:
        print("=" * 60)
        print(f"SYSTEM: {sp or '(none)'}")
        print(f"USER:   {QUESTION}")
        print("-" * 60)
        print(ask(sp, QUESTION))
        print()


def demo_temperature() -> None:
    print("=" * 60)
    print(f"SYSTEM: {TEMP_SYSTEM}")
    print(f"USER:   {TEMP_QUESTION}")
    for temp in TEMPERATURES:
        print("-" * 60)
        print(f"TEMPERATURE = {temp}")
        for run in range(1, RUNS_PER_TEMP + 1):
            answer = ask(TEMP_SYSTEM, TEMP_QUESTION, temperature=temp)
            print(f"  run {run}: {answer.strip()}")
    print()


# Token usage experiment: a short question vs. one that asks for detail
USAGE_SYSTEM = "You are a helpful assistant."
USAGE_QUESTIONS = [
    "Hi",
    "Explain how the internet works in detail.",
]


def ask_with_usage(system_prompt, question):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": question})

    response = client.chat.completions.create(model=MODEL, messages=messages)
    return response.choices[0].message.content, response.usage


def demo_token_usage() -> None:
    for question in USAGE_QUESTIONS:
        answer, usage = ask_with_usage(USAGE_SYSTEM, question)
        print("=" * 60)
        print(f"SYSTEM: {USAGE_SYSTEM}")
        print(f"USER:   {question}")
        print("-" * 60)
        print(answer.strip())
        print("-" * 60)
        print(f"prompt_tokens:     {usage.prompt_tokens}   (what you sent)")
        print(f"completion_tokens: {usage.completion_tokens}   (what it replied)")
        print(f"total_tokens:      {usage.total_tokens}   (the sum)")
        print()


def main() -> None:
    # demo_system_prompts()  # done — uncomment to rerun
    # demo_temperature()     # done — uncomment to rerun
    demo_token_usage()