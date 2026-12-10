"""Day 3 – Tuning experiments: chunk size, k and query wording.

Everything runs IN MEMORY. The policy_chunks table is NOT changed, so the
agent keeps working while you experiment.

For each chunking strategy we:
  1. chunk the 5 policy files,
  2. embed the chunks (same model + 768 dims as ingest.py),
  3. ask the same test questions, each with a KNOWN correct section,
  4. measure how often the correct section is in the top-k ("hit rate").

Run:
    uv run python -m ai_learning_9dec.tuning
"""

import math
import time

from openai import RateLimitError

from ai_learning_9dec.ingest import (
    WORDS_PER_TOKEN,
    chunk_policy,
    count_tokens,
    embed,
    load_policies,
    split_into_sections,
)

# Question -> the policy heading that really answers it
QUESTIONS = [
    ("What is the minimum credit score?", "1.1 Minimum credit score"),
    ("How long must the business have been running?", "1.2 Years in business"),
    ("What is the smallest and largest loan we offer?", "1.3 Loan amount"),
    ("Which repayment periods are allowed?", "1.4 Loan tenure"),
    ("Is a restaurant eligible?", "1.5 Eligible industries"),
    ("What is the maximum DSR allowed?", "2.2 DSR including the new loan"),
    ("The business is already over-borrowed before this loan. What then?",
     "2.3 Existing DSR before the new loan"),
    ("Is the monthly surplus enough to cover the new EMI?", "2.4 Monthly surplus cover"),
    ("Which documents does the applicant need to submit?", "3.1 Documents for every application"),
    ("How many bounced EMIs are a red flag?", "4.1 Bounced EMIs"),
    ("Most of the income is deposited in cash. Is that a problem?", "4.4 Cash-heavy income"),
    ("Can we reject a loan because of the owner's religion?", "5.1 Decide only on financial facts"),
]

# Same meaning, different wording -> does the score / rank change?
WORDING_PAIRS = [
    ("What is the maximum DSR allowed?",
     "DSR including the new loan: what are the thresholds?",
     "2.2 DSR including the new loan"),
    ("Which documents does the applicant need to submit?",
     "documents required for every application",
     "3.1 Documents for every application"),
    ("Can we reject a loan because of the owner's religion?",
     "fair lending: what must not affect the decision",
     "5.1 Decide only on financial facts"),
]

K_VALUES = [1, 3, 5, 8]
BATCH = 50  # embed this many texts per API call


# ---------------------------------------------------------------------------
# Chunking strategies
# ---------------------------------------------------------------------------
def windows(words: list[str], max_tokens: int, overlap_tokens: int) -> list[str]:
    """Overlapping windows of about max_tokens (same idea as ingest.split_with_overlap)."""
    size = max(1, int(max_tokens * WORDS_PER_TOKEN))
    step = max(1, size - int(overlap_tokens * WORDS_PER_TOKEN))
    out = []
    for start in range(0, len(words), step):
        out.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return out


def by_section(max_tokens: int) -> list[dict]:
    """Split by '## ' heading first; cut a section only if it is bigger than max_tokens."""
    chunks = []
    for policy in load_policies():
        for heading, body in split_into_sections(policy["text"]):
            pieces = [body] if count_tokens(body) <= max_tokens else windows(
                body.split(), max_tokens, max_tokens // 10)
            for piece in pieces:
                chunks.append({"heading": heading, "content": f"{heading}\n{piece}"})
    return chunks


def fixed_size(max_tokens: int) -> list[dict]:
    """Ignore headings: cut each whole file into fixed-size windows.

    A chunk 'contains' every heading whose title text appears inside it.
    """
    chunks = []
    for policy in load_policies():
        headings = [h for h, _ in split_into_sections(policy["text"])]
        for piece in windows(policy["text"].split(), max_tokens, max_tokens // 10):
            found = [h for h in headings if h in piece]
            chunks.append({"heading": " | ".join(found) or "(no heading)", "content": piece})
    return chunks


STRATEGIES = {
    "A  by section, max 500 tok  (CURRENT)": lambda: [
        {"heading": c["heading"], "content": c["content"]}
        for p in load_policies() for c in chunk_policy(p)
    ],
    "B  by section, max 30 tok   (tiny)": lambda: by_section(30),
    "C  fixed size 60 tok, no headings": lambda: fixed_size(60),
    "D  fixed size 250 tok, no headings": lambda: fixed_size(250),
    "E  fixed size 1000 tok (= whole file)": lambda: fixed_size(1000),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def embed_all(texts: list[str]) -> list[list[float]]:
    """Embed in batches. Free tier = 100 texts per minute, so wait and retry on 429."""
    vectors = []
    for i in range(0, len(texts), BATCH):
        while True:
            try:
                vectors.extend(embed(texts[i:i + BATCH]))
                break
            except RateLimitError:
                print("      (free-tier limit hit, waiting 30 s...)")
                time.sleep(30)
    return vectors


def cosine(a: list[float], b: list[float]) -> float:
    """Same as 1 - (a <=> b) in pgvector."""
    dot = sum(x * y for x, y in zip(a, b))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


def rank_of(expected: str, q_vec: list[float], chunks: list[dict]) -> tuple[int | None, float]:
    """1-based rank of the first chunk that contains `expected`, and the top score."""
    scored = sorted(
        ((cosine(q_vec, c["embedding"]), c) for c in chunks), key=lambda x: x[0], reverse=True
    )
    for rank, (_, chunk) in enumerate(scored, start=1):
        if expected in chunk["heading"]:
            return rank, scored[0][0]
    return None, scored[0][0]


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    q_texts = [q for q, _ in QUESTIONS]
    q_vecs = dict(zip(q_texts, embed_all(q_texts)))

    print("\nEXPERIMENT 1 + 2: chunk size and k")
    print("hit@k = % of questions whose correct section is in the top k results")
    print("tokens@3 = average policy text sent to the model when k = 3\n")
    header = f"{'strategy':<40}{'chunks':>7}{'avg tok':>8}" + "".join(
        f"{'hit@' + str(k):>8}" for k in K_VALUES) + f"{'tokens@3':>10}"
    print(header)
    print("-" * len(header))

    current_chunks = None
    for name, make in STRATEGIES.items():
        chunks = make()
        for chunk, vec in zip(chunks, embed_all([c["content"] for c in chunks])):
            chunk["embedding"] = vec
        if current_chunks is None:
            current_chunks = chunks

        ranks = [rank_of(exp, q_vecs[q], chunks)[0] for q, exp in QUESTIONS]
        avg_tok = sum(count_tokens(c["content"]) for c in chunks) / len(chunks)
        hits = [
            100 * sum(1 for r in ranks if r is not None and r <= k) / len(ranks)
            for k in K_VALUES
        ]
        print(f"{name:<40}{len(chunks):>7}{avg_tok:>8.0f}"
              + "".join(f"{h:>7.0f}%" for h in hits)
              + f"{min(3, len(chunks)) * avg_tok:>10.0f}")

        if name.startswith("A"):
            misses = [(q, exp, r) for (q, exp), r in zip(QUESTIONS, ranks) if r != 1]
            for q, exp, r in misses:
                print(f"      not #1: '{q}' -> correct section at rank {r}")

    print("\nEXPERIMENT 3: query wording (current chunks)\n")
    pair_texts = [t for a, b, _ in WORDING_PAIRS for t in (a, b)]
    pair_vecs = dict(zip(pair_texts, embed_all(pair_texts)))
    for a, b, expected in WORDING_PAIRS:
        print(f"  correct section: {expected}")
        for text in (a, b):
            vec = pair_vecs[text]
            rank, _ = rank_of(expected, vec, current_chunks)
            score = max(cosine(vec, c["embedding"]) for c in current_chunks
                        if expected in c["heading"])
            print(f"    rank {rank}  score {score:.3f}  '{text}'")
