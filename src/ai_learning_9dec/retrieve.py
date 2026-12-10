"""Day 3 – RAG retrieval: search_policy(query).

ingest.py STORED the policy chunks. This file FINDS them:

  1. Embed the question with the SAME model as ingest.py (otherwise the
     numbers cannot be compared).
  2. Ask pgvector for the k chunks whose embeddings are closest to the question.
  3. Drop weak matches (below MIN_SIMILARITY). If nothing is left, say clearly
     "no policy found" instead of returning unrelated chunks (grounding, Layer 1).
  4. Return them with their source file and heading, so every rule can be cited.

Test by hand (no AI):
    uv run python -m ai_learning_9dec.retrieve
"""

from typing import Any

from ai_learning_8dec.db import get_conn
from ai_learning_9dec.ingest import embed  # same model + 768 dims as the stored chunks

DEFAULT_K = 3  # how many chunks to return by default
MAX_K = 8      # cap, so the model's prompt is not flooded with policy text

# Grounding cut-off: chunks less similar than this are NOT treated as an answer.
# Chosen from a test of 15 covered and 7 uncovered questions (see the manual
# test below): covered questions scored 0.649-0.812, uncovered ones 0.544-0.648.
# The ranges touch, so we lean SAFE: a missed match only sends the case to a
# human, but a false match lets the AI answer from an unrelated rule.
# Re-check this number whenever you add or change policy documents.
MIN_SIMILARITY = 0.65


def search_policy(query: str, k: int = DEFAULT_K) -> dict[str, Any]:
    """Return the top-k policy chunks most similar to `query`, with their sources."""
    # Step 1: question -> 768 numbers
    query_embedding = embed([query])[0]

    # Step 2: nearest chunks.
    # `<=>` is pgvector's COSINE DISTANCE: 0 = same meaning, 2 = opposite.
    # similarity = 1 - distance, so higher means a better match.
    with get_conn().cursor() as cur:
        cur.execute(
            """select source, heading, content,
                      1 - (embedding <=> %s::vector) as similarity
               from policy_chunks
               order by embedding <=> %s::vector
               limit %s""",
            (str(query_embedding), str(query_embedding), k),
        )
        rows = cur.fetchall()

    if not rows:
        return {"error": "No policy chunks found. Run ingest.py first."}

    # Step 3: keep only chunks that are close enough to count as an answer
    best = round(float(rows[0][3]), 3)  # rows are sorted, so the first is the best
    rows = [row for row in rows if row[3] >= MIN_SIMILARITY]
    if not rows:
        return {
            "query": query,
            "results": [],
            "no_policy_found": True,
            "best_similarity": best,
            "message": (
                "No lending policy covers this question. Do NOT answer it from "
                "general knowledge and do NOT cite any section for it. You may try "
                "once more with different wording; if there is still no match, say "
                "the policy does not cover it and a human underwriter must decide."
            ),
        }

    # Step 4: small, JSON-safe result with the source of every chunk
    return {
        "query": query,
        "no_policy_found": False,
        "results": [
            {
                "rank": rank,
                "source": source,
                "heading": heading,
                "similarity": round(float(similarity), 3),
                "content": content,
            }
            for rank, (source, heading, content, similarity) in enumerate(rows, start=1)
        ],
    }


# ---------------------------------------------------------------------------
# Manual test (no AI). Goes through run_tool() so validation is tested too.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    from ai_learning_8dec.registry import run_tool

    checks = [
        # COVERED by the policy -> expect results
        '{"query": "What is the minimum credit score?"}',
        '{"query": "How many bounced EMIs are a red flag?"}',
        # NOT covered by the policy -> expect NO POLICY FOUND
        '{"query": "What is the maximum loan for a business with GST arrears?"}',
        '{"query": "Can we lend to a crypto exchange?"}',
        '{"query": "What is the interest rate for gold loans?"}',
        # Validation errors
        # '{"query": ""}',             # error: validation (empty)
        # '{"query": "dsr", "k": 50}',  # error: validation (k too big)
    ]
    for arguments in checks:
        print(f"\n=== search_policy({arguments})")
        result = run_tool("search_policy", arguments)
        if "error" in result:
            print("ERROR:", result["error"])
            continue
        if result["no_policy_found"]:
            print(f"  NO POLICY FOUND (best similarity {result['best_similarity']} "
                  f"< {MIN_SIMILARITY})")
            continue
        for hit in result["results"]:
            preview = hit["content"].replace("\n", " ")[:90]
            print(f"  {hit['rank']}. [{hit['similarity']}] {hit['source']} – {hit['heading']}")
            print(f"     {preview}...")
