"""Day 3 – RAG ingest.

Read the policy files, split them into chunks of about 500 tokens (with
overlap), embed each chunk with Gemini, and store them in the pgvector
table `policy_chunks` (see schema.sql).

Run:  uv run python src/ai_learning_9dec/ingest.py
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from ai_learning_8dec.db import connect

load_dotenv()

# The policies/ folder sits next to this file, so this works from any folder.
POLICIES_DIR = Path(__file__).parent / "policies"

# Chunk size settings
MAX_TOKENS = 500       # target size of one chunk
OVERLAP_TOKENS = 50    # tokens repeated between two chunks so no idea is cut in half
WORDS_PER_TOKEN = 0.75 # rough rule for English: 1 token is about 0.75 words

# Embedding settings
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768        # must match vector(768) in schema.sql

client = OpenAI(
    api_key=os.getenv("GEMINI_API_KEY"),
    base_url=os.getenv("GEMINI_BASE_URL"),
)


# ------------------------------------------------------------
# Step 1: Read the policy files
# ------------------------------------------------------------
def load_policies() -> list[dict]:
    """Return one dict per .md file: {"source": file name, "text": full text}."""
    policies = []
    for path in sorted(POLICIES_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        policies.append({"source": path.name, "text": text})
    return policies


# ------------------------------------------------------------
# Step 2: Split into chunks of about 500 tokens with overlap
# ------------------------------------------------------------
def count_tokens(text: str) -> int:
    """Rough token count (good enough for sizing chunks)."""
    return round(len(text.split()) / WORDS_PER_TOKEN)


def split_into_sections(text: str) -> list[tuple[str, str]]:
    """Split a policy into (heading, body) pairs, one per '## ' section.

    The text before the first '## ' (title and disclaimer) is skipped.
    """
    sections = []
    heading = None
    lines = []

    for line in text.splitlines():
        if line.startswith("## "):
            if heading and "\n".join(lines).strip():
                sections.append((heading, "\n".join(lines).strip()))
            heading = line[3:].strip()  # "## 1.1 Minimum credit score" -> "1.1 Minimum credit score"
            lines = []
        else:
            lines.append(line)

    if heading and "\n".join(lines).strip():
        sections.append((heading, "\n".join(lines).strip()))
    return sections


def split_with_overlap(text: str) -> list[str]:
    """Cut text into windows of ~MAX_TOKENS, each sharing ~OVERLAP_TOKENS with the previous one."""
    words = text.split()
    max_words = int(MAX_TOKENS * WORDS_PER_TOKEN)
    overlap_words = int(OVERLAP_TOKENS * WORDS_PER_TOKEN)
    step = max_words - overlap_words

    pieces = []
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return pieces


def chunk_policy(policy: dict) -> list[dict]:
    """Turn one policy into chunks that match the policy_chunks table.

    Each '## ' section becomes one chunk. A section longer than MAX_TOKENS
    is cut into overlapping pieces that all keep the same heading.
    """
    chunks = []
    for heading, body in split_into_sections(policy["text"]):
        if count_tokens(body) <= MAX_TOKENS:
            pieces = [body]  # keep the original lines and bullets
        else:
            pieces = split_with_overlap(body)

        for piece in pieces:
            chunks.append({
                "source": policy["source"],
                "heading": heading,
                # Put the heading in the content so the embedding knows the topic.
                "content": f"{heading}\n{piece}",
                "chunk_index": len(chunks),
            })
    return chunks


# ------------------------------------------------------------
# Step 3: Embed the chunks
# ------------------------------------------------------------
def embed(texts: list[str]) -> list[list[float]]:
    """Return one 768-number embedding per text, in the same order."""
    response = client.embeddings.create(
        model=EMBED_MODEL,
        input=texts,
        dimensions=EMBED_DIM,
    )
    return [item.embedding for item in response.data]


# ------------------------------------------------------------
# Step 4: Store the chunks in Supabase (pgvector)
# ------------------------------------------------------------
def store_chunks(chunks: list[dict]) -> int:
    """Replace everything in policy_chunks with these chunks. Return the row count."""
    with connect() as conn:
        with conn.cursor() as cur:
            # Delete old rows first, so running the script again makes no duplicates.
            cur.execute("delete from policy_chunks")
            for chunk in chunks:
                cur.execute(
                    """
                    insert into policy_chunks (source, heading, content, embedding, chunk_index)
                    values (%s, %s, %s, %s::vector, %s)
                    """,
                    (
                        chunk["source"],
                        chunk["heading"],
                        chunk["content"],
                        str(chunk["embedding"]),  # "[0.1, -0.2, ...]" -> cast to vector by Postgres
                        chunk["chunk_index"],
                    ),
                )
            cur.execute("select count(*) from policy_chunks")
            count = cur.fetchone()[0]
        # Leaving the `with connect()` block commits the transaction.
    return count


def main() -> None:
    # Step 1
    policies = load_policies()
    print(f"Loaded {len(policies)} policy files")

    # Step 2
    all_chunks = []
    for policy in policies:
        chunks = chunk_policy(policy)
        print(f"  {policy['source']}: {count_tokens(policy['text'])} tokens -> {len(chunks)} chunks")
        all_chunks.extend(chunks)
    print(f"Total chunks: {len(all_chunks)}")

    # Step 3
    embeddings = embed([chunk["content"] for chunk in all_chunks])
    for chunk, embedding in zip(all_chunks, embeddings):
        chunk["embedding"] = embedding
    print(f"Embedded {len(embeddings)} chunks ({len(embeddings[0])} numbers each)")

    # Step 4
    count = store_chunks(all_chunks)
    print(f"Stored {count} rows in policy_chunks")


if __name__ == "__main__":
    main()
