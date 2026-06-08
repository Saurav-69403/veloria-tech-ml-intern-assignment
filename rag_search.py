"""
rag_search.py
-------------
Task 3 (Bonus) - Semantic Search Using Vector Embeddings
Veloria Tech ML Internship Assignment

What this does:
  1. Reads match_data.csv and converts each match into a text sentence
  2. Converts each sentence into a vector (embedding) using sentence-transformers
  3. Stores all vectors in memory
  4. Lets user type a query — finds the 3 most similar matches

Libraries : sentence-transformers, numpy
Install   : pip install sentence-transformers numpy
"""

import pandas as pd
import numpy as np

# ── Check if sentence-transformers is installed ───────────────────────────────
try:
    from sentence_transformers import SentenceTransformer
    USE_MODEL = True
except ImportError:
    print("[WARN] sentence-transformers not installed.")
    print("[INFO] Falling back to simple keyword search (same concept, no GPU needed).")
    USE_MODEL = False


# ── Step 1 — Load match data ──────────────────────────────────────────────────

print("=" * 60)
print("  Veloria Tech — Task 3: Semantic Match Search (RAG)")
print("=" * 60)

df = pd.read_csv("match_data.csv")
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n[INFO] Loaded {len(df)} matches")


# ── Step 2 — Convert each match to a text sentence ────────────────────────────

def match_to_sentence(row):
    """Turn one match row into a readable English sentence."""
    return (
        f"{row['team1']} vs {row['team2']} at {row['venue']} "
        f"on {row['match_date']}. {row['result']}. "
        f"Top scorer: {row['top_scorer']} with {row['top_score']} runs."
    )

sentences = [match_to_sentence(row) for _, row in df.iterrows()]

print("\n[INFO] Sample sentences created from match data:")
for s in sentences[:3]:
    print(f"  → {s}")


# ── Step 3 — Generate embeddings ──────────────────────────────────────────────

if USE_MODEL:
    print("\n[INFO] Loading sentence-transformers model ...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences)
    print(f"[INFO] Generated {len(embeddings)} embeddings (shape: {embeddings.shape})")
else:
    # Fallback: simple TF-style keyword vectors using numpy
    # This demonstrates the SAME concept — represent text as numbers
    def simple_embed(text, vocab):
        vec = np.zeros(len(vocab))
        words = text.lower().split()
        for i, word in enumerate(vocab):
            vec[i] = words.count(word)
        return vec

    # Build vocabulary from all sentences
    all_words = " ".join(sentences).lower().split()
    vocab = list(set(all_words))

    embeddings = np.array([simple_embed(s, vocab) for s in sentences])
    print(f"[INFO] Generated keyword embeddings (shape: {embeddings.shape})")


# ── Step 4 — Cosine similarity search function ────────────────────────────────

def cosine_similarity(vec_a, vec_b):
    """Measure how similar two vectors are (1 = identical, 0 = unrelated)."""
    dot   = np.dot(vec_a, vec_b)
    norm  = np.linalg.norm(vec_a) * np.linalg.norm(vec_b)
    return dot / norm if norm != 0 else 0.0


def semantic_search(query, top_k=3):
    """Find the top_k most relevant matches for a user query."""

    if USE_MODEL:
        query_vec = model.encode([query])[0]
    else:
        query_vec = simple_embed(query, vocab)

    # Calculate similarity of query with every match sentence
    scores = [cosine_similarity(query_vec, emb) for emb in embeddings]

    # Sort by score — highest first
    ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

    print(f"\n{'─'*60}")
    print(f"  Query : \"{query}\"")
    print(f"  Top {top_k} most relevant matches:")
    print(f"{'─'*60}")

    for rank, (idx, score) in enumerate(ranked[:top_k], start=1):
        print(f"\n  #{rank}  (similarity: {score:.3f})")
        print(f"  {sentences[idx]}")

    print(f"{'─'*60}")


# ── Step 5 — Run example searches ─────────────────────────────────────────────

print("\n[INFO] Running example semantic searches ...\n")

semantic_search("Show me matches where Australia won")
semantic_search("matches played in Ahmedabad")
semantic_search("Virat Kohli top scorer")


# ── Step 6 — Interactive mode ─────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  INTERACTIVE SEARCH — type your query below")
print("  (type 'exit' to quit)")
print("=" * 60)

while True:
    try:
        query = input("\nYour query: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n[INFO] Exiting.")
        break

    if query.lower() in ("exit", "quit", "q", ""):
        print("[INFO] Goodbye!")
        break

    semantic_search(query)
