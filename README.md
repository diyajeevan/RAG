# RAG Log Intelligence Assistant

Ask natural-language questions about system test session logs and get answers
grounded in the actual retrieved log data — not the model's guesses.

```
ask> Which sessions failed due to a resource unavailable error?

[session 00040 | outcome=failure | device=DEV-0004]
Session 00040 crashed after a HANDOVER_RESP and AUTH_FAILURE, both
reporting "resource unavailable" at 11:41:48. The session did not
complete SESSION_END.
```

## Why this exists

Manually grepping through thousands of lines of test logs to answer a
question like *"which sessions crashed during handover?"* is slow and
error-prone. This project applies retrieval-augmented generation (RAG) to
that problem: log sessions are embedded into a vector store, the most
relevant sessions are retrieved for a given question, and an LLM answers
**using only that retrieved context** — so answers are traceable back to
real session IDs instead of being hallucinated.

This is a generalized, sanitized version of a log analysis approach I
originally built for telecom test logs — reworked here with synthetic data
and generic event types so it's shareable and dependency-free of any
proprietary log format.

## Architecture

```
raw log file
     |
     v
log_parser.py      -- regex-based parsing into structured LogEvent records
     |
     v
chunker.py          -- groups events into per-session chunks (see below)
     |
     v
embeddings.py        -- turns chunk text into vectors (pluggable backend)
     |
     v
build_index.py        -- stores vectors + metadata in a persistent Chroma DB
     |
     v
rag_query.py           -- embeds the question, retrieves top-k chunks,
     |                     builds a grounded prompt
     v
Claude API              -- generates the final answer from retrieved context
     |
     v
cli.py                    -- interactive question/answer loop
```

## Key design decisions

**Chunk per session, not by fixed size.** Naive RAG tutorials chunk text
every N characters. That's wrong for this data: a session's lifecycle
(register → connect → handover → end/crash) is the natural semantic unit,
and splitting it mid-session would return incomplete, confusing context.
Each chunk here is one full session's event history.

**Pluggable embedding backend.** `embeddings.py` defines an `Embedder`
interface with two implementations:
- `SentenceTransformerEmbedder` (default) — real dense embeddings via
  `all-MiniLM-L6-v2`, good semantic matching (e.g. "connection dropped"
  matches a chunk that says "SESSION_CRASH" even without shared words).
- `TfidfEmbedder` — a zero-dependency, offline fallback using classic
  sparse vectors. No model download, works anywhere. Weaker on paraphrased
  queries (matches on term overlap, not meaning) but useful for offline
  dev/CI. Swapping backends is a one-line change (`--backend` flag).

**Grounding, not just retrieval.** The system prompt explicitly instructs
the model to answer only from retrieved context and to say so if the
context is insufficient, and to cite session IDs — this is what turns
"an LLM that has seen some logs" into an auditable RAG system.

**Graceful parsing.** The parser never throws on a malformed line — it
skips it and logs a count, the same defensive pattern used in the
original telecom log tool this project is derived from.

## Setup

```bash
python -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your ANTHROPIC_API_KEY
```

## Usage

```bash
# 1. Generate synthetic sample data (or point --log at your own log file
#    in the same format — see log_parser.py for the expected line format)
python src/generate_synthetic_logs.py

# 2. Build the vector index
python src/build_index.py --backend sentence-transformers
#    (use --backend tfidf for a fully offline run with no model download)

# 3. Ask questions
python src/cli.py --backend sentence-transformers
```

Example questions to try:
- "Which sessions failed and why?"
- "Summarize everything that happened with device DEV-0004"
- "Were there any handover failures?"
- "How many sessions completed successfully?"

## Running tests

```bash
python -m pytest tests/ -v
```

Tests cover the parser and chunker (offline, no network/API required) —
6 tests, all passing.

## What I'd add with more time

- Persist the fitted TF-IDF vectorizer instead of refitting per query
- Reranking step (cross-encoder) after initial retrieval for better precision
- Swap Chroma for a production vector DB (Qdrant/pgvector) with metadata filtering
  (e.g. "only failed sessions in the last hour")
- Streaming responses in the CLI
- A minimal web UI (FastAPI + simple frontend) instead of CLI-only

## Tech stack

Python · ChromaDB · sentence-transformers · scikit-learn (offline fallback) ·
Anthropic Claude API · pytest
