"""
The RAG query layer: embed the question, retrieve the most relevant log
session chunks, and ask an LLM to answer USING ONLY the retrieved context.

This is the core of what makes it "RAG" rather than just "an LLM that
knows about logs": the model never sees the full log file and is
explicitly instructed not to answer from general knowledge, so answers are
grounded in -- and traceable back to -- the actual retrieved sessions
instead of the model's own guesses.
"""
import argparse
import os
from pathlib import Path

import chromadb

from embeddings import get_embedder, TfidfEmbedder
from build_index import PERSIST_DIR, COLLECTION_NAME

SYSTEM_PROMPT = """You are a log analysis assistant. You answer questions about \
system test session logs using ONLY the retrieved log excerpts provided in the \
context below. Each excerpt is one full session's event history.

Rules:
- Base your answer strictly on the provided context. Do not invent session IDs, \
device names, or events that are not present in the context.
- If the context doesn't contain enough information to answer, say so explicitly \
rather than guessing.
- When you reference a session, cite its session ID so the answer is verifiable.
- Be concise and structured -- this is used by engineers who want a fast, \
trustworthy answer, not a long essay.
"""


def retrieve(question: str, backend: str, k: int = 5):
    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    collection = client.get_collection(COLLECTION_NAME)

    embedder = get_embedder(backend)
    if isinstance(embedder, TfidfEmbedder):
        # The vectorizer must be fit on the same vocabulary used at index time.
        # For the offline demo we refit on the stored documents; a production
        # setup would persist the fitted vectorizer instead.
        existing = collection.get(include=["documents"])
        embedder.fit(existing["documents"])

    query_vec = embedder.embed([question])[0]
    results = collection.query(query_embeddings=[query_vec], n_results=k)
    return results


def build_context(results) -> str:
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    ids = results["ids"][0]
    blocks = []
    for sid, doc, meta in zip(ids, docs, metas):
        blocks.append(f"[session {sid} | outcome={meta['outcome']} | device={meta['device']}]\n{doc}")
    return "\n\n---\n\n".join(blocks)


def answer_question(question: str, backend: str = "tfidf", k: int = 5, model: str = "claude-sonnet-4-6") -> str:
    results = retrieve(question, backend=backend, k=k)
    context = build_context(results)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        # No key configured -- return the retrieved context directly so the
        # retrieval half of the pipeline is still demonstrable end-to-end.
        return (
            "[No ANTHROPIC_API_KEY set -- showing retrieved context only, "
            "no LLM generation performed]\n\n" + context
        )

    import anthropic
    client = anthropic.Anthropic(api_key=api_key)
    msg = client.messages.create(
        model=model,
        max_tokens=600,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Context (retrieved log sessions):\n\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return msg.content[0].text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", type=str)
    parser.add_argument("--backend", choices=["sentence-transformers", "tfidf"], default="tfidf")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    print(answer_question(args.question, backend=args.backend, k=args.k))
