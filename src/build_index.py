"""
Builds a persistent Chroma vector index from the parsed, chunked log data.

Usage:
    python src/build_index.py --log data/sample_system.log --backend sentence-transformers
    python src/build_index.py --log data/sample_system.log --backend tfidf   # offline
"""
import argparse
from pathlib import Path

import chromadb

from log_parser import parse_log_file
from chunker import chunk_by_session
from embeddings import get_embedder, TfidfEmbedder

PERSIST_DIR = Path(__file__).resolve().parent.parent / "chroma_store"
COLLECTION_NAME = "log_sessions"


def build_index(log_path: Path, backend: str = "sentence-transformers"):
    events = parse_log_file(log_path)
    chunks = chunk_by_session(events)
    print(f"Parsed {len(events)} events into {len(chunks)} session chunks")

    embedder = get_embedder(backend)
    texts = [c.text for c in chunks]

    if isinstance(embedder, TfidfEmbedder):
        embedder.fit(texts)

    vectors = embedder.embed(texts)

    client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    # Fresh collection each build so re-running doesn't duplicate/stale data.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, metadata={"backend": backend})

    collection.add(
        ids=[c.session_id for c in chunks],
        embeddings=vectors,
        documents=texts,
        metadatas=[
            {
                "device": c.device,
                "node": c.node,
                "start_time": c.start_time,
                "end_time": c.end_time,
                "outcome": c.outcome,
                "event_count": c.event_count,
            }
            for c in chunks
        ],
    )
    print(f"Indexed {len(chunks)} session chunks into '{COLLECTION_NAME}' "
          f"(backend={backend}) at {PERSIST_DIR}")
    return collection


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path(__file__).resolve().parent.parent / "data" / "sample_system.log")
    parser.add_argument("--backend", choices=["sentence-transformers", "tfidf"], default="sentence-transformers")
    args = parser.parse_args()
    build_index(args.log, backend=args.backend)
