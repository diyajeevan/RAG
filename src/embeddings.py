"""
Pluggable embedding backends.

Two implementations are provided:

1. SentenceTransformerEmbedder (default / production) -- real dense vector
   embeddings via `all-MiniLM-L6-v2`. This is what you want for genuine
   semantic search (e.g. matching "device dropped connection" to a chunk
   that says "session crashed" without sharing exact words).

2. TfidfEmbedder (offline fallback) -- classic sparse vector retrieval,
   zero network dependency, zero model download. Useful for CI, offline
   dev, or restricted sandboxes. Retrieval quality is weaker on paraphrase
   queries since it matches on term overlap rather than meaning, but the
   interface is identical so swapping backends is a one-line change.

Both implement the same `.embed(texts: list[str]) -> list[list[float]]`
interface so `build_index.py` and `rag_query.py` don't need to know which
one is in use.
"""
from __future__ import annotations
from typing import Protocol


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


class SentenceTransformerEmbedder:
    """Production embedder. Requires `sentence-transformers` and a one-time
    model download (~90MB) from Hugging Face on first use -- needs a normal
    internet connection, not available in network-restricted sandboxes."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


class TfidfEmbedder:
    """Offline fallback embedder. No downloads, no network. Fit once on the
    corpus at index-build time; queries are transformed with the same
    fitted vocabulary."""

    def __init__(self, max_features: int = 2048):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(max_features=max_features, stop_words="english")
        self._fitted = False

    def fit(self, corpus: list[str]):
        self.vectorizer.fit(corpus)
        self._fitted = True

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not self._fitted:
            # Fit-on-first-call fallback if the caller forgot to fit explicitly.
            self.fit(texts)
        return self.vectorizer.transform(texts).toarray().tolist()


def get_embedder(backend: str = "sentence-transformers") -> Embedder:
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder()
    if backend == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unknown embedding backend: {backend}")
