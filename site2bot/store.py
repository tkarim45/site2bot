"""Embedding + vector store.

Uses sentence-transformers for embeddings and plain numpy for similarity
search. For a single website (hundreds to a few thousand chunks) numpy
cosine similarity is instant — no vector database required. The index is
persisted as .npz + .json, so loading it never touches pickle.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .chunker import Chunk

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_VECTORS_FILE = "vectors.npz"
_CHUNKS_FILE = "chunks.json"
_META_FILE = "meta.json"


class VectorStore:
    """Normalized-embedding store with cosine-similarity search."""

    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        self.chunks = chunks
        self.vectors = vectors  # shape (n_chunks, dim), L2-normalized

    # -- construction ------------------------------------------------------

    @classmethod
    def build(cls, chunks: list[Chunk], show_progress: bool = True) -> "VectorStore":
        model = _load_embedder()
        vectors = model.encode(
            [c.text for c in chunks],
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return cls(chunks, np.asarray(vectors, dtype=np.float32))

    # -- persistence (no pickle) -------------------------------------------

    def save(self, directory: Path, source_url: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(directory / _VECTORS_FILE, vectors=self.vectors)
        chunk_dicts = [{"text": c.text, "url": c.url, "title": c.title} for c in self.chunks]
        (directory / _CHUNKS_FILE).write_text(json.dumps(chunk_dicts, ensure_ascii=False))
        (directory / _META_FILE).write_text(
            json.dumps({"source_url": source_url, "n_chunks": len(self.chunks), "model": EMBED_MODEL})
        )

    @classmethod
    def load(cls, directory: Path) -> "VectorStore":
        vectors = np.load(directory / _VECTORS_FILE)["vectors"]
        chunk_dicts = json.loads((directory / _CHUNKS_FILE).read_text())
        chunks = [Chunk(**d) for d in chunk_dicts]
        return cls(chunks, vectors)

    @staticmethod
    def exists(directory: Path) -> bool:
        return (directory / _VECTORS_FILE).exists() and (directory / _CHUNKS_FILE).exists()

    # -- search --------------------------------------------------------------

    def search(self, query: str, k: int = 4) -> list[tuple[Chunk, float]]:
        """Return the top-k most similar chunks with their cosine scores."""
        model = _load_embedder()
        q = model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
        scores = self.vectors @ q
        top = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in top]


_embedder = None


def _load_embedder():
    """Lazy singleton — loading the model takes a few seconds."""
    global _embedder
    if _embedder is None:
        # Force the torch backend — avoids breakage when TF/Keras 3 happens
        # to be installed in the same environment.
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_TORCH", "1")
        from sentence_transformers import SentenceTransformer

        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder
