"""
Vector store.

A numpy-backed vector store that performs cosine similarity search
and persists to disk as .npy + a sidecar JSON metadata file. This is
intentionally simple and dependency-free so the whole engine runs
out of the box, but the interface (`add`, `search`, `save`, `load`)
mirrors what you'd get from Chroma, FAISS, Pinecone, or pgvector -
swapping in a real vector DB for production scale means implementing
this same interface against that backend, nothing else in the engine
needs to change.
"""

import json
import os
from dataclasses import asdict
from typing import Optional

import numpy as np

from .chunking import Chunk


class VectorStore:
    """In-memory cosine-similarity vector store with disk persistence."""

    def __init__(self, dim: int):
        self.dim = dim
        self._vectors: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        """Add chunks and their corresponding embedding vectors."""
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks and vectors must be the same length")
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of dim {self.dim}, got {vectors.shape[1]}")

        self._vectors = np.vstack([self._vectors, vectors]) if self._vectors.size else vectors
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 4,
               similarity_threshold: float = 0.0) -> list[tuple[Chunk, float]]:
        """
        Return the top_k (chunk, cosine_similarity) pairs for a query vector,
        filtering out anything below similarity_threshold.
        """
        if self._vectors.shape[0] == 0:
            return []

        # vectors are already L2-normalized at embed time, so a dot product
        # *is* the cosine similarity. We still guard against zero vectors.
        query_norm = np.linalg.norm(query_vector)
        if query_norm == 0:
            return []
        q = query_vector / query_norm

        scores = self._vectors @ q  # (N,) cosine similarities
        top_indices = np.argsort(-scores)[:top_k]

        results = []
        for idx in top_indices:
            score = float(scores[idx])
            if score >= similarity_threshold:
                results.append((self._chunks[idx], score))
        return results

    def __len__(self) -> int:
        return len(self._chunks)

    # --- Persistence ---

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        np.save(os.path.join(directory, "vectors.npy"), self._vectors)
        with open(os.path.join(directory, "chunks.json"), "w") as f:
            json.dump([asdict(c) for c in self._chunks], f)

    @classmethod
    def load(cls, directory: str, dim: int) -> "VectorStore":
        store = cls(dim=dim)
        vec_path = os.path.join(directory, "vectors.npy")
        chunk_path = os.path.join(directory, "chunks.json")
        if os.path.exists(vec_path) and os.path.exists(chunk_path):
            store._vectors = np.load(vec_path)
            with open(chunk_path) as f:
                raw = json.load(f)
            store._chunks = [Chunk(**c) for c in raw]
        return store
