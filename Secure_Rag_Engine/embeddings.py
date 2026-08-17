

import hashlib
import re
from abc import ABC, abstractmethod

import numpy as np

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class EmbeddingProvider(ABC):
    """Interface every embedding backend must implement."""

    dim: int

    @abstractmethod
    def embed(self, text: str) -> np.ndarray:
        """Return a unit-normalized embedding vector for a single text."""
        raise NotImplementedError

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Default batch implementation; override for providers with real batch APIs."""
        return np.vstack([self.embed(t) for t in texts])


class LocalHashingEmbedder(EmbeddingProvider):
  

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _tokens(self, text: str) -> list[str]:
        words = _TOKEN_RE.findall(text.lower())
        unigrams = words
        bigrams = [f"{a}_{b}" for a, b in zip(words, words[1:])]
        return unigrams + bigrams

    def _hash_index(self, token: str) -> int:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        return int.from_bytes(digest[:4], "little") % self.dim

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        tokens = self._tokens(text)
        if not tokens:
            return vec
        for token in tokens:
            idx = self._hash_index(token)
            # sign hashing reduces collision bias
            sign = 1.0 if (hash(token) % 2 == 0) else -1.0
            vec[idx] += sign

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec


class AnthropicJudgeEmbedder(EmbeddingProvider):
 

    def __init__(self, dim: int = 1024):
        self.dim = dim
        raise NotImplementedError(
            "Wire this up to your real embedding provider (e.g. Voyage AI's "
            "voyage-3 model, or OpenAI text-embedding-3-large) and set "
            "embedding_provider accordingly in RAGConfig."
        )

    def embed(self, text: str) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError


def get_embedder(provider: str, dim: int) -> EmbeddingProvider:
    """Factory: resolve a config string to an embedder instance."""
    if provider == "local_hashing":
        return LocalHashingEmbedder(dim=dim)
    if provider == "anthropic":
        return AnthropicJudgeEmbedder(dim=dim)
    raise ValueError(f"Unknown embedding_provider: {provider}")
