"""
Secure RAG Engine
=================

A production-oriented Retrieval Augmented Generation system with a
built-in AI red-teaming safety layer on both the input (query) side
and the output (generation) side.

Core pieces:
    chunking.py      - splits raw documents into overlapping, retrieval-sized chunks
    embeddings.py     - pluggable embedding providers (local + API-based)
    vector_store.py    - cosine-similarity vector store (numpy-backed, swappable for Chroma/FAISS/Pinecone)
    safety.py          - AI red-teaming filters: prompt-injection, PII, jailbreaks, grounding, content policy
    rag_engine.py       - orchestrates ingest + query, wiring safety filters around retrieval and generation
"""

from .rag_engine import SecureRAGEngine
from .config import RAGConfig

__all__ = ["SecureRAGEngine", "RAGConfig"]
