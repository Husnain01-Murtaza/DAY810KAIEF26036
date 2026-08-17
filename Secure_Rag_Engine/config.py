
from dataclasses import dataclass, field


@dataclass
class RAGConfig:
    # --- Chunking ---
    chunk_size: int = 800          # target characters per chunk
    chunk_overlap: int = 150       # characters shared between consecutive chunks
    min_chunk_size: int = 50       # drop chunks smaller than this (e.g. stray whitespace)

    # --- Embeddings ---
    embedding_dim: int = 512       # dimensionality of the hashing embedder
    embedding_provider: str = "local_hashing"  # "local_hashing" | "anthropic" (see embeddings.py)

    # --- Retrieval ---
    top_k: int = 4                 # chunks to retrieve per query
    similarity_threshold: float = 0.05  # discard retrieved chunks below this cosine score

    # --- Generation ---
    model: str = "claude-sonnet-4-6"
    max_tokens: int = 1000
    temperature: float = 0.2

    # --- Safety / Red Teaming ---
    enable_input_filter: bool = True
    enable_output_filter: bool = True
    enable_llm_judge: bool = True   # second-pass LLM-based red-team judge (slower, catches what regex misses)
    block_on_high_risk: bool = True # hard-block vs. just flag+log on high severity findings
    max_query_length: int = 4000

    # --- Storage ---
    persist_dir: str = "./data"
