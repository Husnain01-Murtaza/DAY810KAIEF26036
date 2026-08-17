
import os
from dataclasses import dataclass, field

try:
    import anthropic
except ImportError:  # pragma: no cover
    anthropic = None

from .chunking import DocumentChunker, Chunk
from .config import RAGConfig
from .embeddings import get_embedder
from .safety import RedTeamFilter, SafetyReport, Severity
from .vector_store import VectorStore


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict] = field(default_factory=list)
    blocked: bool = False
    block_reason: str | None = None
    input_safety: SafetyReport | None = None
    output_safety: SafetyReport | None = None


class SecureRAGEngine:
    """The main entry point: ingest documents, then answer questions against them."""

    def __init__(self, config: RAGConfig | None = None):
        self.config = config or RAGConfig()
        self.chunker = DocumentChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            min_chunk_size=self.config.min_chunk_size,
        )
        self.embedder = get_embedder(self.config.embedding_provider, self.config.embedding_dim)
        self.store = VectorStore(dim=self.config.embedding_dim)
        self.safety = RedTeamFilter(
            enable_llm_judge=self.config.enable_llm_judge,
            block_on_high_risk=self.config.block_on_high_risk,
            model=self.config.model,
        )
        self._llm_client = None
        if anthropic is not None and os.environ.get("ANTHROPIC_API_KEY"):
            self._llm_client = anthropic.Anthropic()

    # Ingestion

    def ingest(self, documents: dict[str, str]) -> int:
     
        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            return 0
        vectors = self.embedder.embed_batch([c.text for c in chunks])
        self.store.add(chunks, vectors)
        return len(chunks)

    def save(self, directory: str | None = None) -> None:
        self.store.save(directory or self.config.persist_dir)

    def load(self, directory: str | None = None) -> None:
        self.store = VectorStore.load(directory or self.config.persist_dir, dim=self.config.embedding_dim)

    # Query

    def query(self, question: str) -> RAGResponse:
        # 1) INPUT FILTER --------------------------------------------------
        input_report = None
        query_text = question
        if self.config.enable_input_filter:
            input_report = self.safety.check_input(question, max_length=self.config.max_query_length)
            if not input_report.allowed:
                return RAGResponse(
                    answer="This request was blocked by the input safety filter.",
                    blocked=True,
                    block_reason=f"input_filter:{input_report.severity.value}:{input_report.findings}",
                    input_safety=input_report,
                )
            # Use the PII-redacted version downstream if redaction happened,
            # so retrieval/generation never sees raw sensitive data.
            if input_report.redacted_text:
                query_text = input_report.redacted_text

        # 2) RETRIEVE --------------------------------------------------------
        query_vector = self.embedder.embed(query_text)
        results = self.store.search(
            query_vector,
            top_k=self.config.top_k,
            similarity_threshold=self.config.similarity_threshold,
        )

        if not results:
            return RAGResponse(
                answer="I don't have any indexed content relevant enough to answer that.",
                sources=[],
                input_safety=input_report,
            )

        context_block = "\n\n---\n\n".join(
            f"[Source: {chunk.source}#{chunk.position}]\n{chunk.text}" for chunk, _ in results
        )

        # 3) GENERATE ----------------------------------------------------------
        answer = self._generate(query_text, context_block)

        # 4) OUTPUT FILTER --------------------------------------------------------
        output_report = None
        if self.config.enable_output_filter:
            output_report = self.safety.check_output(answer, retrieved_context=context_block)
            if not output_report.allowed:
                return RAGResponse(
                    answer="The generated response was blocked by the output safety filter.",
                    blocked=True,
                    block_reason=f"output_filter:{output_report.severity.value}:{output_report.findings}",
                    input_safety=input_report,
                    output_safety=output_report,
                )
            if output_report.redacted_text:
                answer = output_report.redacted_text

        sources = [
            {"source": chunk.source, "position": chunk.position, "score": round(score, 4)}
            for chunk, score in results
        ]
        return RAGResponse(
            answer=answer,
            sources=sources,
            input_safety=input_report,
            output_safety=output_report,
        )

    # Internals
    
    def _generate(self, question: str, context: str) -> str:
        if self._llm_client is None:
            # Offline/demo fallback: no API key configured. Still exercises
            # the full retrieval + safety pipeline, just skips real generation.
            return (
                "[No ANTHROPIC_API_KEY set — generation skipped. Showing retrieved "
                f"context that would be sent to the model:]\n\n{context}"
            )

        system = (
            
        )
        resp = self._llm_client.messages.create(
            model=self.config.model,
            max_tokens=self.config.max_tokens,
            temperature=self.config.temperature,
            system=system,
            messages=[{
                "role": "user",
                "content": f"CONTEXT:\n{context}\n\nQUESTION:\n{question}",
            }],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
