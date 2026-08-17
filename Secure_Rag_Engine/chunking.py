

import re
import uuid
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Chunk:
    """A single retrievable unit of text plus its provenance."""
    id: str
    text: str
    source: str                 # e.g. filename or document title
    position: int                # index of this chunk within its source doc
    metadata: dict = field(default_factory=dict)


_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


class DocumentChunker:
    """Splits documents into overlapping, sentence-aware chunks."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 150,
                 min_chunk_size: int = 50):
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk_text(self, text: str, source: str = "unknown",
                    metadata: Optional[dict] = None) -> list[Chunk]:
        """Split a single document's text into a list of Chunk objects."""
        text = text.strip()
        if not text:
            return []

        sentences = _SENTENCE_BOUNDARY.split(text)
        chunks: list[Chunk] = []
        current = ""
        position = 0

        for sentence in sentences:
            # If adding this sentence would blow past the target size,
            # flush the current chunk first.
            if current and len(current) + len(sentence) + 1 > self.chunk_size:
                chunks.append(self._make_chunk(current, source, position, metadata))
                position += 1
                # start next chunk with the trailing overlap of the previous one
                current = current[-self.chunk_overlap:] + " " + sentence
            else:
                current = (current + " " + sentence).strip() if current else sentence

            # Handle single sentences longer than chunk_size by hard-splitting them
            while len(current) > self.chunk_size:
                chunks.append(self._make_chunk(current[:self.chunk_size], source, position, metadata))
                position += 1
                current = current[self.chunk_size - self.chunk_overlap:]

        if len(current.strip()) >= self.min_chunk_size:
            chunks.append(self._make_chunk(current, source, position, metadata))

        return chunks

    def chunk_documents(self, documents: dict[str, str]) -> list[Chunk]:
        """Chunk multiple documents at once. documents: {source_name: text}."""
        all_chunks: list[Chunk] = []
        for source, text in documents.items():
            all_chunks.extend(self.chunk_text(text, source=source))
        return all_chunks

    def _make_chunk(self, text: str, source: str, position: int,
                     metadata: Optional[dict]) -> Chunk:
        return Chunk(
            id=str(uuid.uuid4()),
            text=text.strip(),
            source=source,
            position=position,
            metadata=metadata or {},
        )
