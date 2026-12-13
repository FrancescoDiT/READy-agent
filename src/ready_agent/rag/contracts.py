# Copied from rag_tool (NCA-RAG-for-SWE-Agent): Chunk and ChunkingStrategy from src/chunking.py,
# RetrieverStrategy from src/retrieval.py. Same names, fields and abstract methods; only the type
# hints are modernised and the docstrings shortened. SentenceSpanChunk is READy's own.
"""The base contracts of chunking and retrieval."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Chunk:
    """Represents a discrete semantic chunk of a document."""

    chunk_id: str
    doc_id: str
    tags: list[str]
    text: str
    title: str = ""
    kind: str = "section"
    keys: list[str] = field(default_factory=list)


class ChunkingStrategy(ABC):
    """Abstract base class defining the contract for document chunking strategies."""

    def __init__(self, documents: list[dict[str, Any]] | None = None) -> None:
        """`documents`: optional documents to chunk later."""
        self.documents = documents

    @abstractmethod
    def chunk(self, documents: list[dict[str, Any]] | dict[str, Any]) -> list[Chunk]:
        """Split one document dict, or a list of them, into a flat list of chunks."""


class RetrieverStrategy(ABC):
    """Abstract base class for chunk retrieval strategies."""

    def __init__(self, chunks: list[Chunk]) -> None:
        """`chunks`: the corpus to index and search."""
        self.chunks = chunks

    @staticmethod
    @abstractmethod
    def _tokenize(text: str) -> list[str]:
        """The normalised word tokens of `text`."""

    @abstractmethod
    def _fit(self) -> Any:
        """Build and cache the index structures (vocabulary, frequencies, vectors)."""

    @abstractmethod
    def retrieve(self, query: str, top_k: int = 3) -> list[Chunk]:
        """The `top_k` chunks most relevant to `query`, best first."""


@dataclass
class SentenceSpanChunk(Chunk):
    """A chunk cut from the book's sentences: first_sentence..last_sentence (book indexes, both
    included) map a retrieved chunk back to what READy reads aloud."""

    first_sentence: int = field(kw_only=True)
    last_sentence: int = field(kw_only=True)

    def __post_init__(self) -> None:
        if not 0 <= self.first_sentence <= self.last_sentence:
            raise ValueError(f"chunk {self.chunk_id}: bad sentence span {self.first_sentence}..{self.last_sentence}")
