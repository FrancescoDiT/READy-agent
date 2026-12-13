"""The searchable index of a book, built with the chunker and the retriever the settings name."""

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ready_agent.rag.contracts import Chunk, RetrieverStrategy
from ready_agent.rag.registry import get_chunker, get_retriever, uses_embedder
from ready_agent.rag.retrieval import Embedder
from ready_agent.text.book import Book, Sentence


def book_documents(book: Book) -> list[dict[str, Any]]:
    """The book's documents in rag_tool's dict shape (doc_id, tags, text), each with its title and
    its sentences in reading order."""
    sentences: dict[str, list[Sentence]] = {document.doc_id: [] for document in book.documents}
    for sentence in book.sentences:
        sentences[sentence.doc_id].append(sentence)
    return [
        {
            "doc_id": document.doc_id,
            "tags": [],
            "text": document.markdown,
            "title": document.title,
            "sentences": sentences[document.doc_id],
        }
        for document in book.documents
    ]


@dataclass(frozen=True, slots=True)
class BookIndex:
    """One book made searchable. Never changed once built, so a search can run in a thread while
    the next book is being indexed."""

    sentence_count: int
    chunks: tuple[Chunk, ...]
    retriever: RetrieverStrategy
    top_k: int

    def search(self, query: str) -> list[Chunk]:
        """The top_k chunks for `query`, best first. Blocking: it may embed the query."""
        return self.retriever.retrieve(query, top_k=self.top_k)


class Indexer:
    """Builds BookIndexes. The embedder is made by `embedder_factory` when a retriever first needs
    it, once, and every later book shares it: loading an embedding model takes seconds."""

    def __init__(self, *, chunker: str, retriever: str, embedder_factory: Callable[[], Embedder], top_k: int) -> None:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        get_chunker(chunker)  # an unknown name fails now, when READy is wired, not at the first book
        self._chunker = chunker
        self._retriever = retriever
        self._dense = uses_embedder(retriever)
        self._embedder_factory = embedder_factory
        self._embedder: Embedder | None = None
        self._lock = threading.Lock()
        self._model_used = False
        self._top_k = top_k

    @property
    def loads_model(self) -> bool:
        """Whether indexing will use the embedding model for the first time (and may wait for it
        to load, or download)."""
        return self._dense and not self._model_used

    def chunk(self, book: Book) -> list[Chunk]:
        """The chunks of `book`. CPU work: call it in a thread for a long book."""
        return get_chunker(self._chunker).chunk(book_documents(book))

    def build(self, book: Book, chunks: list[Chunk], *, cancelled: threading.Event | None = None) -> BookIndex:
        """The index of `book` over `chunks`. Blocking: a dense retriever embeds every chunk, which
        takes minutes for a long book; setting `cancelled` stops it soon, with IndexingAbandoned."""
        retriever = get_retriever(self._retriever, chunks, self._get_embedder, cancelled=cancelled)
        if self._dense and chunks:
            self._model_used = True
        return BookIndex(sentence_count=len(book), chunks=tuple(chunks), retriever=retriever, top_k=self._top_k)

    def _get_embedder(self) -> Embedder:
        with self._lock:  # two books indexed at once still share one embedder
            if self._embedder is None:
                self._embedder = self._embedder_factory()
            return self._embedder
