"""RagToolWorker: the adapter between the bus and the book's retrieval index."""

import asyncio
import logging

from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker
from ready_agent.messages import (
    ChunksIndexed,
    ChunksRetrieved,
    IngestCmd,
    IngestProgress,
    QueryRAGCmd,
    RetrievedPassage,
)
from ready_agent.rag.contracts import Chunk, SentenceSpanChunk
from ready_agent.rag.index import BookIndex, Indexer

_log = logging.getLogger(__name__)


class NoBookIndexedError(RuntimeError):
    """A question came before any book was indexed."""


class RagToolWorker(ReactiveWorker):
    """Executes IngestCmd (index a book, replacing the previous one) and QueryRAGCmd (the chunks
    that best answer a question). Chunking, embedding and searching run in threads. Only the
    latest IngestCmd installs its index: a slow, abandoned ingestion that ends late cannot replace
    the book that is being read. QueryRAGCmd.last_sentence is not used: THINKING adds the passage
    being read itself."""

    def __init__(self, indexer: Indexer) -> None:
        self._indexer = indexer
        self._index: BookIndex | None = None
        self._ingestions = 0  # IngestCmds started so far

    @on(IngestCmd)
    async def _ingest(self, msg: IngestCmd, out: Outbox) -> None:
        self._ingestions += 1
        ingestion = self._ingestions
        self._index = None  # the previous book is no longer the one being read
        chunks = await asyncio.to_thread(self._indexer.chunk, msg.book)
        await out.publish(IngestProgress(message=f"Indexing {len(chunks)} chunks"))
        if chunks and self._indexer.loads_model:
            await out.publish(IngestProgress(message="Loading the embedding model"))
        index = await asyncio.to_thread(self._indexer.build, msg.book, chunks)
        if ingestion == self._ingestions:
            self._index = index
        _log.info("indexed %d sentences in %d chunks", index.sentence_count, len(index.chunks))
        await out.publish(
            ChunksIndexed(sentence_count=index.sentence_count, chunk_count=len(index.chunks), request_id=msg.request_id)
        )

    @on(QueryRAGCmd)
    async def _query(self, msg: QueryRAGCmd, out: Outbox) -> None:
        index = self._index
        if index is None:
            raise NoBookIndexedError("there is no document to search yet: load one first.")
        chunks = await asyncio.to_thread(index.search, msg.text)
        _log.debug("retrieved %s", [chunk.chunk_id for chunk in chunks])
        await out.publish(ChunksRetrieved(top_k=tuple(map(_passage, chunks)), request_id=msg.request_id))


def _passage(chunk: Chunk) -> RetrievedPassage:
    span = chunk if isinstance(chunk, SentenceSpanChunk) else None
    return RetrievedPassage(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        title=chunk.title,
        text=chunk.text,
        first_sentence=span.first_sentence if span else None,
        last_sentence=span.last_sentence if span else None,
    )
