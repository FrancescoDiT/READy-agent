"""RagToolWorker: the adapter between the bus and the book's retrieval index."""

import asyncio
import logging
import threading
from typing import Final

from base_agent.agent.messages import StateTransition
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
from ready_agent.rag.retrieval import IndexingAbandoned, raise_if_abandoned
from ready_agent.text.book import Book

# The state whose turn the ingestions belong to: once the machine leaves it (a Stop, a Quit, the
# turn's timeout), nobody waits for their index. StateTransition comes before the next state's
# on_enter, and the move into INGESTING comes from another state, so no ingestion is abandoned by its
# own turn's start.
INGESTING: Final = "INGESTING"

_log = logging.getLogger(__name__)


class NoBookIndexedError(RuntimeError):
    """A question came before any book was indexed."""


class RagToolWorker(ReactiveWorker):
    """Executes IngestCmd (index a book, replacing the previous one) and QueryRAGCmd (the chunks
    that best answer a question). Chunking, embedding and searching run in threads.
    QueryRAGCmd.last_sentence is not used: THINKING adds the passage being read itself.

    An ingestion is abandoned (its embedding stops at the next batch of chunks, and it installs no
    index and publishes nothing) when the machine leaves INGESTING, whose turn it belongs to, and
    when a newer IngestCmd arrives: only the latest book may be the one being read. It is abandoned
    too when the bus cancels its reaction at shutdown, and by stop(): the embedding of a long book
    takes minutes, and its thread would keep READy from exiting."""

    def __init__(self, indexer: Indexer) -> None:
        self._indexer = indexer
        self._index: BookIndex | None = None
        self._abandon: threading.Event | None = None  # set to stop the ingestion in progress

    @on(IngestCmd)
    async def _ingest(self, msg: IngestCmd, out: Outbox) -> None:
        if self._abandon is not None:
            self._abandon.set()  # only the latest book is indexed
        abandon = self._abandon = threading.Event()
        self._index = None  # the previous book is no longer the one being read
        try:
            index = await self._build(msg.book, abandon, out)
        except IndexingAbandoned:
            _log.debug("indexing abandoned: its turn is over")
            return
        finally:
            # also when the bus cancels this reaction: the thread, which a cancellation does not
            # stop, ends at its next batch instead of keeping the program from exiting
            abandon.set()
            if self._abandon is abandon:
                self._abandon = None
        self._index = index
        await out.publish(
            ChunksIndexed(sentence_count=index.sentence_count, chunk_count=len(index.chunks), request_id=msg.request_id)
        )

    async def _build(self, book: Book, abandon: threading.Event, out: Outbox) -> BookIndex:
        """The index of `book`, built in threads. IndexingAbandoned once `abandon` is set, which
        may happen whenever this coroutine waits."""
        chunks = await asyncio.to_thread(self._indexer.chunk, book)
        raise_if_abandoned(abandon)
        await out.publish(IngestProgress(message=f"Indexing {len(chunks)} chunks"))
        if chunks and self._indexer.loads_model:
            await out.publish(IngestProgress(message="Loading the embedding model"))
        index = await asyncio.to_thread(self._indexer.build, book, chunks, cancelled=abandon)
        raise_if_abandoned(abandon)
        return index

    @on(StateTransition)
    async def _moved(self, msg: StateTransition, out: Outbox) -> None:
        if msg.from_state == INGESTING and self._abandon is not None:
            self._abandon.set()  # an ingestion already finished has no event left to set

    @on(QueryRAGCmd)
    async def _query(self, msg: QueryRAGCmd, out: Outbox) -> None:
        index = self._index
        if index is None:
            raise NoBookIndexedError("there is no document to search yet: load one first.")
        chunks = await asyncio.to_thread(index.search, msg.text)
        _log.debug("retrieved %s", [chunk.chunk_id for chunk in chunks])
        await out.publish(ChunksRetrieved(top_k=tuple(map(_passage, chunks)), request_id=msg.request_id))

    async def stop(self) -> None:
        """Abandon an ingestion still at work: its thread must not outlive READy."""
        if self._abandon is not None:
            self._abandon.set()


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
