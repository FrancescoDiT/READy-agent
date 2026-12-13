"""The Indexer component, and RagToolWorker on a real bus: IngestCmd and QueryRAGCmd in, their events out."""

import asyncio
import threading
import unittest
from unittest import mock

from base_agent.agent.messages import StateTransition
from base_agent.bus.bus_message import ErrorMessage
from base_agent.runtime import attach
from ready_agent.fsm.ingesting import IngestingState
from ready_agent.messages import (
    ChunksIndexed,
    ChunksRetrieved,
    IngestCmd,
    IngestProgress,
    QueryRAGCmd,
    RetrievedPassage,
)
from ready_agent.rag.contracts import Chunk
from ready_agent.rag.index import Indexer
from ready_agent.rag.retrieval import EMBED_BATCH, Embedder, IndexingAbandoned, Vectors
from ready_agent.text.book import Book, Document
from ready_agent.text.speech import build_book
from ready_agent.workers.react.rag import INGESTING, NoBookIndexedError, RagToolWorker, _passage
from tests.ready_agent.test_retrieval import HashingEmbedder
from tests.support import TIMEOUT, BusTestCase, until

GARDEN = build_book(
    [
        Document(
            "doc1", "Garden", "# Garden\n\nTomatoes need sun. Water them daily.\n\n## Pests\n\nSnails eat lettuce."
        ),
        Document("doc2", "Kitchen", "Bread needs flour and yeast."),
    ]
)
SPACE = build_book([Document("doc1", "Space", "# Space\n\nMars is red. Venus is hot.")])
# one chunk per section, in more than one batch
LONG_SLOW = build_book(
    [Document("doc1", "Long", "\n\n".join(f"# Part {n}\n\nA slow part {n}." for n in range(EMBED_BATCH + 8)))]
)


class CountingFactory:
    """An embedder factory that counts the embedders it makes."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.made = 0

    def __call__(self) -> Embedder:
        self.made += 1
        return self.embedder


def indexer(factory: CountingFactory, *, retriever: str = "hybrid_rrf", top_k: int = 2) -> Indexer:
    return Indexer(chunker="sentence_window", retriever=retriever, embedder_factory=factory, top_k=top_k)


class IndexerTests(unittest.TestCase):
    def test_a_book_is_chunked_and_searched_with_the_named_strategies(self) -> None:
        factory = CountingFactory()
        books = indexer(factory)
        self.assertTrue(books.loads_model)
        chunks = books.chunk(GARDEN)
        self.assertEqual([c.chunk_id for c in chunks], ["doc1:0", "doc1:1", "doc2:0"])
        index = books.build(GARDEN, chunks)
        self.assertEqual((index.sentence_count, len(index.chunks), index.top_k), (len(GARDEN), 3, 2))
        self.assertEqual(index.search("What do snails eat?")[0].chunk_id, "doc1:1")
        self.assertFalse(books.loads_model)
        books.build(SPACE, books.chunk(SPACE))
        self.assertEqual(factory.made, 1)  # every book shares the embedder

    def test_bm25_needs_no_embedding_model(self) -> None:
        factory = CountingFactory()
        books = indexer(factory, retriever="bm25")
        self.assertFalse(books.loads_model)
        books.build(GARDEN, books.chunk(GARDEN))
        self.assertEqual(factory.made, 0)

    def test_a_build_is_abandoned_once_cancelled_is_set(self) -> None:
        books = indexer(CountingFactory())
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(IndexingAbandoned):
            books.build(LONG_SLOW, books.chunk(LONG_SLOW), cancelled=cancelled)
        self.assertTrue(books.loads_model)  # nothing was embedded

    def test_unknown_strategies_and_a_bad_top_k_fail_when_wired(self) -> None:
        for kwargs in ({"chunker": "nope"}, {"retriever": "nope"}, {"top_k": 0}):
            settings = {"chunker": "sentence_window", "retriever": "bm25", "top_k": 4} | kwargs
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                Indexer(embedder_factory=CountingFactory(), **settings)  # ty: ignore[invalid-argument-type]

    def test_a_chunk_without_a_span_maps_to_a_passage_without_sentences(self) -> None:
        chunk = Chunk(chunk_id="x:0", doc_id="x", tags=[], text="Words.", title="T")
        self.assertEqual(_passage(chunk), RetrievedPassage(chunk_id="x:0", doc_id="x", title="T", text="Words."))


class GatedEmbedder(HashingEmbedder):
    """Holds the embedding of any text with "slow" in it until `gate` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.entered = threading.Event()
        self.gate = threading.Event()

    def embed(self, texts: list[str]) -> Vectors:
        if any("slow" in text for text in texts):
            self.entered.set()
            if not self.gate.wait(TIMEOUT):
                raise TimeoutError("the test never opened the gate")
        return super().embed(texts)


class FailingEmbedder(HashingEmbedder):
    """Fails on any text about Mars."""

    def embed(self, texts: list[str]) -> Vectors:
        if any("Mars" in text for text in texts):
            raise RuntimeError("model unavailable")
        return super().embed(texts)


class RagToolWorkerTests(BusTestCase):
    def start(self, embedder: Embedder | None = None, *, retriever: str = "hybrid_rrf") -> None:
        self.factory = CountingFactory(embedder)
        self.indexer = indexer(self.factory, retriever=retriever)
        attach(self.bus, RagToolWorker(self.indexer))
        self.run_bus()

    async def ingest(self, book: Book, request_id: str) -> None:
        await self.bus.publish(IngestCmd(book=book, request_id=request_id))
        await self.settle()

    async def query(self, text: str, request_id: str) -> None:
        await self.bus.publish(QueryRAGCmd(text=text, last_sentence=0, request_id=request_id))
        await self.settle()

    async def test_a_book_is_indexed_and_the_model_is_announced_on_first_use_only(self) -> None:
        self.start()
        await self.ingest(GARDEN, "r1")
        await self.ingest(SPACE, "r2")
        self.assertEqual(
            [m.message for m in self.of(IngestProgress)],
            ["Indexing 3 chunks", "Loading the embedding model", "Indexing 1 chunks"],
        )
        self.assertEqual(
            [(m.sentence_count, m.chunk_count, m.request_id) for m in self.of(ChunksIndexed)],
            [(len(GARDEN), 3, "r1"), (len(SPACE), 1, "r2")],
        )

    async def test_the_worker_leaves_the_story_of_the_run_to_the_run_log(self) -> None:
        self.start()
        with self.assertNoLogs("ready_agent.workers.react.rag", level="INFO"):  # RunLogWorker logs ChunksIndexed
            await self.ingest(GARDEN, "r1")
        self.assertEqual(len(self.of(ChunksIndexed)), 1)

    async def test_bm25_never_announces_a_model(self) -> None:
        self.start(retriever="bm25")
        await self.ingest(GARDEN, "r1")
        self.assertEqual([m.message for m in self.of(IngestProgress)], ["Indexing 3 chunks"])
        self.assertEqual(self.factory.made, 0)

    async def test_a_query_retrieves_passages_that_map_back_to_the_book(self) -> None:
        self.start()
        await self.ingest(GARDEN, "r1")
        await self.query("Which pests eat lettuce?", "r2")
        (retrieved,) = self.of(ChunksRetrieved)
        self.assertEqual(retrieved.request_id, "r2")
        self.assertEqual(len(retrieved.top_k), 2)
        best = retrieved.top_k[0]
        self.assertEqual(
            best,
            RetrievedPassage(
                chunk_id="doc1:1",
                doc_id="doc1",
                title="Pests",
                text="Garden > Pests\nPests\nSnails eat lettuce.",
                first_sentence=3,
                last_sentence=4,
            ),
        )

    async def test_a_query_before_any_book_fails_its_turn(self) -> None:
        self.start()
        await self.query("Anything?", "r9")
        (error,) = self.of(ErrorMessage)
        self.assertEqual((error.request_id, error.trigger), ("r9", QueryRAGCmd))
        self.assertIsInstance(error.error, NoBookIndexedError)
        self.assertEqual(self.of(ChunksRetrieved), [])

    async def test_a_new_book_replaces_the_previous_index(self) -> None:
        self.start()
        await self.ingest(GARDEN, "r1")
        await self.ingest(SPACE, "r2")
        await self.query("Tomatoes and Mars", "r3")
        (retrieved,) = self.of(ChunksRetrieved)
        self.assertEqual([p.text for p in retrieved.top_k], ["Space\nSpace\nMars is red. Venus is hot."])

    async def test_a_failed_ingestion_fails_its_turn_and_leaves_no_stale_index(self) -> None:
        self.start(FailingEmbedder())
        await self.ingest(GARDEN, "r1")
        await self.ingest(SPACE, "r2")
        await self.query("Tomatoes?", "r3")
        errors = self.of(ErrorMessage)
        self.assertEqual([(e.request_id, e.trigger) for e in errors], [("r2", IngestCmd), ("r3", QueryRAGCmd)])
        self.assertEqual(str(errors[0].error), "model unavailable")
        self.assertIsInstance(errors[1].error, NoBookIndexedError)  # the garden is no longer the book

    async def test_a_late_ingestion_does_not_replace_a_newer_book(self) -> None:
        embedder = GatedEmbedder()
        self.start(embedder)
        slow = build_book([Document("doc1", "Old", "A slow old book.")])
        await self.bus.publish(IngestCmd(book=slow, request_id="old"))
        await until(embedder.entered.is_set)
        await self.bus.publish(IngestCmd(book=SPACE, request_id="new"))  # indexed while the old one waits
        await until(lambda: any(m.request_id == "new" for m in self.of(ChunksIndexed)))
        embedder.gate.set()  # the old book's last batch ends: it is not installed, nor announced
        await self.settle()
        self.assertEqual([m.request_id for m in self.of(ChunksIndexed)], ["new"])
        self.assertEqual(self.of(ErrorMessage), [])
        await self.query("old book Mars", "q")
        (retrieved,) = self.of(ChunksRetrieved)
        self.assertEqual({p.text.split("\n")[0] for p in retrieved.top_k}, {"Space"})

    async def test_a_newer_book_stops_the_embedding_of_the_old_one_at_the_next_batch(self) -> None:
        embedder = GatedEmbedder()
        self.start(embedder)
        await self.bus.publish(IngestCmd(book=LONG_SLOW, request_id="old"))
        await until(embedder.entered.is_set)  # in the first of its batches
        await self.bus.publish(IngestCmd(book=SPACE, request_id="new"))
        await until(lambda: self.of(ChunksIndexed))
        embedder.gate.set()
        await self.settle()
        self.assertEqual(len([call for call in embedder.calls if "slow" in call[0]]), 1)  # no second batch
        self.assertEqual([m.request_id for m in self.of(ChunksIndexed)], ["new"])
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_the_embedding_ends_at_the_next_batch_when_the_bus_cancels_its_reaction(self) -> None:
        embedder = GatedEmbedder()
        self.start(embedder)
        await self.bus.publish(IngestCmd(book=LONG_SLOW, request_id="r1"))
        await until(embedder.entered.is_set)
        assert self._bus_task is not None
        self._bus_task.cancel()  # the program is stopping
        await asyncio.gather(self._bus_task, return_exceptions=True)
        embedder.gate.set()  # the batch at work ends
        # what asyncio.run waits for before the program can exit: the threads of to_thread
        await asyncio.wait_for(asyncio.get_running_loop().shutdown_default_executor(), TIMEOUT)
        self.assertEqual(len(embedder.calls), 1)  # and no other batch started
        self.assertEqual(self.of(ChunksIndexed), [])

    def test_the_state_whose_turn_the_ingestions_belong_to_is_the_machines(self) -> None:
        self.assertEqual(INGESTING, IngestingState.name)

    async def leave(self, from_state: str = INGESTING, to_state: str = "IDLE") -> None:
        """The machine moves (a Stop in INGESTING, by default)."""
        await self.bus.publish(StateTransition(from_state=from_state, to_state=to_state))

    async def test_leaving_ingesting_stops_the_embedding_at_the_next_batch(self) -> None:
        embedder = GatedEmbedder()
        self.start(embedder)
        await self.bus.publish(IngestCmd(book=LONG_SLOW, request_id="r1"))
        await until(embedder.entered.is_set)  # in the first of its batches
        await self.leave(INGESTING, "FINAL")  # a Quit
        await until(lambda: self.of(StateTransition))
        embedder.gate.set()
        await self.settle()
        self.assertEqual(len(embedder.calls), 1)  # no second batch
        self.assertEqual((self.of(ChunksIndexed), self.of(ErrorMessage)), ([], []))
        await self.query("A slow part?", "q")  # and the abandoned book was not installed
        self.assertIsInstance(self.of(ErrorMessage)[0].error, NoBookIndexedError)

    async def test_leaving_ingesting_while_chunking_publishes_no_progress(self) -> None:
        self.start()
        chunking, release = threading.Event(), threading.Event()
        chunk = self.indexer.chunk

        def held_chunk(book: Book) -> list[Chunk]:
            chunking.set()
            release.wait(TIMEOUT)
            return chunk(book)

        with mock.patch.object(self.indexer, "chunk", held_chunk):
            await self.bus.publish(IngestCmd(book=GARDEN, request_id="r1"))
            await asyncio.to_thread(chunking.wait, TIMEOUT)
            await self.leave()
            await until(lambda: self.of(StateTransition))
            release.set()
            await self.settle()
        self.assertEqual((self.of(IngestProgress), self.of(ChunksIndexed)), ([], []))
        self.assertEqual(self.factory.made, 0)  # nor was the embedding model loaded for it

    async def test_other_moves_abandon_nothing(self) -> None:
        embedder = GatedEmbedder()
        self.start(embedder)
        slow = build_book([Document("doc1", "Old", "A slow old book.")])
        await self.bus.publish(IngestCmd(book=slow, request_id="r1"))
        await until(embedder.entered.is_set)
        await self.leave("IDLE", INGESTING)  # the move that ordered it
        await self.leave("READING", "IDLE")
        await until(lambda: len(self.of(StateTransition)) == 2)
        embedder.gate.set()
        await self.settle()
        self.assertEqual([m.request_id for m in self.of(ChunksIndexed)], ["r1"])

    async def test_an_ingestion_already_finished_is_not_touched_when_ingesting_is_left(self) -> None:
        self.start()
        await self.ingest(GARDEN, "r1")
        await self.leave(INGESTING, "READING")  # the book is indexed: it is read
        await self.settle()
        await self.query("What do snails eat?", "q")
        (retrieved,) = self.of(ChunksRetrieved)
        self.assertEqual(retrieved.top_k[0].chunk_id, "doc1:1")

    async def test_stop_abandons_the_ingestion_in_progress(self) -> None:
        embedder = GatedEmbedder()
        worker = RagToolWorker(indexer(CountingFactory(embedder)))
        attach(self.bus, worker)
        self.run_bus()
        await self.bus.publish(IngestCmd(book=LONG_SLOW, request_id="r1"))
        await until(embedder.entered.is_set)
        await worker.stop()
        embedder.gate.set()
        await self.settle()
        self.assertEqual(len(embedder.calls), 1)
        self.assertEqual(self.of(ChunksIndexed), [])
        self.assertEqual(self.of(ErrorMessage), [])
