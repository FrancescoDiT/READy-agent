"""Unit tests of the strategy registry: the names the settings accept, and the strategies they make."""

import threading
import unittest

from ready_agent import settings
from ready_agent.rag.chunking import SentenceWindowChunker
from ready_agent.rag.registry import CHUNKERS, RETRIEVERS, get_chunker, get_retriever, uses_embedder
from ready_agent.rag.retrieval import BM25Retriever, Embedder, HybridRRFRetriever, IndexingAbandoned
from tests.ready_agent.test_retrieval import HashingEmbedder, chunks_of


class RegistryTests(unittest.TestCase):
    def test_the_names_are_the_ones_the_settings_accept(self) -> None:
        self.assertEqual(tuple(CHUNKERS), settings.CHUNKERS)
        self.assertEqual(tuple(RETRIEVERS), settings.RETRIEVERS)

    def test_the_sentence_window_chunker_uses_the_planned_sizes(self) -> None:
        chunker = get_chunker("sentence_window")
        self.assertIsInstance(chunker, SentenceWindowChunker)
        assert isinstance(chunker, SentenceWindowChunker)
        self.assertEqual((chunker.window_words, chunker.overlap_words), (250, 50))
        self.assertIsNot(chunker, get_chunker("sentence_window"))

    def test_bm25_never_makes_an_embedder(self) -> None:
        made: list[Embedder] = []

        def embedder() -> Embedder:
            made.append(HashingEmbedder())
            return made[-1]

        self.assertIsInstance(get_retriever("bm25", chunks_of("a"), embedder), BM25Retriever)
        self.assertEqual(made, [])
        self.assertFalse(uses_embedder("bm25"))
        hybrid = get_retriever("hybrid_rrf", chunks_of("a"), embedder)
        self.assertIsInstance(hybrid, HybridRRFRetriever)
        self.assertEqual(len(made), 1)
        self.assertTrue(uses_embedder("hybrid_rrf"))

    def test_a_set_event_stops_the_retriever_that_embeds_and_not_bm25(self) -> None:
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(IndexingAbandoned):
            get_retriever("hybrid_rrf", chunks_of("a"), HashingEmbedder, cancelled=cancelled)
        bm25 = get_retriever("bm25", chunks_of("a"), HashingEmbedder, cancelled=cancelled)  # fast: not stopped
        self.assertEqual([c.chunk_id for c in bm25.retrieve("a")], ["c0"])

    def test_an_unknown_name_lists_the_valid_ones(self) -> None:
        for call in (
            lambda: get_chunker("nope"),
            lambda: get_retriever("nope", [], HashingEmbedder),
            lambda: uses_embedder("nope"),
        ):
            with self.subTest(call=call), self.assertRaises(ValueError) as caught:
                call()
            self.assertIn("Unknown strategy 'nope'. Valid names:", str(caught.exception))
        with self.assertRaisesRegex(ValueError, "hybrid_rrf, bm25"):
            get_retriever("dense", [], HashingEmbedder)

    def test_the_registry_cannot_be_changed_at_run_time(self) -> None:
        with self.assertRaises(TypeError):
            CHUNKERS["other"] = SentenceWindowChunker  # ty: ignore[invalid-assignment]


if __name__ == "__main__":
    unittest.main()
