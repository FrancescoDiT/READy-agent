"""Unit tests of the retrievers (BM25, hybrid RRF) and of the fastembed embedder, with fake embedders."""

import os
import re
import threading
import unittest
import zlib
from functools import partial
from pathlib import Path
from unittest import mock

import numpy as np

from ready_agent.models import ensure_embedding_model
from ready_agent.rag.contracts import Chunk
from ready_agent.rag.retrieval import (
    EMBED_BATCH,
    BM25Retriever,
    EmbeddingModelError,
    FastEmbedEmbedder,
    HybridRRFRetriever,
    IndexingAbandoned,
    Vectors,
)
from ready_agent.settings import Settings
from tests.ready_agent.test_models import refuse


class HashingEmbedder:
    """A deterministic bag of words: each word adds 3 to one of `dims` hashed dimensions (not unit
    length on purpose: the retriever must normalise). Records every call."""

    def __init__(self, dims: int = 64) -> None:
        self.dims = dims
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> Vectors:
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), self.dims), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"\w+", text.lower()):
                vectors[row, zlib.crc32(word.encode()) % self.dims] += 3.0
        return vectors


class ScriptedEmbedder:
    """Returns the vector scripted for each text."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, texts: list[str]) -> Vectors:
        return np.array([self.vectors[text] for text in texts], dtype=np.float32)


def chunks_of(*texts: str) -> list[Chunk]:
    return [Chunk(chunk_id=f"c{i}", doc_id="d", tags=[], text=text) for i, text in enumerate(texts)]


def ids(chunks: list[Chunk]) -> list[str]:
    return [chunk.chunk_id for chunk in chunks]


class BM25Tests(unittest.TestCase):
    def test_matching_chunks_rank_by_score_and_others_are_left_out(self) -> None:
        retriever = BM25Retriever(chunks_of("cats purr", "dogs bark", "CATS and cats", "birds", "fish", "frogs"))
        self.assertEqual(ids(retriever.retrieve("Cats?")), ["c2", "c0"])
        self.assertEqual(ids(retriever.retrieve("cats", top_k=1)), ["c2"])
        self.assertEqual(retriever.retrieve("lions"), [])

    def test_equal_scores_keep_the_reading_order(self) -> None:
        retriever = BM25Retriever(chunks_of("x", "apple", "y", "apple", "z", "w"))
        self.assertEqual(ids(retriever.retrieve("apple")), ["c1", "c3"])

    def test_a_book_of_one_or_two_chunks_still_retrieves(self) -> None:
        # the classic BM25 idf is 0 here for a word in one chunk of two, and negative for one in both
        one = BM25Retriever(chunks_of("the secret ingredient is crushed eggshell"))
        self.assertEqual(ids(one.retrieve("What is the secret ingredient?")), ["c0"])
        two = BM25Retriever(chunks_of("the tomato harvest was large", "the secret ingredient is eggshell"))
        self.assertEqual(ids(two.retrieve("eggshell")), ["c1"])
        self.assertEqual(ids(two.retrieve("What is the secret ingredient?")), ["c1", "c0"])

    def test_a_word_in_every_chunk_keeps_a_positive_weight_and_ties_keep_the_reading_order(self) -> None:
        self.assertEqual(ids(BM25Retriever(chunks_of("the cat", "the dog")).retrieve("the")), ["c0", "c1"])

    def test_a_chunk_without_any_query_word_is_never_returned(self) -> None:
        retriever = BM25Retriever(chunks_of("the cat", "a dog", "birds sing"))
        self.assertEqual(ids(retriever.retrieve("the cat", top_k=3)), ["c0"])
        self.assertEqual(retriever.retrieve("lions"), [])

    def test_an_empty_corpus_query_or_wordless_corpus_retrieves_nothing(self) -> None:
        self.assertEqual(BM25Retriever([]).retrieve("anything"), [])
        self.assertEqual(BM25Retriever(chunks_of("cats", "dogs", "owls")).retrieve(" ?! "), [])
        self.assertEqual(BM25Retriever(chunks_of("...", "!")).retrieve("cats"), [])


class HybridTests(unittest.TestCase):
    TEXTS = ("alpha alpha beta", "gamma", "alpha delta", "epsilon", "zeta", "eta")
    VECTORS = {  # noqa: RUF012
        "alpha": [5.0, 0.0],
        "alpha alpha beta": [0.6, 0.8],
        "gamma": [2.0, 0.0],
        "alpha delta": [0.0, 1.0],
        "epsilon": [-1.0, 0.0],
        "zeta": [0.0, 3.0],
        "eta": [0.0, 1.0],
    }

    def test_lexical_and_dense_rankings_are_fused_by_reciprocal_rank(self) -> None:
        # lexical: c0, c2; dense: c1, c0, then c2, c4, c5 (equal), c3
        retriever = HybridRRFRetriever(chunks_of(*self.TEXTS), ScriptedEmbedder(self.VECTORS))
        self.assertEqual(ids(retriever.retrieve("alpha")), ["c0", "c2", "c1", "c4"])
        self.assertEqual(ids(retriever.retrieve("alpha", top_k=6)), ["c0", "c2", "c1", "c4", "c5", "c3"])

    def test_only_the_top_depth_of_each_ranking_is_fused_and_ties_go_to_the_lexical_side(self) -> None:
        retriever = HybridRRFRetriever(chunks_of(*self.TEXTS), ScriptedEmbedder(self.VECTORS), depth=1)
        self.assertEqual(ids(retriever.retrieve("alpha")), ["c0", "c1"])

    def test_chunks_are_embedded_once_and_each_query_once(self) -> None:
        embedder = HashingEmbedder()
        retriever = HybridRRFRetriever(chunks_of("red apples", "green pears", "blue sky"), embedder)
        self.assertEqual(embedder.calls, [["red apples", "green pears", "blue sky"]])
        self.assertEqual(ids(retriever.retrieve("pears", top_k=1)), ["c1"])
        retriever.retrieve("apples")
        self.assertEqual(embedder.calls[1:], [["pears"], ["apples"]])

    def test_the_dense_side_finds_chunks_without_the_query_words(self) -> None:
        vectors = {"the cat": [1.0, 0.0], "the hound": [0.0, 1.0], "dog": [0.1, 1.0]}
        retriever = HybridRRFRetriever(chunks_of("the cat", "the hound"), ScriptedEmbedder(vectors))
        self.assertEqual(ids(retriever.retrieve("dog")), ["c1", "c0"])

    def test_an_empty_corpus_or_query_retrieves_nothing_without_embedding(self) -> None:
        embedder = HashingEmbedder()
        self.assertEqual(HybridRRFRetriever([], embedder).retrieve("cats"), [])
        retriever = HybridRRFRetriever(chunks_of("cats"), embedder)
        self.assertEqual(retriever.retrieve("  "), [])
        self.assertEqual(len(embedder.calls), 1)  # the chunks only

    def test_a_bad_embedding_is_refused(self) -> None:
        class Broken:
            def __init__(self, vectors: object) -> None:
                self.vectors = vectors

            def embed(self, texts: list[str]) -> Vectors:
                return self.vectors  # ty: ignore[invalid-explicit-return]

        for bad in (np.zeros((1, 4)), np.zeros(4), np.full((2, 4), np.nan), np.zeros((2, 0))):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                HybridRRFRetriever(chunks_of("a", "b"), Broken(bad))

    def test_a_query_of_another_dimension_is_refused(self) -> None:
        vectors = {"a": [1.0, 0.0], "b": [0.0, 1.0], "q": [1.0, 0.0, 0.0]}
        retriever = HybridRRFRetriever(chunks_of("a", "b"), ScriptedEmbedder(vectors))
        with self.assertRaises(ValueError):
            retriever.retrieve("q")

    def test_bad_fusion_parameters_are_refused(self) -> None:
        with self.assertRaises(ValueError):
            HybridRRFRetriever([], HashingEmbedder(), depth=0)


class AbandoningEmbedder(HashingEmbedder):
    """Sets `cancelled` while it embeds batch number `at` (1-based), as a newer book would."""

    def __init__(self, cancelled: threading.Event, *, at: int) -> None:
        super().__init__()
        self.cancelled = cancelled
        self.at = at

    def embed(self, texts: list[str]) -> Vectors:
        if len(self.calls) + 1 == self.at:
            self.cancelled.set()
        return super().embed(texts)


class BatchTests(unittest.TestCase):
    TEXTS = tuple(f"chunk number {n} about topic{n}" for n in range(2 * EMBED_BATCH + 5))

    def test_the_chunks_are_embedded_in_batches_and_ranked_as_one_matrix(self) -> None:
        embedder = HashingEmbedder(dims=1024)
        retriever = HybridRRFRetriever(chunks_of(*self.TEXTS), embedder)
        self.assertEqual([len(call) for call in embedder.calls], [EMBED_BATCH, EMBED_BATCH, 5])
        self.assertEqual([text for call in embedder.calls for text in call], list(self.TEXTS))
        for position in (3, len(self.TEXTS) - 1):  # in the first batch and in the last
            self.assertEqual(retriever.dense_ranked(self.TEXTS[position])[0], position)

    def test_setting_cancelled_stops_the_embedding_before_the_next_batch(self) -> None:
        cancelled = threading.Event()
        embedder = AbandoningEmbedder(cancelled, at=1)
        with self.assertRaises(IndexingAbandoned):
            HybridRRFRetriever(chunks_of(*self.TEXTS), embedder, cancelled=cancelled)
        self.assertEqual(len(embedder.calls), 1)  # the batch at work ends, no other starts

    def test_an_index_abandoned_before_it_starts_embeds_nothing(self) -> None:
        cancelled = threading.Event()
        cancelled.set()
        embedder = HashingEmbedder()
        with self.assertRaises(IndexingAbandoned):
            HybridRRFRetriever(chunks_of("a"), embedder, cancelled=cancelled)
        self.assertEqual(embedder.calls, [])

    def test_the_event_never_stops_a_query(self) -> None:
        cancelled = threading.Event()
        retriever = HybridRRFRetriever(chunks_of("red apples", "green pears"), HashingEmbedder(), cancelled=cancelled)
        cancelled.set()  # e.g. by the end of the ingestion that built it
        self.assertEqual(ids(retriever.retrieve("pears", top_k=1)), ["c1"])

    def test_batches_of_different_sizes_are_refused(self) -> None:
        class Shrinking(HashingEmbedder):
            def embed(self, texts: list[str]) -> Vectors:
                self.dims -= 1  # every batch one dimension less
                return super().embed(texts)

        with self.assertRaisesRegex(ValueError, "different sizes"):
            HybridRRFRetriever(chunks_of(*self.TEXTS), Shrinking())


class FastEmbedEmbedderTests(unittest.TestCase):
    def test_the_model_is_created_on_first_use_only_once_in_the_cache_folder(self) -> None:
        with mock.patch("ready_agent.rag.retrieval.TextEmbedding") as model_class:
            model_class.return_value.embed.side_effect = lambda texts: iter([np.ones(3)] * len(texts))
            locate = mock.Mock(return_value=Path("/cache/embeddings/some--model"))
            embedder = FastEmbedEmbedder("some/model", locate)
            model_class.assert_not_called()
            vectors = embedder.embed(["a", "b"])
            embedder.embed(["c"])
        model_class.assert_called_once_with(
            model_name="some/model",
            specific_model_path=str(Path("/cache/embeddings/some--model")),
            local_files_only=True,
        )
        locate.assert_called_once_with()
        self.assertEqual((vectors.dtype, vectors.shape), (np.float32, (2, 3)))

    def test_a_model_that_cannot_load_says_what_to_do_and_is_retried(self) -> None:
        with mock.patch("ready_agent.rag.retrieval.TextEmbedding", side_effect=[OSError("offline"), mock.DEFAULT]):
            embedder = FastEmbedEmbedder("some/model", lambda: Path("/cache"))
            with self.assertRaises(EmbeddingModelError) as caught:
                embedder.embed(["a"])
            self.assertIn("could not be loaded: connect to the internet once", str(caught.exception))
            self.assertIsInstance(caught.exception.__cause__, OSError)
            embedder.embed(["a"])  # the next use tries again

    @unittest.skipUnless(os.environ.get("READY_AUDIO_TESTS") == "1", "set READY_AUDIO_TESTS=1 to use the real model")
    def test_the_real_model_ranks_by_meaning(self) -> None:
        settings = Settings()
        embedder = FastEmbedEmbedder(
            settings.embedding_model,
            partial(ensure_embedding_model, settings.cache_dir, settings.embedding_model, fetch=refuse),
        )
        texts = ("The invoice is due at the end of the month.", "Penguins live in the southern hemisphere.")
        retriever = HybridRRFRetriever(chunks_of(*texts), embedder)
        self.assertEqual(ids(retriever.retrieve("When must the bill be paid?", top_k=1)), ["c0"])


if __name__ == "__main__":
    unittest.main()
