"""Unit tests of the contracts copied from rag_tool: same fields and abstract methods."""

import dataclasses
import inspect
import unittest

from ready_agent.rag.contracts import Chunk, ChunkingStrategy, RetrieverStrategy, SentenceSpanChunk


class ContractTests(unittest.TestCase):
    def test_chunk_keeps_rag_tool_fields_and_defaults(self) -> None:
        self.assertEqual(
            [f.name for f in dataclasses.fields(Chunk)], ["chunk_id", "doc_id", "tags", "text", "title", "kind", "keys"]
        )
        chunk = Chunk(chunk_id="c", doc_id="d", tags=[], text="t")
        self.assertEqual((chunk.title, chunk.kind, chunk.keys), ("", "section", []))
        self.assertIsNot(chunk.keys, Chunk(chunk_id="c", doc_id="d", tags=[], text="t").keys)

    def test_strategies_are_abstract_with_rag_tool_methods(self) -> None:
        self.assertEqual(ChunkingStrategy.__abstractmethods__, frozenset({"chunk"}))
        self.assertEqual(RetrieverStrategy.__abstractmethods__, frozenset({"_tokenize", "_fit", "retrieve"}))
        self.assertIsInstance(inspect.getattr_static(RetrieverStrategy, "_tokenize"), staticmethod)
        self.assertEqual(inspect.signature(RetrieverStrategy.retrieve).parameters["top_k"].default, 3)
        with self.assertRaises(TypeError):
            ChunkingStrategy()  # ty: ignore[abstract-class-instantiation]

    def test_a_chunking_strategy_keeps_its_optional_documents(self) -> None:
        class Whole(ChunkingStrategy):
            def chunk(self, documents: list[dict[str, object]] | dict[str, object]) -> list[Chunk]:
                return []

        self.assertIsNone(Whole().documents)
        self.assertEqual(Whole([{"doc_id": "d"}]).documents, [{"doc_id": "d"}])


class SentenceSpanChunkTests(unittest.TestCase):
    def test_a_span_chunk_is_a_chunk_that_maps_to_book_sentences(self) -> None:
        chunk = SentenceSpanChunk(chunk_id="d:0", doc_id="d", tags=[], text="t", first_sentence=2, last_sentence=5)
        self.assertIsInstance(chunk, Chunk)
        self.assertEqual((chunk.first_sentence, chunk.last_sentence, chunk.kind), (2, 5, "section"))

    def test_a_span_must_be_ordered_and_inside_the_book(self) -> None:
        for first, last in ((3, 2), (-1, 0)):
            with self.subTest(first=first, last=last), self.assertRaises(ValueError):
                SentenceSpanChunk(
                    chunk_id="d:0", doc_id="d", tags=[], text="t", first_sentence=first, last_sentence=last
                )


if __name__ == "__main__":
    unittest.main()
