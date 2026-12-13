"""Unit tests of SentenceWindowChunker: whole sentences, overlap, sections, tables and code."""

import unittest
from typing import Any

from ready_agent.rag.chunking import SentenceWindowChunker
from ready_agent.rag.contracts import SentenceSpanChunk
from ready_agent.rag.index import book_documents
from ready_agent.text.book import Book, Document, Sentence, SentenceKind
from ready_agent.text.speech import MAX_SENTENCE_WORDS, build_book


def sentence_of(n: int, words: int) -> str:
    """A sentence of `words` words that names its number, e.g. "Number3 word word."."""
    return " ".join([f"Number{n}", *["word"] * (words - 1)]) + "."


def documents(*markdowns: str) -> list[dict[str, Any]]:
    book = build_book(Document(doc_id=f"doc{n}", title=f"Title {n}", markdown=md) for n, md in enumerate(markdowns, 1))
    return book_documents(book)


def spans(chunks: list[Any]) -> list[tuple[int, int]]:
    return [(c.first_sentence, c.last_sentence) for c in chunks]


class WindowTests(unittest.TestCase):
    def test_a_short_section_is_one_chunk_led_by_its_heading_path(self) -> None:
        (chunk,) = SentenceWindowChunker().chunk(documents("# Intro\n\n## Scope\n\nIt covers A. And B.\n\nAlso C."))
        self.assertIsInstance(chunk, SentenceSpanChunk)
        self.assertEqual(chunk.text, "Intro > Scope\nScope\nIt covers A. And B.\nAlso C.")
        self.assertEqual(
            (chunk.chunk_id, chunk.doc_id, chunk.title, chunk.kind), ("doc1:0", "doc1", "Scope", "section")
        )
        self.assertEqual(spans([chunk]), [(1, 4)])  # the lone "Intro" heading answers nothing: no chunk

    def test_windows_hold_whole_sentences_and_overlap_by_their_last_sentences(self) -> None:
        text = " ".join(sentence_of(n, 10) for n in range(10))  # 100 words
        chunks = SentenceWindowChunker(window_words=40, overlap_words=20).chunk(documents(text))
        self.assertEqual(spans(chunks), [(0, 3), (2, 5), (4, 7), (6, 9)])
        for chunk, (first, last) in zip(chunks, spans(chunks), strict=True):
            body = chunk.text.split("\n", 1)[1]
            self.assertEqual(body.count("Number"), last - first + 1)  # no sentence cut

    def test_the_overlap_shrinks_to_what_fits_in_overlap_words(self) -> None:
        text = " ".join(sentence_of(n, 15) for n in range(6))
        chunks = SentenceWindowChunker(window_words=45, overlap_words=20).chunk(documents(text))
        self.assertEqual(spans(chunks), [(0, 2), (2, 4), (4, 5)])

    def test_a_sentence_longer_than_a_window_is_a_window_of_its_own(self) -> None:
        text = f"{sentence_of(0, 5)} {sentence_of(1, 45)} {sentence_of(2, 5)}"
        chunks = SentenceWindowChunker(window_words=40, overlap_words=10).chunk(documents(text))
        self.assertEqual(spans(chunks), [(0, 0), (1, 1), (2, 2)])

    def test_the_pieces_of_a_long_sentence_are_chunked_as_sentences(self) -> None:
        long = sentence_of(1, 300)  # spoken in pieces of at most MAX_SENTENCE_WORDS
        (document,) = documents(f"{sentence_of(0, 5)} {long} {sentence_of(2, 5)}")
        chunks = SentenceWindowChunker().chunk(document)
        self.assertEqual(spans(chunks), [(0, 4), (4, 7)])  # whole pieces, overlapping as sentences do
        pieces = document["sentences"][1:7]
        self.assertTrue(all(len(piece.text.split()) <= MAX_SENTENCE_WORDS for piece in pieces))
        self.assertEqual(" ".join(piece.text for piece in pieces), long)
        self.assertIn(" ".join(piece.text for piece in pieces[:4]), chunks[0].text)

    def test_windows_never_cross_a_heading_or_a_document(self) -> None:
        chunks = SentenceWindowChunker().chunk(documents("# A\n\nOne.\n\n# B\n\nTwo.\n\n- Three.", "Four."))
        self.assertEqual(spans(chunks), [(0, 1), (2, 4), (5, 5)])
        self.assertEqual([c.chunk_id for c in chunks], ["doc1:0", "doc1:1", "doc2:0"])
        self.assertEqual(chunks[1].text, "B\nB\nTwo.\nThree.")

    def test_a_document_without_headings_is_named_by_its_title(self) -> None:
        (chunk,) = SentenceWindowChunker().chunk(documents("Plain words."))
        self.assertEqual((chunk.title, chunk.text), ("Title 1", "Title 1\nPlain words."))


class TableAndCodeTests(unittest.TestCase):
    def test_tables_and_code_are_chunks_of_their_own_with_their_markdown(self) -> None:
        markdown = "# Data\n\nBefore.\n\n| a | b |\n| - | - |\n| 1 | 2 |\n\n```\nx = 1\n```\n\nAfter."
        chunks = SentenceWindowChunker().chunk(documents(markdown))
        self.assertEqual(
            [(c.kind, *spans([c])[0]) for c in chunks],
            [("section", 0, 1), ("table", 2, 2), ("code", 3, 3), ("section", 4, 4)],
        )
        self.assertEqual(chunks[1].text, "Data\n| a | b |\n| - | - |\n| 1 | 2 |")
        self.assertEqual(chunks[2].text, "Data\n```\nx = 1\n```")


class ShapeTests(unittest.TestCase):
    def test_tags_and_keys_are_carried_and_a_single_document_dict_is_accepted(self) -> None:
        sentence = Sentence(
            index=0, text="Hi.", display="Hi.", doc_id="d", heading_path=(), kind=SentenceKind.PROSE, block=0
        )
        document = {"doc_id": "d", "tags": ["notes"], "keys": ["k"], "text": "Hi.", "sentences": [sentence]}
        (chunk,) = SentenceWindowChunker().chunk(document)
        self.assertEqual((chunk.tags, chunk.keys, chunk.title, chunk.text), (["notes"], ["k"], "", "Hi."))
        self.assertIsNot(chunk.tags, document["tags"])

    def test_book_documents_group_the_sentences_per_document(self) -> None:
        book = build_book([Document("a", "A", "One. Two."), Document("b", "B", "Three.")])
        grouped = book_documents(book)
        self.assertEqual(
            [(d["doc_id"], d["title"], d["text"]) for d in grouped], [("a", "A", "One. Two."), ("b", "B", "Three.")]
        )
        self.assertEqual([[s.index for s in d["sentences"]] for d in grouped], [[0, 1], [2]])
        self.assertEqual(book_documents(Book(documents=(), sentences=())), [])

    def test_bad_window_sizes_are_refused(self) -> None:
        for window, overlap in ((0, 0), (10, 10), (10, -1)):
            with self.subTest(window=window, overlap=overlap), self.assertRaises(ValueError):
                SentenceWindowChunker(window_words=window, overlap_words=overlap)


if __name__ == "__main__":
    unittest.main()
