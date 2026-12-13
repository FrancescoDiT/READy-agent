"""The book: sentences in reading order, paragraphs and passages."""

import unittest

from ready_agent.text.book import Book, Document, Sentence, SentenceKind
from tests.ready_agent.fakes import BOOK, make_book


class BookTests(unittest.TestCase):
    def test_sentences_are_indexed_in_reading_order(self) -> None:
        self.assertEqual(len(BOOK), 4)
        self.assertEqual([BOOK[i].text for i in range(4)], ["One.", "Two.", "Three.", "Four."])

    def test_an_index_outside_the_book_is_an_error(self) -> None:
        for index in (-1, 4):
            with self.subTest(index=index), self.assertRaises(IndexError):
                BOOK[index]

    def test_broken_invariants_are_rejected(self) -> None:
        doc_a, doc_b = Document("a", "A", ""), Document("b", "B", "")

        def sentence(index: int, doc_id: str, block: int) -> Sentence:
            return Sentence(index, "S.", "S.", doc_id, (), SentenceKind.PROSE, block)

        cases = {
            "index out of order": ((doc_a,), (sentence(1, "a", 0),)),
            "unknown document": ((doc_a,), (sentence(0, "c", 0),)),
            "duplicate doc_id": ((doc_a, doc_a), (sentence(0, "a", 0),)),
            "block going back": ((doc_a,), (sentence(0, "a", 1), sentence(1, "a", 0))),
            "block across documents": ((doc_a, doc_b), (sentence(0, "a", 0), sentence(1, "b", 0))),
        }
        for case, (documents, sentences) in cases.items():
            with self.subTest(case), self.assertRaises(ValueError):
                Book(documents=documents, sentences=sentences)

    def test_next_text_is_for_synthesis_ahead(self) -> None:
        self.assertEqual(BOOK.next_text(0), "Two.")
        self.assertIsNone(BOOK.next_text(3))
        with self.assertRaises(IndexError):
            BOOK.next_text(-1)

    def test_a_paragraph_is_the_block_of_the_sentence(self) -> None:
        self.assertEqual([s.text for s in BOOK.paragraph(0)], ["One.", "Two."])
        self.assertEqual([s.text for s in BOOK.paragraph(3)], ["Three.", "Four."])
        single = make_book(("A.",), ("B.",))
        self.assertEqual([s.text for s in single.paragraph(1)], ["B."])

    def test_a_passage_is_clipped_at_both_ends(self) -> None:
        def texts(index: int, before: int, after: int) -> tuple[list[str], int | None]:
            sentences, current = BOOK.around(index, before=before, after=after)
            return [s.text for s in sentences], current

        self.assertEqual(texts(0, 3, 1), (["One.", "Two."], 0))
        self.assertEqual(texts(3, 1, 5), (["Three.", "Four."], 1))
        self.assertEqual(texts(2, 0, 0), (["Three."], 0))
        self.assertEqual(texts(4, 2, 1), (["Three.", "Four."], None))  # the cursor after the last word
        for index in (-1, 5):
            with self.subTest(index=index), self.assertRaises(IndexError):
                BOOK.around(index, before=1, after=1)

    def test_the_book_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            BOOK.sentences = ()  # ty: ignore[invalid-assignment]


if __name__ == "__main__":
    unittest.main()
