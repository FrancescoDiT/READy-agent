"""The book: sentences in reading order, paragraphs and passages."""

import unittest

from ready_agent.text.book import Book, Sentence, SentenceKind
from tests.ready_agent.fakes import BOOK, make_book


class BookTests(unittest.TestCase):
    def test_sentences_are_indexed_in_reading_order(self) -> None:
        self.assertEqual(len(BOOK), 4)
        self.assertEqual([BOOK[i].text for i in range(4)], ["One.", "Two.", "Three.", "Four."])

    def test_an_index_outside_the_book_is_an_error(self) -> None:
        for index in (-1, 4):
            with self.subTest(index=index), self.assertRaises(IndexError):
                BOOK[index]

    def test_indexes_out_of_order_are_rejected(self) -> None:
        sentence = Sentence(
            index=1, text="A.", display="A.", doc_id="d", heading_path=(), kind=SentenceKind.PROSE, block=0
        )
        with self.assertRaises(ValueError):
            Book(documents=(), sentences=(sentence,))

    def test_next_text_is_for_synthesis_ahead(self) -> None:
        self.assertEqual(BOOK.next_text(0), "Two.")
        self.assertIsNone(BOOK.next_text(3))

    def test_a_paragraph_is_the_block_of_the_sentence(self) -> None:
        self.assertEqual([s.text for s in BOOK.paragraph(0)], ["One.", "Two."])
        self.assertEqual([s.text for s in BOOK.paragraph(3)], ["Three.", "Four."])
        single = make_book(("A.",), ("B.",))
        self.assertEqual([s.text for s in single.paragraph(1)], ["B."])

    def test_a_passage_is_clipped_at_both_ends(self) -> None:
        self.assertEqual(BOOK.passage(0, before=3, after=1), "One. Two.")
        self.assertEqual(BOOK.passage(3, before=1, after=5), "Three. Four.")
        self.assertEqual(BOOK.passage(2, before=0, after=0), "Three.")

    def test_the_book_is_immutable(self) -> None:
        with self.assertRaises(AttributeError):
            BOOK.sentences = ()  # ty: ignore[invalid-assignment]


if __name__ == "__main__":
    unittest.main()
