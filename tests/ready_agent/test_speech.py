"""Unit tests of markdown -> Book: sentences, heading paths, blocks, tables and code."""

import unittest

from ready_agent.text.book import Document, SentenceKind
from ready_agent.text.speech import CODE_ANNOUNCEMENT, build_book, first_heading, split_sentences

K = SentenceKind


def book_of(*markdowns: str):
    return build_book(Document(doc_id=f"doc{n}", title=f"T{n}", markdown=md) for n, md in enumerate(markdowns, 1))


class SentenceTests(unittest.TestCase):
    def test_abbreviations_do_not_end_a_sentence(self) -> None:
        self.assertEqual(
            split_sentences("Dr. Smith came at 5 p.m. today. He brought tools, e.g. a hammer. Was it late? Yes!"),
            ["Dr. Smith came at 5 p.m. today.", "He brought tools, e.g. a hammer.", "Was it late?", "Yes!"],
        )

    def test_whitespace_is_normalised_and_empty_sentences_skipped(self) -> None:
        self.assertEqual(split_sentences("  One   two.\n Three. -- "), ["One two.", "Three."])

    def test_a_paragraph_is_one_block_of_prose_sentences(self) -> None:
        book = book_of("First one. Second one.\n\nNext paragraph.")
        self.assertEqual(
            [(s.text, s.kind, s.block) for s in book.sentences],
            [("First one.", K.PROSE, 0), ("Second one.", K.PROSE, 0), ("Next paragraph.", K.PROSE, 1)],
        )
        self.assertEqual([s.display for s in book.sentences], [s.text for s in book.sentences])


class StructureTests(unittest.TestCase):
    def test_headings_are_sentences_and_set_the_heading_path(self) -> None:
        book = book_of("# Guide\n\nIntro.\n\n## Setup\n\nInstall it.\n\n### Linux\n\nUse apt.\n\n## Usage\n\nRun it.")
        self.assertEqual(
            [(s.text, s.kind, s.heading_path) for s in book.sentences],
            [
                ("Guide", K.HEADING, ("Guide",)),
                ("Intro.", K.PROSE, ("Guide",)),
                ("Setup", K.HEADING, ("Guide", "Setup")),
                ("Install it.", K.PROSE, ("Guide", "Setup")),
                ("Linux", K.HEADING, ("Guide", "Setup", "Linux")),
                ("Use apt.", K.PROSE, ("Guide", "Setup", "Linux")),
                ("Usage", K.HEADING, ("Guide", "Usage")),
                ("Run it.", K.PROSE, ("Guide", "Usage")),
            ],
        )
        self.assertEqual([s.block for s in book.sentences], list(range(8)))

    def test_list_items_are_one_block_each(self) -> None:
        book = book_of("- Apples. Ripe ones.\n- Pears.\n\n1. First.\n\n   More of the first.\n2. Second.")
        self.assertEqual(
            [(s.text, s.kind, s.block) for s in book.sentences],
            [
                ("Apples.", K.LIST_ITEM, 0),
                ("Ripe ones.", K.LIST_ITEM, 0),
                ("Pears.", K.LIST_ITEM, 1),
                ("First.", K.LIST_ITEM, 2),
                ("More of the first.", K.LIST_ITEM, 2),
                ("Second.", K.LIST_ITEM, 3),
            ],
        )

    def test_a_block_quote_is_prose(self) -> None:
        book = book_of("> Quoted words. More.")
        self.assertEqual([(s.text, s.kind) for s in book.sentences], [("Quoted words.", K.PROSE), ("More.", K.PROSE)])

    def test_a_table_is_one_sentence_shown_as_its_markdown(self) -> None:
        table = "| Name | Age |\n| --- | --- |\n| Ann | 3 |\n| Bob | 4 |"
        (sentence,) = book_of(f"{table}\n").sentences
        self.assertEqual(
            (sentence.text, sentence.kind, sentence.display), ("A table with 2 rows, shown on screen.", K.TABLE, table)
        )
        (single,) = book_of("| a |\n| - |\n| 1 |").sentences
        self.assertEqual(single.text, "A table with 1 row, shown on screen.")

    def test_code_is_one_sentence_shown_as_its_markdown(self) -> None:
        fence = "```python\nprint('hi. there.')\n```"
        indented = "    x = 1\n    y = 2"
        book = book_of(f"Before.\n\n{fence}\n\n{indented}\n")
        self.assertEqual(
            [(s.text, s.kind, s.display) for s in book.sentences[1:]],
            [(CODE_ANNOUNCEMENT, K.CODE, fence), (CODE_ANNOUNCEMENT, K.CODE, indented)],
        )

    def test_html_blocks_and_rules_are_not_read(self) -> None:
        book = book_of("<div>hidden</div>\n\n---\n\nShown.")
        self.assertEqual([s.text for s in book.sentences], ["Shown."])


class InlineTests(unittest.TestCase):
    def test_inline_markup_is_stripped_from_the_spoken_text(self) -> None:
        book = book_of("See [the docs](https://x.y) and ![a cat](c.png) with **bold**, _it_ and `code` <b>here</b>.")
        self.assertEqual(book.sentences[0].text, "See the docs and a cat with bold, it and code here.")

    def test_an_image_without_alt_text_is_dropped_and_wrapped_lines_are_joined(self) -> None:
        book = book_of("One ![](x.png) line\nwrapped  here.")
        self.assertEqual(book.sentences[0].text, "One line wrapped here.")

    def test_a_url_reads_as_its_site_not_character_by_character(self) -> None:
        book = book_of(
            "See <https://example.com/very/long/path?q=1> for more, or visit https://www.example.org/a/b today.\n\n"
            "Read [https://docs.example.net/x](https://docs.example.net/x), [the guide](https://x.y/z) or "
            "www.example.info/p.\n\n"
            "Mind http://[::1 and https://user:pw@Host.Example.com:8080/a?b=c."
        )
        self.assertEqual(
            [s.text for s in book.sentences],
            [
                "See example.com for more, or visit example.org today.",
                "Read docs.example.net, the guide or example.info.",
                "Mind a link and host.example.com.",
            ],
        )

    def test_struck_through_text_is_not_read(self) -> None:
        book = book_of("Price was ~~100~~ 80 euros. Also the guide and ~~old **bold**~~. H~2~O stays.")
        self.assertEqual(
            [s.text for s in book.sentences], ["Price was 80 euros.", "Also the guide and.", "H~2~O stays."]
        )

    def test_inline_code_is_read_as_written(self) -> None:
        book = book_of("Call `x ? y : z` then `a .b` now.")
        self.assertEqual([s.text for s in book.sentences], ["Call x ? y : z then a .b now."])

    def test_an_email_address_is_not_taken_for_a_link(self) -> None:
        self.assertEqual(
            book_of("Write to ann@www.example.com today.").sentences[0].text, "Write to ann@www.example.com today."
        )

    def test_an_inline_line_break_is_a_space(self) -> None:
        for markdown in ("Line one<br>line two.", "Line one<BR />line two.", "Line one<br/>line two."):
            with self.subTest(markdown=markdown):
                self.assertEqual(book_of(markdown).sentences[0].text, "Line one line two.")

    def test_first_heading_skips_empty_headings(self) -> None:
        self.assertEqual(first_heading("Text.\n\n#\n\n## [Real](u) one\n\n# Later"), "Real one")
        self.assertIsNone(first_heading("No heading here."))


class BookTests(unittest.TestCase):
    def test_documents_are_concatenated_with_indexes_and_blocks_across_them(self) -> None:
        book = book_of("# A\n\nOne. Two.", "- Three.", "Four.")
        self.assertEqual([s.index for s in book.sentences], list(range(5)))
        self.assertEqual([s.doc_id for s in book.sentences], ["doc1", "doc1", "doc1", "doc2", "doc3"])
        self.assertEqual([s.block for s in book.sentences], [0, 1, 1, 2, 3])
        self.assertEqual(book.sentences[3].heading_path, ())  # a document starts without sections
        self.assertEqual([d.doc_id for d in book.documents], ["doc1", "doc2", "doc3"])

    def test_a_document_without_text_adds_no_sentence(self) -> None:
        book = book_of("", "Only.")
        self.assertEqual(len(book.documents), 2)
        self.assertEqual([s.text for s in book.sentences], ["Only."])


if __name__ == "__main__":
    unittest.main()
