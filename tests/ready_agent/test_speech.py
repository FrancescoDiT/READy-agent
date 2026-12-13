"""Unit tests of markdown -> Book: sentences (a long one in pieces), heading paths, blocks, tables,
code and HTML."""

import threading
import time
import unittest
from unittest import mock

import sentencex

from ready_agent.text.book import Document, SentenceKind
from ready_agent.text.speech import (
    CODE_ANNOUNCEMENT,
    MAX_INLINE_NESTING,
    MAX_SEGMENT_CHARS,
    MAX_SENTENCE_WORDS,
    MIN_PIECE_WORDS,
    BookAbandoned,
    build_book,
    first_heading,
    split_sentences,
)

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

    def test_unmatched_quotes_do_not_make_splitting_slow(self) -> None:
        # sentencex alone takes seconds on this (its time grows with the square of its input)
        started = time.perf_counter()
        sentences = split_sentences("\u201ca" * 100_000)
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual("".join(sentences), "\u201ca" * 100_000)  # cut, never lost

    def test_a_long_paragraph_is_segmented_at_sentence_ends(self) -> None:
        sentences = [f"Sentence {n} has, like the others, quite a few words in it." for n in range(200)]
        paragraph = " ".join(sentences)
        self.assertGreater(len(paragraph), 3 * MAX_SEGMENT_CHARS)
        self.assertEqual(split_sentences(paragraph), sentences)

    def test_a_long_paragraph_without_sentence_ends_is_segmented_at_spaces(self) -> None:
        words = [f"word{n}" for n in range(1_000)]  # 7,889 characters: three segments
        self.assertEqual(" ".join(split_sentences(" ".join(words))).split(), words)  # no word cut in two

    def test_a_paragraph_of_one_long_word_is_segmented_at_the_cap(self) -> None:
        self.assertEqual(split_sentences("x" * (2 * MAX_SEGMENT_CHARS + 5)), ["x" * MAX_SEGMENT_CHARS] * 2 + ["xxxxx"])

    def test_the_edge_of_a_window_does_not_cut_a_sentence_after_an_abbreviation(self) -> None:
        for target in (
            "They visited Dr. Smith at the clinic near the station.",
            "\u201cDr. Smith visited them at the clinic near the station.\u201d",  # a quotation the edge cuts
        ):
            for edge in range(4, 30):  # how far into the target the first window ends: around "Dr. "
                with self.subTest(target=target, edge=edge):
                    before = MAX_SEGMENT_CHARS - edge  # where the target starts
                    fill = "Rain fell on the garden. " * (before // 25 - 1)
                    pad = "It was l" + "o" * (before - len(fill) - len("It was lng. ")) + "ng. "
                    paragraph = f"{fill}{pad}{target} " + "The day went on. " * 20
                    self.assertEqual(len(fill + pad), before)
                    sentences = split_sentences(paragraph)
                    self.assertIn(target, sentences)
                    self.assertEqual(" ".join(sentences), paragraph.strip())

    def test_each_window_moves_on_by_at_least_half_its_size_however_sentencex_splits_it(self) -> None:
        windows: list[int] = []

        def first_character_apart(language: str, text: str) -> list[str]:  # the slowest split there is
            windows.append(len(text))
            return [text[:1], text[1:]] if len(text) > 1 else [text]

        paragraph = " ".join(words(4_000))  # 23,889 characters
        with mock.patch.object(sentencex, "segment", first_character_apart):
            sentences = split_sentences(paragraph)
        self.assertLessEqual(len(windows), 2 * len(paragraph) // MAX_SEGMENT_CHARS + 1)
        self.assertEqual("".join("".join(sentences).split()), "".join(paragraph.split()))  # cut, never lost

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

    def test_an_html_block_reads_as_the_text_it_shows_and_rules_are_not_read(self) -> None:
        book = book_of(
            '<h1 align="center">The <b>Pro</b>ject</h1>\n\n<div>Launch on <em>Friday</em>.<br>Bring\n'
            "food &amp; drinks. See https://www.example.com/plan.</div>\n\n---\n\nShown."
        )
        self.assertEqual(
            [(s.text, s.kind, s.block) for s in book.sentences],
            [
                ("The Project", K.PROSE, 0),
                ("Launch on Friday.", K.PROSE, 1),
                ("Bring food & drinks.", K.PROSE, 1),
                ("See example.com.", K.PROSE, 1),
                ("Shown.", K.PROSE, 2),
            ],
        )

    def test_an_html_pre_or_textarea_is_announced_and_shown_as_code(self) -> None:
        pre = "<pre><code>pip install ready-agent\nexport OPENAI_API_KEY=sk-x\nfor i in range(3): print(i)</code></pre>"
        textarea = '<TEXTAREA rows="2">\nFirst note. Second note.\n</TEXTAREA>'
        book = book_of(
            f"Before.\n\n{pre}\n\n{textarea}\n\n<!-- not read. -->\n\n- Install:\n\n  <pre>pip install x</pre>"
        )
        self.assertEqual(
            [(s.text, s.kind, s.display) for s in book.sentences],
            [
                ("Before.", K.PROSE, "Before."),
                (CODE_ANNOUNCEMENT, K.CODE, pre),
                (CODE_ANNOUNCEMENT, K.CODE, textarea),
                ("Install:", K.LIST_ITEM, "Install:"),
                (CODE_ANNOUNCEMENT, K.CODE, "<pre>pip install x</pre>"),  # without the list item's indentation
            ],
        )

    def test_code_in_an_html_block_is_announced_and_its_other_text_read_in_order(self) -> None:
        wrapped = '<div class="highlight"><pre>pip install x\nexport OPENAI_API_KEY=sk-xxxx</pre></div>'
        self.assertEqual(
            [(s.text, s.kind, s.display) for s in book_of(wrapped).sentences], [(CODE_ANNOUNCEMENT, K.CODE, wrapped)]
        )
        mixed = "<p>Run this:</p><pre>  x = 1\n  y = 2</pre> and then the prose goes on."
        self.assertEqual(
            [(s.text, s.kind, s.display) for s in book_of(mixed).sentences],
            [
                ("Run this:", K.PROSE, "Run this:"),
                (CODE_ANNOUNCEMENT, K.CODE, "x = 1\ny = 2"),
                ("and then the prose goes on.", K.PROSE, "and then the prose goes on."),
            ],
        )
        many = 50_000
        started = time.perf_counter()  # each end tag takes the same time, however deep the code
        book_of("<div>" + "<pre>" * many + "x" + "</textarea>" * many + "</pre>" * many + "</div>")
        self.assertLess(time.perf_counter() - started, 2.0)
        mismatched = "<p>Intro.</p><pre>a</textarea>b and c</pre> end."  # a browser ignores the </textarea>
        self.assertEqual(
            [(s.text, s.kind) for s in book_of(mismatched).sentences],
            [("Intro.", K.PROSE), (CODE_ANNOUNCEMENT, K.CODE), ("end.", K.PROSE)],
        )

    def test_an_html_table_is_announced_and_shown_as_a_table(self) -> None:
        table = (
            "<table>\n<thead><tr><th>Name</th><th>Age</th></tr></thead>\n"
            "<tbody><tr><td>Ann</td><td>3</td></tr><tr><td>Bob</td><td>4</td></tr></tbody>\n</table>"
        )
        (sentence,) = book_of(table).sentences
        self.assertEqual(
            (sentence.text, sentence.kind, sentence.display), ("A table with 2 rows, shown on screen.", K.TABLE, table)
        )
        for html, rows in (
            ('<TABLE border="1"><tr><th>Revenue</th></tr><tr><td>12</td></tr></TABLE>', 1),  # a header row of <th>
            ("<table><tr><th>Name</th></tr><tr><th>Age</th></tr></table>", 2),  # headers only
        ):
            with self.subTest(html):
                self.assertEqual(
                    book_of(html).sentences[0].text,
                    f"A table with {rows} {'row' if rows == 1 else 'rows'}, shown on screen.",
                )
        self.assertEqual([s.text for s in book_of("<table>Not a real table.</table>").sentences], ["Not a real table."])

    def test_html_without_visible_text_adds_nothing(self) -> None:
        book = book_of(
            "<!-- a note to the editor -->\n\n<script>alert('hi. there.')</script>\n\n<style>p { x: 1 }</style>\n\n"
            '<p align="center"><img src="logo.png" alt="Logo"></p>\n\n<p>Kept <del>old words</del>here.</p>'
        )
        self.assertEqual([s.text for s in book.sentences], ["Kept here."])

    def test_an_html_block_in_a_list_item_is_part_of_the_item(self) -> None:
        book = book_of("- First words.\n\n  <p>More words.</p>")
        self.assertEqual(
            [(s.text, s.kind, s.block) for s in book.sentences],
            [("First words.", K.LIST_ITEM, 0), ("More words.", K.LIST_ITEM, 0)],
        )

    def test_inline_markup_nests_no_deeper_than_commonmark_lets_it(self) -> None:
        # markdown-it gives up on a link behind exactly maxNesting + 1 brackets: inline markup stops
        # at commonmark's own depth, while blocks go deeper, so unclosed brackets cost what they cost there
        brackets = "[" * (MAX_INLINE_NESTING + 1)
        self.assertEqual(book_of(f"{brackets}foo](https://x.y)").sentences[0].text, f"{brackets}foo](x.y)")
        self.assertEqual(book_of(f"{brackets[1:]}foo](https://x.y)").sentences[0].text, f"{brackets[2:]}foo")

    def test_text_after_a_deeply_nested_list_is_still_read(self) -> None:
        for depth in (10, 30):
            with self.subTest(depth=depth):
                nested = "\n".join("  " * level + f"- Level {level}." for level in range(depth))
                book = book_of(f"{nested}\n\nAfter the list.\n\n# Chapter Two\n\nIt was a dark night.")
                self.assertEqual(
                    [s.text for s in book.sentences][depth - 1 :],
                    [f"Level {depth - 1}.", "After the list.", "Chapter Two", "It was a dark night."],
                )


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


def words(count: int, *, start: int = 0) -> list[str]:
    return [f"w{n}" for n in range(start, start + count)]


class LongSentenceTests(unittest.TestCase):
    def test_a_long_sentence_is_cut_at_its_last_clause_boundary_within_the_cap(self) -> None:
        first = [*words(9), "w9,", *words(19, start=10), "w29;"]  # the last boundary in the first 50 words
        second = [*words(20, start=30), "\u2014"]  # a dash between spaces
        rest = words(40, start=51)  # no boundary, and short enough
        pieces = split_sentences(" ".join([*first, *second, *rest]))
        self.assertEqual([piece.split() for piece in pieces], [first, second, rest])

    def test_a_long_sentence_without_clause_boundaries_is_cut_at_the_cap(self) -> None:
        pieces = split_sentences(" ".join(words(2 * MAX_SENTENCE_WORDS + 20)))
        self.assertEqual([len(piece.split()) for piece in pieces], [MAX_SENTENCE_WORDS, MAX_SENTENCE_WORDS, 20])

    def test_no_piece_is_shorter_than_the_minimum(self) -> None:
        text = " ".join([*words(MAX_SENTENCE_WORDS - 1), "comma,", "w"])  # one word over the cap
        lengths = [len(piece.split()) for piece in split_sentences(text)]
        self.assertEqual(lengths, [MAX_SENTENCE_WORDS + 1 - MIN_PIECE_WORDS, MIN_PIECE_WORDS])
        late_comma = " ".join([*words(5), "w5,", *words(MAX_SENTENCE_WORDS, start=6)])  # too early to cut there
        self.assertEqual([len(piece.split()) for piece in split_sentences(late_comma)], [44, 12])

    def test_a_sentence_within_the_cap_stays_whole(self) -> None:
        sentence = " ".join(words(MAX_SENTENCE_WORDS - 2)) + ", the end."  # as many words as the cap
        self.assertEqual(split_sentences(sentence), [sentence])

    def test_each_piece_is_a_sentence_of_the_paragraph_that_reads_as_the_original(self) -> None:
        long = " ".join(words(120)) + "."
        book = book_of(f"Short one. {long} Last one.")
        self.assertEqual([s.index for s in book.sentences], list(range(5)))
        self.assertEqual({s.block for s in book.sentences}, {0})
        self.assertEqual(" ".join(s.display for s in book.sentences[1:4]), long)
        self.assertEqual(" ".join(s.text for s in book.sentences), f"Short one. {long} Last one.")

    def test_a_long_heading_is_spoken_in_pieces_and_kept_whole_in_the_heading_path(self) -> None:
        title = " ".join(words(70))
        book = book_of(f"# {title}\n\nBody.")
        self.assertEqual([s.kind for s in book.sentences], [K.HEADING, K.HEADING, K.PROSE])
        self.assertEqual(" ".join(s.text for s in book.sentences[:2]), title)
        self.assertEqual(book.sentences[2].heading_path, (title,))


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

    def test_a_book_is_abandoned_once_cancelled_is_set(self) -> None:
        documents = [Document(doc_id="d", title="t", markdown="One. Two.\n\nThree.")]
        cancelled = threading.Event()
        self.assertEqual(len(build_book(documents, cancelled=cancelled)), 3)
        cancelled.set()
        with self.assertRaises(BookAbandoned):
            build_book(documents, cancelled=cancelled)


if __name__ == "__main__":
    unittest.main()
