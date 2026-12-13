"""Unit tests of the text cleanup: running lines, hyphenation, wrapped lines, and the escaping that
makes plain text and PDF text read as written."""

import unittest

from ready_agent.text.book import Document
from ready_agent.text.cleanup import (
    clean_pdf_text,
    drop_running_lines,
    escape_markdown,
    join_hyphenated,
    join_pages,
    merge_wrapped_lines,
    normalise_newlines,
    plain_text_markdown,
)
from ready_agent.text.speech import build_book


def read(markdown: str) -> list[tuple[str, str]]:
    """What READy reads of `markdown`: (sentence, kind)."""
    return [(s.text, s.kind.value) for s in build_book([Document(doc_id="d", title="t", markdown=markdown)]).sentences]


# what markitdown makes of a three-page PDF: a form feed ends every page
PDF_TEXT = (
    "ACME Report - Confidential\n\nChapter One\n\nThe first paragraph wraps across\nlines, and the infor-\n"
    "mation is hyphenated.\n\nA short second paragraph.\n\n1\n\n\f"
    "ACME Report - Confidential\n\nThe third paragraph sits on the second page and\nwraps too.\n\n2\n\n\f"
    "ACME Report - Confidential\n\nThe last page.\n\n3\n\n"
)


class RunningLinesTests(unittest.TestCase):
    def test_headers_repeated_on_every_page_and_page_numbers_are_dropped(self) -> None:
        pages = ["Report\nBody one.\n1", "Report\nBody two.\n2", "Report\nBody three.\n3"]
        self.assertEqual(drop_running_lines(pages), ["Body one.", "Body two.", "Body three."])

    def test_footers_that_differ_only_in_their_numbers_are_running(self) -> None:
        pages = [f"Body {word}.\nPage {n} of 3" for n, word in enumerate(("one", "two", "three"), start=1)]
        self.assertEqual(drop_running_lines(pages), ["Body one.", "Body two.", "Body three."])

    def test_a_repeated_line_inside_the_body_stays(self) -> None:
        words = ("one", "two", "three")
        pages = [f"Header\nOpening {w}.\nSee the summary.\nClosing {w}.\nFooter" for w in words]
        cleaned = drop_running_lines(pages)
        self.assertTrue(all("See the summary." in page for page in cleaned))
        self.assertTrue(all("Header" not in page and "Footer" not in page for page in cleaned))

    def test_a_single_page_keeps_its_lines_but_not_its_page_number(self) -> None:
        self.assertEqual(drop_running_lines(["Title\nBody.\n- 1 -"]), ["Title\nBody."])

    def test_a_header_with_the_page_number_in_it_is_running(self) -> None:
        pages = [
            f"{n} The Garden Book\nBody {word}." for n, word in zip((11, 12, 13), ("one", "two", "three"), strict=True)
        ]
        self.assertEqual(drop_running_lines(pages), ["Body one.", "Body two.", "Body three."])

    def test_a_running_line_with_many_numbers_is_still_running(self) -> None:
        pages = [
            f"Vol. 2, No. 4 (2024), pp. {n}\nBody {w}."
            for n, w in zip((11, 12, 13), ("one", "two", "three"), strict=True)
        ]
        self.assertEqual(drop_running_lines(pages), ["Body one.", "Body two.", "Body three."])

    def test_a_numbered_heading_on_every_page_stays(self) -> None:
        pages = [f"Exercise {n}\nSolve {w}.\n{n}" for n, w in zip((1, 2, 3), ("one", "two", "three"), strict=True)]
        self.assertEqual(
            drop_running_lines(pages), ["Exercise 1\nSolve one.", "Exercise 2\nSolve two.", "Exercise 3\nSolve three."]
        )

    def test_chapter_headings_at_the_top_of_their_pages_stay(self) -> None:
        # a chapter starts on every other page: its number changes, but not in step with the pages
        words = ("one", "two", "three")
        pages = []
        for chapter, word in enumerate(words, start=1):
            pages += [
                f"Chapter {chapter}\nIt starts with {word}.\n{2 * chapter - 1}",
                f"It ends with {word}.\n{2 * chapter}",
            ]
        self.assertEqual(
            drop_running_lines(pages),
            [
                text
                for n, w in enumerate(words, start=1)
                for text in (f"Chapter {n}\nIt starts with {w}.", f"It ends with {w}.")
            ],
        )


class JoinTests(unittest.TestCase):
    def test_a_word_broken_at_the_end_of_a_line_is_joined(self) -> None:
        self.assertEqual(join_hyphenated("the infor-\nmation is"), "the information is")

    def test_a_hyphen_before_a_capital_or_a_digit_stays(self) -> None:
        self.assertEqual(join_hyphenated("New-\nYork and COVID-\n19"), "New-\nYork and COVID-\n19")

    def test_a_page_that_stops_mid_sentence_continues_on_the_next(self) -> None:
        self.assertEqual(
            join_pages(["It goes on", "and ends here.", "New page."]), "It goes on\nand ends here.\n\nNew page."
        )

    def test_empty_pages_are_skipped(self) -> None:
        self.assertEqual(join_pages(["One.", "  \n", "Two."]), "One.\n\nTwo.")


class MergeWrappedLinesTests(unittest.TestCase):
    def test_wrapped_lines_become_one_paragraph_and_blank_lines_separate_paragraphs(self) -> None:
        text = "A paragraph that\nwraps   over\nthree lines.\n\nAnother one."
        self.assertEqual(merge_wrapped_lines(text), "A paragraph that wraps over three lines.\n\nAnother one.")

    def test_bullets_become_markdown_list_items_set_apart_from_prose(self) -> None:
        text = "Shopping:\n• apples and\npears\n• bread\n1. first\n2) second"
        self.assertEqual(merge_wrapped_lines(text), "Shopping:\n\n- apples and pears\n- bread\n1. first\n2) second")

    def test_lines_drawn_with_characters_are_dropped(self) -> None:
        self.assertEqual(merge_wrapped_lines("Above.\n---------\nBelow."), "Above. Below.")


class CleanPdfTextTests(unittest.TestCase):
    def test_markitdown_pdf_output_becomes_clean_paragraphs(self) -> None:
        self.assertEqual(
            clean_pdf_text(PDF_TEXT),
            "Chapter One\n\nThe first paragraph wraps across lines, and the information is hyphenated.\n\n"
            "A short second paragraph.\n\nThe third paragraph sits on the second page and wraps too.\n\nThe last page.",
        )

    def test_ligatures_soft_hyphens_and_no_break_spaces_are_replaced(self) -> None:
        self.assertEqual(clean_pdf_text("The \ufb01nal e\u00adval\u00a0run."), "The final eval run.")


class EscapeTests(unittest.TestCase):
    def test_every_character_that_could_start_markup_is_escaped(self) -> None:
        self.assertEqual(
            escape_markdown("a\\b `c` *d* _e_ [f] <g> &h; i|j ~~k~~"),
            r"a\\b \`c\` \*d\* \_e\_ \[f\] \<g> \&h; i\|j \~\~k\~\~",
        )
        for line, escaped in (
            ("# x", r"\# x"),
            ("> x", r"\> x"),
            ("- x", r"\- x"),
            ("+ x", r"\+ x"),
            ("===", r"\==="),
            ("~~~", r"\~\~\~"),
            ("12. x", r"12\. x"),
            ("3) x", r"3\) x"),
            ("a - b # c", "a - b # c"),
        ):
            with self.subTest(line):
                self.assertEqual(escape_markdown(line), escaped)

    def test_plain_text_that_looks_like_markup_is_read_as_written(self) -> None:
        lines = [
            "Use vector<int> for the list.",
            "Compute 5*3*2 to get *thirty*.",
            "# of items is 3.",
            "> quoted reply.",
            "A & B &amp; C, `code` and [a](b).",
            "1984) was a good year.",
        ]
        self.assertEqual(read(plain_text_markdown("\n\n".join(lines))), [(line, "prose") for line in lines])

    def test_the_list_items_of_plain_text_stay_list_items(self) -> None:
        markdown = plain_text_markdown("Shopping:\n- milk <2%>\n* bread\n+ jam\n\n1) eggs\n2) *flour*")
        self.assertEqual(
            read(markdown),
            [("Shopping:", "prose")]
            + [(item, "list_item") for item in ("milk <2%>", "bread", "jam", "eggs", "*flour*")],
        )

    def test_pdf_text_that_looks_like_markup_is_read_as_written(self) -> None:
        text = "# of items is\n5*3 <b>.\n\n• a_b_c\n2. [x](y)"
        self.assertEqual(
            read(clean_pdf_text(text)),
            [("# of items is 5*3 <b>.", "prose"), ("a_b_c", "list_item"), ("[x](y)", "list_item")],
        )


class PlainTextTests(unittest.TestCase):
    def test_newlines_are_normalised(self) -> None:
        self.assertEqual(normalise_newlines("a\r\nb\rc\0"), "a\nb\nc\ufffd")

    def test_indented_plain_text_is_not_read_as_code(self) -> None:
        self.assertEqual(plain_text_markdown("    Indented.\r\n\tTabbed."), "Indented.\nTabbed.")


if __name__ == "__main__":
    unittest.main()
