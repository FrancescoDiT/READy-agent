"""Unit tests of the text cleanup: running lines, hyphenation, wrapped lines, and the escaping that
makes plain text and PDF text read as written."""

import time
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

    def test_lower_case_roman_page_numbers_of_the_front_matter_are_dropped(self) -> None:
        # the pages of a preface: a running header, a paragraph that runs on, a roman page number
        bodies = ("shadow garden\nletter", "letter stone\nalpha", "alpha river\nwindow", "river window\nlight")
        pages = [f"Preface\n\n{body}\n\n{roman}" for body, roman in zip(bodies, ("i", "ii", "iii", "iv"), strict=True)]
        pages.append("The end of it.\n\nv")
        self.assertEqual(
            clean_pdf_text("\f".join(pages)),
            " ".join(body.replace("\n", " ") for body in bodies) + "\n\nThe end of it.",
        )
        for line in ("ii", "- iv -", "(ix)", "Page xiv", "xxxix", "Page 12 of 40", "PAGE 3"):
            with self.subTest(line):
                self.assertEqual(drop_running_lines([f"Body.\n{line}"]), ["Body."])

    def test_upper_case_and_invalid_roman_numerals_stay(self) -> None:
        for line in ("IV", "XII", "iiii", "vx", "xl", "civic", "Page IV"):
            with self.subTest(line):
                self.assertEqual(drop_running_lines([f"Body.\n{line}"]), [f"Body.\n{line}"])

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
        text = "Shopping:\n• apples and\npears\n• bread.\n1. first\n2) second"
        self.assertEqual(merge_wrapped_lines(text), "Shopping:\n\n- apples and pears\n- bread.\n1. first\n2) second")

    def test_a_number_wrapped_into_a_sentence_stays_in_the_sentence(self) -> None:
        text = (
            "The results are shown in Figure\n3. They confirm the trend seen in the year\n2019. Funding came "
            "from grant number\n42) and the meeting was held on December\n12. Everyone came."
        )
        self.assertEqual(
            read(clean_pdf_text(text)),
            [
                ("The results are shown in Figure 3.", "prose"),
                ("They confirm the trend seen in the year 2019.", "prose"),
                ("Funding came from grant number 42) and the meeting was held on December 12.", "prose"),
                ("Everyone came.", "prose"),
            ],
        )
        steps = "1. Mix the flour\nwith the water.\n2) Knead it: \u201cslowly.\u201d\n3. Bake it."
        self.assertEqual(
            merge_wrapped_lines(steps),
            "1. Mix the flour with the water.\n2) Knead it: \u201cslowly.\u201d\n3. Bake it.",
        )

    def test_numbered_items_without_end_punctuation_are_items_when_their_numbers_count_on(self) -> None:
        battery = "To fit the battery:\n1. Open the lid\n2. Insert the battery\n3. Close the lid\n\nThen switch it on."
        self.assertEqual(
            read(clean_pdf_text(battery)),
            [
                ("To fit the battery:", "prose"),
                ("Open the lid", "list_item"),
                ("Insert the battery", "list_item"),
                ("Close the lid", "list_item"),
                ("Then switch it on.", "prose"),
            ],
        )
        contents = "1. Introduction\n2. Related work\n3. Methods\n4. Results"
        self.assertEqual(merge_wrapped_lines(contents), contents)
        self.assertEqual(
            [text for text, _ in read(clean_pdf_text(contents))], ["Introduction", "Related work", "Methods", "Results"]
        )
        # after a line without end punctuation, items whose numbers count on are a list
        self.assertEqual(
            merge_wrapped_lines("Steps\n1. Install\n2. Run\n3. Test"), "Steps\n\n1. Install\n2. Run\n3. Test"
        )
        # items that wrap, and start in lower case, a quote or a bracket
        for steps in (
            "1. open the lid of the\nbattery compartment\n2. insert the battery\n3. close the lid",
            "1. Open the lid of the\nbattery compartment\n2. \u201cInsert\u201d the battery\n3. (Optional) Close it",
            "1. open the lid of the\nbattery compartment\n2. insert the battery and\nthe cover\n3. close the lid",
        ):
            with self.subTest(steps):
                self.assertEqual(merge_wrapped_lines(steps).count("\n"), 2)  # three items
        # numbers after bullets, and a list after a sentence that ends with "no." or a reference
        self.assertEqual(merge_wrapped_lines("\u2022 Fruit\n1. apples\n2. pears"), "- Fruit\n1. apples\n2. pears")
        self.assertEqual(
            merge_wrapped_lines("The short answer is no.\n3. Bake the cake\n4. Let it cool"),
            "The short answer is no.\n\n3. Bake the cake\n4. Let it cool",
        )
        self.assertEqual(merge_wrapped_lines("as in Fig.\n1. Mix\n2. Bake"), "as in Fig.\n\n1. Mix\n2. Bake")
        # numbers wrapped into prose, even twice, or after a reference ending in a full stop
        for prose in (
            "Related work is reviewed in Section\n2. Our method is presented in Section\n3. Section 4 evaluates it.",
            "The tool 1) reads the file,\n2) parses it and\n3) writes the result.",
            "as shown in Fig.\n3. The data agree.",
            "\u2022 The error falls as the sample grows, as shown in Figure\n1. The trend holds for every model.",
            "pursuant to Art.\n5. The Member States agree.",
        ):
            with self.subTest(prose):
                self.assertNotIn("\n", merge_wrapped_lines(prose))
        # a number that does not count on, or that follows a wrapped line rather than an item, is prose
        self.assertEqual(
            merge_wrapped_lines("1. Read the warning in section\n3. Then open the lid"),
            "1. Read the warning in section 3. Then open the lid",
        )
        self.assertEqual(
            merge_wrapped_lines("1. Open the lid and, as in step\none, wait for step\n2. of the guide"),
            "1. Open the lid and, as in step one, wait for step 2. of the guide",
        )

    def test_a_dash_starts_a_list_item_only_where_a_list_can_start(self) -> None:
        dash = "\u2013"
        prose = f"The committee met on Monday and\n{dash} after a long debate {dash} approved the budget\nfor the year."
        sentence = (
            f"The committee met on Monday and {dash} after a long debate {dash} approved the budget for the year."
        )
        self.assertEqual(read(clean_pdf_text(prose)), [(sentence, "prose")])
        one = "The garden had three parts\n- the north bed, the south bed and the pond."
        self.assertEqual(
            merge_wrapped_lines(one), "The garden had three parts - the north bed, the south bed and the pond."
        )
        # two in a row are a list, even after a line without end punctuation
        goals = "Our goals\n- reduce the time it takes\n- read every format"
        self.assertEqual(merge_wrapped_lines(goals), "Our goals\n\n- reduce the time it takes\n- read every format")
        lists = f"Bring:\n- a hat\n- water\n\n{dash} first\n{dash} second\n\n• Fruit\n{dash} apples\n{dash} pears"
        self.assertEqual(
            merge_wrapped_lines(lists),
            "Bring:\n\n- a hat\n- water\n\n- first\n- second\n\n- Fruit\n- apples\n- pears",
        )

    def test_an_item_that_wraps_does_not_swallow_the_items_after_it(self) -> None:
        goals = (
            "Our goals for the year\n\n- reduce the time it takes to start by\nhalf on every supported device\n"
            "- read every document format the users asked for\n- keep the private log free of secrets"
        )
        self.assertEqual(
            merge_wrapped_lines(goals),
            "Our goals for the year\n\n- reduce the time it takes to start by half on every supported device\n"
            "- read every document format the users asked for\n- keep the private log free of secrets",
        )
        steps = "1. Open the lid of the\nbattery compartment\n2. Insert the battery\n3. Close the lid"
        self.assertEqual(
            merge_wrapped_lines(steps),
            "1. Open the lid of the battery compartment\n2. Insert the battery\n3. Close the lid",
        )
        nested = "1. Install the following\n- Python 3.14\n- uv\n2. Run the tests"
        self.assertEqual(merge_wrapped_lines(nested), "1. Install the following\n- Python 3.14\n- uv\n2. Run the tests")

    def test_merging_is_linear_in_the_length_of_a_paragraph(self) -> None:
        line = "the river ran past the old stone mill and on towards the sea under a grey sky"
        text = "\n".join([line] * 80_000)  # 6.2 MB in one paragraph: 3 s when each line copied the paragraph
        started = time.perf_counter()
        merged = merge_wrapped_lines(text)
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(merged, " ".join([line] * 80_000))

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
        text = "# of items is\n5*3 <b>.\n\n• a_b_c:\n2. [x](y)\n\nSee part\n2) of [x](y) now."
        self.assertEqual(
            read(clean_pdf_text(text)),
            [
                ("# of items is 5*3 <b>.", "prose"),
                ("a_b_c:", "list_item"),
                ("[x](y)", "list_item"),
                ("See part 2) of [x](y) now.", "prose"),
            ],
        )


class PlainTextTests(unittest.TestCase):
    def test_newlines_are_normalised(self) -> None:
        self.assertEqual(normalise_newlines("a\r\nb\rc\0"), "a\nb\nc\ufffd")

    def test_indented_plain_text_is_not_read_as_code(self) -> None:
        self.assertEqual(plain_text_markdown("    Indented.\r\n\tTabbed."), "Indented.\nTabbed.")


if __name__ == "__main__":
    unittest.main()
