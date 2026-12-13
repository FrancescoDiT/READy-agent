"""Pure functions that turn extracted text into markdown that reads as the text.

A PDF's text comes page by page (extract.py puts a form feed between pages), with the line breaks
of the page layout: a running header and a page number on every page, words hyphenated at the end
of a line, and paragraphs wrapped into lines. Read aloud as it is, every page would announce its
header and its number, and a hyphenated word would be spoken as two.

Plain text and a PDF's text are not markdown: "vector<int>" would lose "<int>" as inline HTML,
"5*3*2" its asterisks as emphasis, and a line starting with "#" would become a heading. So their
text is escaped, and only the structure the cleanup means is markdown: paragraphs and list items."""

import re
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from itertools import product
from typing import Final

PAGE_BREAK: Final = "\f"  # between the pages of a PDF's text
EDGE_LINES: Final = 3  # how deep, from the top and from the bottom of a page, headers and footers reach
REPEATS: Final = 3  # a line at the edge of this many pages (or of every page, if fewer) is running

_CHARACTERS: Final = str.maketrans(
    {
        "ﬀ": "ff",  # typographic ligatures: a speech engine does not know them
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "\u00ad": None,  # soft hyphen: invisible, marks where a word may break
        "\u00a0": " ",  # no-break space
    }
)
_PAGE_NUMBER: Final = re.compile(
    r"(?i)(?:page\s+)?[-\u2013\u2014(\[]?\s*\d{1,4}\s*[-\u2013\u2014)\]]?"  # "12", "- 12 -", "(12)", "Page 12"
    r"(?:\s*(?:of|/)\s*\d{1,4})?"  # "12 of 40", "12/40"
)
_NUMBER: Final = re.compile(r"\d+")
_PAGE_DIGITS: Final = 4  # a longer number never counts pages
_MAX_NUMBERS: Final = 3  # past this, one number at a time moves with the page (not all 2**n mixes)
_WORD: Final = re.compile(r"[^\W\d_]+")
_PAGE_WORDS: Final = frozenset({"page", "pages", "p", "pp", "pg"})
_SENTENCE_END: Final = re.compile(r"[.!?:;\"'\u201d\u2019)\]]$")
_HYPHENATED: Final = re.compile(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-z])")
_BULLET: Final = re.compile(r"[•◦▪●‣∙·*\u2013-]\s+(?=\S)")
_NUMBERED: Final = re.compile(r"(\d{1,3}[.)])\s+(?=\S)")
_TEXT_ITEM: Final = re.compile(r"([-*+]|\d{1,3}[.)])[ \t]+(?=\S)")  # a list item as markdown reads one
_INLINE_MARKUP: Final = re.compile(r"[\\`*_~\[\]<&|]")  # emphasis, strikethrough, code, links, HTML, entities, cells
_LEADING_MARKUP: Final = re.compile(r"^([ \t]*)([#>+=~-])")  # a heading, quote, list, rule or fence
_LEADING_NUMBER: Final = re.compile(r"^([ \t]*\d{1,9})([.)])")  # an ordered list item
_RULE: Final = re.compile(r"[-_=*.·•\s]{3,}")  # a line drawn with characters
_PARAGRAPH_BREAK: Final = re.compile(r"\n[ \t]*\n")


def normalise_newlines(text: str) -> str:
    """Line breaks as markdown-it reads them (\\r\\n and \\r become \\n, NUL becomes U+FFFD), so that
    the line numbers of its tokens index `text.split("\\n")`."""
    return re.sub(r"\r\n?", "\n", text).replace("\0", "�")


def escape_markdown(text: str) -> str:
    """One line of text as markdown that reads as exactly this text: every character that could
    start markup is backslash-escaped, anywhere in the line or, for block markup, at its start."""
    escaped = _INLINE_MARKUP.sub(r"\\\g<0>", text)
    return _LEADING_NUMBER.sub(r"\1\\\2", _LEADING_MARKUP.sub(r"\1\\\2", escaped))


def plain_text_markdown(text: str) -> str:
    """Plain text as markdown that reads as the text: blank lines still separate paragraphs and a
    line starting with "-", "*", "+" or "1." is a list item, as plain text writes them; the rest is
    escaped. Lines lose their indentation, which markdown would read as a code block (a paragraph
    indented by four spaces is common in plain text, and is no code)."""
    lines: list[str] = []
    for raw in normalise_newlines(text).split("\n"):
        line = raw.strip()
        if item := _TEXT_ITEM.match(line):
            lines.append(f"{item[1]} {escape_markdown(line[item.end() :])}")
        else:
            lines.append(escape_markdown(line))
    return "\n".join(lines)


def clean_pdf_text(text: str) -> str:
    """The text of a PDF, its pages separated by PAGE_BREAK, as markdown that reads as the text:
    running headers, footers and page numbers dropped, hyphenated line breaks joined, wrapped lines
    merged into paragraphs and list items."""
    pages = normalise_newlines(text).translate(_CHARACTERS).split(PAGE_BREAK)
    return merge_wrapped_lines(join_hyphenated(join_pages(drop_running_lines(pages))))


def drop_running_lines(pages: Sequence[str], *, edge: int = EDGE_LINES) -> list[str]:
    """Remove running headers and footers: lines near the top or the bottom of a page that repeat
    near the edges of other pages, word for word or with numbers that count the pages ("Page 3 of
    9" on one page, "Page 4 of 9" on the next), and bare page numbers. A number that changes out of
    step with the pages keeps its line: "Chapter 2" at the top of a page is a heading, even when
    every chapter starts at the top of a page. Lines are removed from a page's edge inwards and
    only up to the first line of body text, so a repeated sentence inside the body stays."""
    split = [page.split("\n") for page in pages]
    seen = Counter(
        form
        for page, lines in enumerate(split)
        for form in {f for line in _edges(lines, edge) for f in _forms(line, page)}
    )
    needed = min(REPEATS, len(split))
    repeated = {form for form, pages_seen in seen.items() if pages_seen >= needed} if len(split) > 1 else set()

    def running(page: int, line: str) -> bool:
        return not repeated.isdisjoint(_forms(line, page)) or _PAGE_NUMBER.fullmatch(line.strip()) is not None

    return ["\n".join(_trim(lines, partial(running, page), edge)) for page, lines in enumerate(split)]


def join_pages(pages: Sequence[str]) -> str:
    """One text from the pages. A page that stops mid-sentence, followed by a page that goes on in
    lower case, continues the same paragraph; any other page break is a paragraph break."""
    parts: list[str] = []
    for page in pages:
        body = page.strip("\n")
        if not body.strip():
            continue
        if parts:
            parts.append("\n" if _continues(parts[-1], body) else "\n\n")
        parts.append(body)
    return "".join(parts)


def join_hyphenated(text: str) -> str:
    """Join a word broken by a hyphen at the end of a line: "infor-\\nmation" -> "information". A
    compound word broken at its own hyphen ("well-\\nknown") is joined too: the text alone cannot
    tell the two apart, and a broken word is far more common."""
    return _HYPHENATED.sub("", text)


def merge_wrapped_lines(text: str) -> str:
    """Rejoin the lines of each paragraph (a blank line separates paragraphs) as markdown. A list
    item (a bullet or a number at the start of a line) keeps a line of its own, set apart from the
    prose by a blank line so that markdown reads it as a list; the text itself is escaped, and
    lines drawn with characters (rules) are dropped."""
    blocks: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        groups: list[list[tuple[str, str]]] = []  # a block's lines as (list marker, text); "" marks prose
        for raw in paragraph.split("\n"):
            line = " ".join(raw.split())
            if not line or _RULE.fullmatch(line):
                continue
            marker, words = _list_item(line)
            if not marker and groups:
                last, before = groups[-1][-1]
                groups[-1][-1] = (last, f"{before} {words}")  # a wrapped line of the prose or the list item above
            elif marker and groups and groups[-1][0][0]:
                groups[-1].append((marker, words))  # the next item of the same list
            else:
                groups.append([(marker, words)])
        blocks.extend("\n".join(marker + escape_markdown(words) for marker, words in group) for group in groups)
    return "\n\n".join(blocks)


def _list_item(line: str) -> tuple[str, str]:
    """(markdown list marker, text) of a list item, ("", line) for prose."""
    if bullet := _BULLET.match(line):
        return "- ", line[bullet.end() :]
    if number := _NUMBERED.match(line):
        return f"{number[1]} ", line[number.end() :]
    return "", line


def _forms(line: str, page: int) -> set[str]:
    """The forms in which `line`, at the edge of page `page`, can repeat on other pages: each of its
    numbers either as it is or relative to the page, as a page number moves with the page. "Page 3
    of 9" on page 2 and "Page 4 of 9" on page 3 share a form: the first number one more than the
    page, then "of 9". The NULs around a relative number cannot occur in text (normalise_newlines
    replaces them)."""
    text = " ".join(line.lower().split())
    numbers = _NUMBER.findall(text)
    between = _NUMBER.split(text)
    if not numbers or not _counts_pages(between):
        return {text}
    if len(numbers) <= _MAX_NUMBERS:
        mixes = product((False, True), repeat=len(numbers))
    else:
        mixes = (tuple(i == moving for i in range(len(numbers))) for moving in range(-1, len(numbers)))
    forms: set[str] = set()
    for relative in mixes:
        parts = [between[0]]
        for number, moves, after in zip(numbers, relative, between[1:], strict=True):
            parts += (f"\0{int(number) - page}\0" if moves and len(number) <= _PAGE_DIGITS else number, after)
        forms.add("".join(parts))
    return forms


def _counts_pages(between: Sequence[str]) -> bool:
    """Whether the words around a line's numbers can be a running line whose number counts the
    pages: a bare number, a page word ("Page 3", "p. 3"), or a running title ("11 The Garden
    Book"). One other word is a numbered heading ("Chapter 3", "Exercise 3"): when one starts
    every page, its number moves with the page too, and it must stay."""
    words = _WORD.findall(" ".join(between))
    return len(words) != 1 or words[0] in _PAGE_WORDS


def _filled(lines: Sequence[str]) -> list[int]:
    return [position for position, line in enumerate(lines) if line.strip()]


def _edges(lines: Sequence[str], edge: int) -> list[str]:
    filled = _filled(lines)
    return [lines[position] for position in {*filled[:edge], *filled[-edge:]}]


def _trim(lines: list[str], running: Callable[[str], bool], edge: int) -> list[str]:
    filled = _filled(lines)
    dropped: set[int] = set()
    for position in filled[:edge]:
        if not running(lines[position]):
            break
        dropped.add(position)
    for position in reversed(filled[-edge:]):
        if position in dropped or not running(lines[position]):
            break
        dropped.add(position)
    return [line for position, line in enumerate(lines) if position not in dropped]


def _continues(before: str, after: str) -> bool:
    return not _SENTENCE_END.search(before.rstrip()) and after.lstrip()[:1].islower()
