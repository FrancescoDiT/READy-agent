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
# i to xxxix in lower case, as a book numbers its front matter ("IV" is rather a chapter's number)
_ROMAN_PAGE: Final = r"(?=[ivx])x{0,3}(?:ix|iv|v?i{0,3})"
_PAGE_NUMBER: Final = re.compile(
    rf"(?:(?i:page)\s+)?[-\u2013\u2014(\[]?\s*(?:\d{{1,4}}|{_ROMAN_PAGE})\s*[-\u2013\u2014)\]]?"  # "- 12 -", "(iv)"
    r"(?:\s*(?i:of|/)\s*\d{1,4})?"  # "Page 12 of 40", "12/40"
)
_NUMBER: Final = re.compile(r"\d+")
_PAGE_DIGITS: Final = 4  # a longer number never counts pages
_MAX_NUMBERS: Final = 3  # past this, one number at a time moves with the page (not all 2**n mixes)
_WORD: Final = re.compile(r"[^\W\d_]+")
_PAGE_WORDS: Final = frozenset({"page", "pages", "p", "pp", "pg"})
_SENTENCE_END: Final = re.compile(r"[.!?:;\"'\u201d\u2019)\]]$")
_ENDS_SENTENCE: Final = re.compile(r"[.!?:;][\"'\u201d\u2019)\]]*$")  # a dash or a number may follow it
_HYPHENATED: Final = re.compile(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-z])")
_BULLET: Final = re.compile(r"[•◦▪●‣∙·*]\s+(?=\S)")
_DASH: Final = re.compile(r"[\u2013-]\s+(?=\S)")  # a bullet, or a dash in a sentence wrapped before it
_NUMBERED: Final = re.compile(r"((\d{1,3})[.)])\s+(?=\S)")
# a line that ends with the abbreviation of a reference ("see Fig.", "in Eq.") goes on with its number
_REFERENCE: Final = re.compile(r"\b(?:[Ff]igs?|[Ee]qs?|Arts?|Secs?|Chap|Ch|Nos?|Vols?|pp?|Refs?|Para|cf|Thm|Def)\.$")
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
    item (a line starting with a bullet, a dash or a number: see _list_item) keeps a line of its
    own, set apart from the prose by a blank line so that markdown reads it as a list; the text
    itself is escaped, and lines drawn with characters (rules) are dropped."""
    blocks: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        # a block's items as (list marker, their lines), joined once: "" marks prose
        groups: list[list[tuple[str, list[str]]]] = []
        lines = [line for raw in paragraph.split("\n") if (line := " ".join(raw.split())) and not _RULE.fullmatch(line)]
        last_number: int | None = None  # the number of the last numbered item of the list going on
        for position, (line, next_number) in enumerate(zip(lines, _next_numbers(lines), strict=True)):
            in_list = bool(groups) and bool(groups[-1][0][0])
            marker, words = _list_item(
                line,
                after=lines[position - 1] if position else "",
                following=lines[position + 1] if position + 1 < len(lines) else "",
                next_number=next_number,
                item=groups[-1][-1] if in_list else None,
                last_number=last_number,
            )
            if not marker and groups:
                groups[-1][-1][1].append(words)  # a wrapped line of the prose or the list item above
            elif marker and in_list:
                groups[-1].append((marker, [words]))  # the next item of the same list
            else:
                groups.append([(marker, [words])])
                last_number = None
            if marker and (number := _item_number(marker)) is not None:
                last_number = number
        blocks.extend(
            "\n".join(marker + escape_markdown(" ".join(item_lines)) for marker, item_lines in group)
            for group in groups
        )
    return "\n\n".join(blocks)


def _list_item(
    line: str,
    *,
    after: str,
    following: str,
    next_number: int | None,
    item: tuple[str, list[str]] | None,
    last_number: int | None,
) -> tuple[str, str]:
    """(markdown list marker, text) of a list item, ("", line) for prose. `after` and `following`
    are the lines around it in the paragraph ("" for none), and `next_number` the number the next
    numbered line after it starts with; `item` is the list item the line before belongs to, as
    (marker, lines), None outside a list; `last_number` is that list's last number, if any.

    A bullet always starts an item. A dash or a number may also be prose wrapped before it ("met
    on Monday and\\n- after a long debate", "shown in Figure\\n3. They"), which must be read as
    written, so it starts an item only where a list can start or goes on:
    - at the start of a paragraph, or after a line that ends a sentence (or with ":" or ";"); for a
      number, not with a reference ("see Fig.\\n3. The data"; see _REFERENCE), unless the next
      numbered line counts on from it;
    - before more of the same list: a dash right before a dash, "1." before a "2." (prose is
      seldom wrapped twice so);
    - in a list: a dash anywhere (its items often end without punctuation, and wrap), a number
      after the item numbered one less (see _goes_on).
    What prose this still reads as a list loses the dash or the number in speech."""
    if bullet := _BULLET.match(line):
        return "- ", line[bullet.end() :]
    opens = not after or _ENDS_SENTENCE.search(after) is not None
    if dash := _DASH.match(line):
        if opens or item is not None or (following[:1] == line[:1] and _DASH.match(following)):
            return "- ", line[dash.end() :]
        return "", line
    if number := _NUMBERED.match(line):
        text, n = line[number.end() :], int(number[2])
        if (opens and (next_number == n + 1 or not _REFERENCE.search(after))) or (n == 1 and next_number == 2):
            return f"{number[1]} ", text
        if _goes_on(item, last_number, n, text, next_number):
            return f"{number[1]} ", text
    return "", line


def _next_numbers(lines: Sequence[str]) -> list[int | None]:
    """For each line, the number of the next line after it that starts as a numbered item does
    ("3. Bake it" is 3), None if no later line does."""
    found: list[int | None] = []
    upcoming: int | None = None
    for line in reversed(lines):
        found.append(upcoming)
        if number := _NUMBERED.match(line):
            upcoming = int(number[2])
    return found[::-1]


def _goes_on(
    item: tuple[str, list[str]] | None, last_number: int | None, number: int, text: str, next_number: int | None
) -> bool:
    """Whether item `number`, starting with `text`, goes on with a list (the steps of a procedure,
    a table of contents) whose last item is `item` and whose last number is `last_number`: its
    number counts on, and the line is not the rest of a sentence wrapped before a number ("as in
    step\\n2. of the guide"). It is not when the item above took one line, when `text` does not
    start in lower case, when the next numbered line counts on from it, or when the list has
    counted on before (item 3 and later)."""
    if item is None or last_number != number - 1:
        return False
    return len(item[1]) == 1 or not text[:1].islower() or next_number == number + 1 or number > 2


def _item_number(marker: str) -> int | None:
    """The number of a numbered item's marker ("12. " is 12), None for a bullet or for prose."""
    return int(marker[:-2]) if marker[:1].isdigit() else None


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
