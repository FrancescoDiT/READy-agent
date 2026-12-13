"""Pure functions that tidy extracted text before it is read as markdown.

markitdown gives a PDF's text page by page, with a form feed between pages and the line breaks of
the page layout: a running header and a page number on every page, words hyphenated at the end of
a line, and paragraphs wrapped into lines. Read aloud as it is, every page would announce its
header and its number, and a hyphenated word would be spoken as two."""

import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Final

PAGE_BREAK: Final = "\f"  # pdfminer ends every page with a form feed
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
_SENTENCE_END: Final = re.compile(r"[.!?:;\"'\u201d\u2019)\]]$")
_HYPHENATED: Final = re.compile(r"(?<=[^\W\d_])-[ \t]*\n[ \t]*(?=[a-z])")
_BULLET: Final = re.compile(r"[•◦▪●‣∙·*\u2013-]\s+(?=\S)")
_NUMBERED: Final = re.compile(r"\d{1,3}[.)]\s+\S")
_RULE: Final = re.compile(r"[-_=*.·•\s]{3,}")  # a line drawn with characters
_PARAGRAPH_BREAK: Final = re.compile(r"\n[ \t]*\n")


def normalise_newlines(text: str) -> str:
    """Line breaks as markdown-it reads them (\\r\\n and \\r become \\n, NUL becomes U+FFFD), so that
    the line numbers of its tokens index `text.split("\\n")`."""
    return re.sub(r"\r\n?", "\n", text).replace("\0", "�")


def plain_text_markdown(text: str) -> str:
    """Plain text as markdown: lines lose their indentation, which markdown would read as a code
    block (a paragraph indented by four spaces is common in plain text, and is no code)."""
    return "\n".join(line.lstrip() for line in normalise_newlines(text).split("\n"))


def clean_pdf_text(text: str) -> str:
    """The text of a PDF as markdown paragraphs: running headers, footers and page numbers
    dropped, hyphenated line breaks joined, wrapped lines merged into paragraphs."""
    pages = normalise_newlines(text).translate(_CHARACTERS).split(PAGE_BREAK)
    return merge_wrapped_lines(join_hyphenated(join_pages(drop_running_lines(pages))))


def drop_running_lines(pages: Sequence[str], *, edge: int = EDGE_LINES) -> list[str]:
    """Remove running headers and footers: lines near the top or the bottom of a page that repeat
    near the edges of other pages (digits aside, so "Page 3 of 9" matches "Page 4 of 9"), and bare
    page numbers. Lines are removed from a page's edge inwards and only up to the first line of
    body text, so a repeated sentence inside the body stays."""
    split = [page.split("\n") for page in pages]
    seen = Counter(signature for lines in split for signature in {_signature(line) for line in _edges(lines, edge)})
    needed = min(REPEATS, len(split))
    repeated = (
        {signature for signature, pages_seen in seen.items() if pages_seen >= needed} if len(split) > 1 else set()
    )

    def running(line: str) -> bool:
        return _signature(line) in repeated or _PAGE_NUMBER.fullmatch(line.strip()) is not None

    return ["\n".join(_trim(lines, running, edge)) for lines in split]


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
    """Rejoin the lines of each paragraph (a blank line separates paragraphs). A list item (a
    bullet or a number at the start of a line) and a table row keep a line of their own, set apart
    from the prose by blank lines so that markdown reads them as a list and a table; lines drawn
    with characters (rules) are dropped."""
    blocks: list[str] = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        groups: list[tuple[str, list[str]]] = []  # (kind, lines): "prose", "item" or "table"
        for raw in paragraph.split("\n"):
            line = " ".join(raw.split())
            if not line or _RULE.fullmatch(line):
                continue
            kind, line = _line_kind(line)
            if kind == "prose" and groups and groups[-1][0] != "table":
                lines = groups[-1][1]
                lines[-1] = f"{lines[-1]} {line}"  # a wrapped line of the prose or of the list item above
            elif groups and groups[-1][0] == kind and kind != "prose":
                groups[-1][1].append(line)
            else:
                groups.append((kind, [line]))
        blocks.extend("\n".join(lines) for _, lines in groups)
    return "\n\n".join(blocks)


def _line_kind(line: str) -> tuple[str, str]:
    if line.startswith("|"):
        return "table", line
    if bullet := _BULLET.match(line):
        return "item", "- " + line[bullet.end() :]
    if _NUMBERED.match(line):
        return "item", line
    return "prose", line


def _signature(line: str) -> str:
    return re.sub(r"\d+", "#", " ".join(line.lower().split()))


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
