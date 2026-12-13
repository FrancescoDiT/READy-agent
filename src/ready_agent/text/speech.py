"""Markdown to the sentences READy speaks: the Book.

The markdown-it token stream gives the structure (headings, paragraphs, list items, tables, code)
and sentencex splits the prose into sentences: it knows that "Dr." or "e.g." do not end one.
A sentence too long to speak in one go is cut into pieces, each a sentence of its own. Tables and
code are not read aloud: one sentence announces them, and the screen shows their markdown. An
HTML block reads as the text it shows, its code (<pre>, <textarea>) announced as code, and an HTML
table announced as a table."""

import re
import textwrap
import threading
from collections.abc import Hashable, Iterable, Iterator, Sequence
from functools import partial
from html.parser import HTMLParser
from itertools import accumulate
from typing import Final
from urllib.parse import urlsplit

import sentencex
from markdown_it import MarkdownIt
from markdown_it.rules_core import StateCore
from markdown_it.token import Token

from ready_agent.text.book import Book, Document, Sentence, SentenceKind
from ready_agent.text.cleanup import normalise_newlines

LANGUAGE: Final = "en"
CODE_ANNOUNCEMENT: Final = "A code block, shown on screen."
UNNAMED_LINK: Final = "a link"  # a URL whose site cannot be told
# a URL, without the punctuation of the sentence around it
URL: Final = re.compile(r"(?<![@\w.])(?:https?://|www\.)\S*[^\s.,;:!?)\]'\"]", re.IGNORECASE)  # not in a@www.x
_LINE_BREAK: Final = re.compile(r"<br\s*/?>", re.IGNORECASE)
_PUNCTUATION: Final = tuple(".,;:!?")
# how deep markdown-it descends into nested blocks: commonmark's own 20 drops everything after a
# list nested 10 deep, and this still keeps it far from Python's recursion limit
MAX_NESTING: Final = 100
# how deep inline markup nests: commonmark's own. The parser's work on unclosed brackets grows with
# it (a crafted run of them parses four times slower at 100), and no prose nests deeper
MAX_INLINE_NESTING: Final = 20
# sentencex is given at most this much of a paragraph at a time: on unmatched opening quotes its
# time grows with the square of its input, and a crafted paragraph would stall the ingestion
MAX_SEGMENT_CHARS: Final = 3_000
_HALF_SEGMENT: Final = MAX_SEGMENT_CHARS // 2  # the least a window moves on by
# a longer sentence is spoken in pieces: each is synthesised whole before it plays, within one
# turn, and a question resumes the reading at the start of the piece it interrupted
MAX_SENTENCE_WORDS: Final = 50
MIN_PIECE_WORDS: Final = 12  # a sentence is never cut into a piece shorter than this
_SENTENCE_BREAK: Final = re.compile(r"[.!?\u2026][\"'\u201d\u2019)\]]*\s")  # an end, closing quotes, a space
_SPACE: Final = re.compile(r"\s")
_PAIRED: Final = (("\u201c", "\u201d"), ("(", ")"), ("[", "]"))  # marks sentencex pairs ("'" is also an apostrophe)
_CLAUSE_END: Final = re.compile(r"[,;:][\"'\u201d\u2019)\]]*$")  # a word that ends a clause
_DASHES: Final = frozenset({"-", "--", "\u2013", "\u2014"})  # a dash between spaces separates clauses
# HTML whose text is not shown (deleted text, as in plain_text), and tags that sit inside a word
_HIDDEN_TAGS: Final = frozenset({"script", "style", "template", "del", "s", "strike"})
_INLINE_TAGS: Final = frozenset(
    {"a", "abbr", "b", "bdi", "bdo", "cite", "code", "dfn", "em", "font", "i", "ins", "kbd", "mark", "q"}
    | {"samp", "small", "span", "strong", "sub", "sup", "time", "u", "var"}
)
_HTML_CODE_TAGS: Final = frozenset({"pre", "textarea"})  # their text is code (or input), as a fence's
_HTML_TABLE: Final = re.compile(r"\s*<table(?=[\s/>]|$)", re.IGNORECASE)  # a block that is a table


class BookAbandoned(Exception):
    """build_book was stopped: the book is no longer wanted."""


def table_announcement(rows: int) -> str:
    return f"A table with {rows} {'row' if rows == 1 else 'rows'}, shown on screen."


def build_book(documents: Iterable[Document], *, cancelled: threading.Event | None = None) -> Book:
    """Every document, in order, as one book: sentence indexes run 0..N-1 across the documents,
    and each document starts a new paragraph (block). A long book takes seconds: setting
    `cancelled` stops it at the next block, with BookAbandoned."""
    docs = tuple(documents)
    builder = _BookBuilder(cancelled)
    for document in docs:
        builder.add(document)
    return Book(documents=docs, sentences=tuple(builder.sentences))


def first_heading(markdown: str) -> str | None:
    """The text of the first heading that has words, if any: a document's natural title."""
    tokens = _parser().parse(normalise_newlines(markdown))
    for position, token in enumerate(tokens):
        if token.type == "heading_open" and (text := plain_text(tokens[position + 1])):
            return text
    return None


def plain_text(inline: Token) -> str:
    """The words of an inline token as they are spoken: a link reads as its text, an image as its
    alt text, emphasis and code without their markers, inline HTML not at all but a <br> as the
    space it shows, and struck-through text not at all, since it was deleted ("was ~~100~~ 80"
    is 80). A URL reads as its site: spelled out, it is a long string of letters and symbols."""
    parts: list[str] = []
    struck = 0  # how deep in ~~struck-through~~ text the walk is
    after_strike = False  # struck text was just left out
    for child in inline.children or ():
        match child.type:
            case "s_open":
                struck += 1
            case "s_close":
                struck -= 1
                after_strike = not struck
                continue
            case _ if struck:
                pass
            case "text" if after_strike and parts and child.content.startswith(_PUNCTUATION):
                parts[-1] = parts[-1].rstrip()  # "and ~~old~~." is "and.", not "and ."
                parts.append(child.content)
            case "text" | "code_inline":
                parts.append(child.content)
            case "softbreak" | "hardbreak":
                parts.append(" ")
            case "html_inline" if _LINE_BREAK.fullmatch(child.content.strip()):
                parts.append(" ")
            case "image":
                parts.append(plain_text(child))  # its children are the parsed alt text
        after_strike = False
    return " ".join(URL.sub(_site, "".join(parts)).split())


def _site(url: re.Match[str]) -> str:
    """The site a URL points to, as a listener can follow it: "example.com" for
    https://www.example.com/a/b?c=d."""
    text = url.group()
    try:
        host = urlsplit(text if "://" in text else f"//{text}").hostname
    except ValueError:  # e.g. an unclosed IPv6 bracket
        host = None
    return host.removeprefix("www.") if host else UNNAMED_LINK


def split_sentences(text: str) -> list[str]:
    """The sentences of a paragraph, whitespace normalised, a long one cut into pieces (see
    _pieces); those with nothing to say (no letter or digit, e.g. a lone dash) are dropped."""
    return _spoken(" ".join(sentence.split()) for sentence in _sentences(text))


def _sentences(text: str) -> Iterator[str]:
    """The sentences sentencex finds in `text`, given at most MAX_SEGMENT_CHARS at a time. Of each
    window it keeps every sentence but the last, which the window's edge may have cut ("They
    visited Dr." of "They visited Dr. Smith"), and the next window starts with that one; or with
    an earlier one, in the window's second half, that opens a quote or a bracket the edge cuts
    (see _opens). When the next start would be in the first half of the window (it holds one
    sentence, or one longer than half a window), that sentence is cut instead: after the last full
    stop (or "!", "?", an ellipsis), else at the last space, of the window's second half. Each
    window thus moves on by at least half its size, so the splitting stays linear however
    sentencex splits them."""
    start = 0
    while len(text) - start > MAX_SEGMENT_CHARS:
        window = text[start : start + MAX_SEGMENT_CHARS]
        found: list[str] = sentencex.segment(LANGUAGE, window) or [window]  # ty: ignore[missing-attribute]
        starts = list(accumulate(map(len, found), initial=0))  # the parts make up the window
        # the sentence the next window starts with: the last one, or one that opens a cut quotation
        carried = next(
            (n for n in range(len(found) - 1) if starts[n] >= _HALF_SEGMENT and _opens(found[n])), len(found) - 1
        )
        yield from found[:carried]
        if starts[carried] >= _HALF_SEGMENT:
            start += starts[carried]
        else:
            rest = window[_HALF_SEGMENT:]
            cut = _HALF_SEGMENT + (_last_end(_SENTENCE_BREAK, rest) or _last_end(_SPACE, rest) or len(rest))
            yield window[starts[carried] : cut]
            start += cut
    yield from sentencex.segment(LANGUAGE, text[start:])  # ty: ignore[missing-attribute]


def _opens(sentence: str) -> bool:
    """Whether `sentence` opens a quote or a bracket that it does not close. sentencex keeps a
    quotation whole when it can pair its marks, but a window's edge can leave the closing one
    out: then it ends the sentence before with the opening mark, and cuts after an abbreviation
    right behind it ("\u201cDr." apart from "Smith visited them.\u201d")."""
    return any(sentence.count(opening) > sentence.count(closing) for opening, closing in _PAIRED)


def _last_end(pattern: re.Pattern[str], text: str) -> int:
    """Where the last match of `pattern` in `text` ends; 0 when there is none."""
    end = 0
    for match in pattern.finditer(text):
        end = match.end()
    return end


def _spoken(sentences: Iterable[str]) -> list[str]:
    """The sentences as READy speaks them: each one cut into pieces, and those with nothing to
    say dropped."""
    return [piece for sentence in sentences for piece in _pieces(sentence) if _speakable(piece)]


def _pieces(sentence: str) -> list[str]:
    """`sentence` in pieces of at most MAX_SENTENCE_WORDS words. Each piece ends at the last
    clause boundary (a comma, a semicolon, a colon or a dash between spaces) that leaves at least
    MIN_PIECE_WORDS words on both sides of the cut, else at the cap (or earlier, so that the rest
    is not shorter than MIN_PIECE_WORDS)."""
    words = sentence.split()
    pieces: list[str] = []
    start = 0
    while len(words) - start > MAX_SENTENCE_WORDS:
        limit = min(start + MAX_SENTENCE_WORDS, len(words) - MIN_PIECE_WORDS)
        cut = next(
            (end for end in range(limit, start + MIN_PIECE_WORDS - 1, -1) if _ends_clause(words[end - 1])), limit
        )
        pieces.append(" ".join(words[start:cut]))
        start = cut
    pieces.append(" ".join(words[start:]))
    return pieces


def _ends_clause(word: str) -> bool:
    return word in _DASHES or _CLAUSE_END.search(word) is not None


def _speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def html_segments(html: str) -> list[tuple[bool, str]]:
    """The parts of an HTML fragment in order, as (is_code, text): the text of each <pre> or
    <textarea> element as it is written (whitespace kept), and the text it shows around them,
    whitespace normalised and a URL read as its site (see plain_text). Comments, scripts, styles
    and deleted text are left out, and a tag separates words unless it sits inside a word
    (emphasis, a link)."""
    parser = _VisibleSegments()
    parser.feed(html)
    parser.close()
    parser.flush()
    return [(code, text if code else " ".join(URL.sub(_site, text).split())) for code, text in parser.segments]


class _VisibleSegments(HTMLParser):
    """Collects the text of the elements that show it, the text of code elements apart, in
    order; character references are decoded."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.segments: list[tuple[bool, str]] = []
        self.parts: list[str] = []  # the segment being collected
        self._hidden = 0  # how deep inside elements whose text is not shown
        # how many code elements of each kind are open: a <textarea> holds only text, so an end
        # tag closes the innermost element of its kind, and none other
        self._code = dict.fromkeys(_HTML_CODE_TAGS, 0)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _HTML_CODE_TAGS:
            if not self._in_code():
                self.flush()
            self._code[tag] += 1
        elif tag in _HIDDEN_TAGS:
            self._hidden += 1
        elif tag not in _INLINE_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _HTML_CODE_TAGS:
            if self._code[tag]:  # an end tag that matches no open element closes nothing
                if sum(self._code.values()) == 1:
                    self.flush()  # the code's text, while it is still inside the code
                self._code[tag] -= 1
        elif tag in _HIDDEN_TAGS:
            self._hidden = max(0, self._hidden - 1)  # a stray end tag closes nothing
        elif tag not in _INLINE_TAGS:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data)

    def flush(self) -> None:
        """End the segment being collected (a segment without text is dropped)."""
        text = "".join(self.parts)
        self.parts.clear()
        if text.strip():
            self.segments.append((self._in_code(), text))

    def _in_code(self) -> bool:
        return any(self._code.values())


def _html_rows(html: str) -> int:
    """The data rows of an HTML table, or its header rows when it has no data, as _rows counts
    those of a markdown table; 0 for a table without rows, which reads as the text it shows."""
    parser = _TableRows()
    parser.feed(html)
    parser.close()
    return sum(parser.rows) or len(parser.rows)


class _TableRows(HTMLParser):
    """Finds the rows of HTML tables: a data row has a <td> cell outside the <thead>; any other
    (in the <thead>, or of <th> cells only) is a header row."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[bool] = []  # for each row, whether it holds data
        self._in_head = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        match tag:
            case "thead":
                self._in_head = True
            case "tbody" | "tfoot":
                self._in_head = False
            case "tr":
                self.rows.append(False)
            case "td" if self.rows and not self._in_head:
                self.rows[-1] = True

    def handle_endtag(self, tag: str) -> None:
        if tag == "thead":
            self._in_head = False


def _parser() -> MarkdownIt:
    """READy's markdown parser: blocks nest up to MAX_NESTING deep, inline markup up to
    MAX_INLINE_NESTING. markdown-it has one maxNesting option for both, which each rule reads from
    the parser it is given, so the inline markup of the blocks is parsed by a parser of its own.
    Both are new for each caller, which may run in another thread: neither is changed later."""
    blocks = _markdown(MAX_NESTING)
    blocks.core.ruler.at("inline", partial(_parse_inline, _markdown(MAX_INLINE_NESTING)))
    return blocks


def _markdown(max_nesting: int) -> MarkdownIt:
    return MarkdownIt("commonmark", {"maxNesting": max_nesting}).enable(["table", "strikethrough"])


def _parse_inline(parser: MarkdownIt, state: StateCore) -> None:
    """markdown-it's core "inline" rule (markdown_it.rules_core.inline), with `parser` in place of
    the parser that runs it."""
    for token in state.tokens:
        if token.type == "inline":
            if token.children is None:
                token.children = []
            parser.inline.parse(token.content, parser, state.env, token.children)


class _BookBuilder:
    """Turns documents into sentences, one document after another. Indexes and blocks keep growing
    across documents, so a block never spans two of them."""

    def __init__(self, cancelled: threading.Event | None = None) -> None:
        self._parser = _parser()
        self._cancelled = cancelled
        self.sentences: list[Sentence] = []
        self._block = -1
        self._owner: Hashable | None = None  # what the current block belongs to (a list item), None: nothing more
        self._doc_id = ""
        self._lines: list[str] = []  # the document's source lines, for the markdown of tables and code
        self._headings: list[tuple[int, str]] = []  # (level, text) of the open sections, outermost first

    def add(self, document: Document) -> None:
        source = normalise_newlines(document.markdown)
        self._doc_id = document.doc_id
        self._lines = source.split("\n")
        self._headings = []
        self._owner = None
        tokens = self._parser.parse(source)
        items: list[int] = []  # positions of the open list items, innermost last
        position = 0
        while position < len(tokens):
            if self._cancelled is not None and self._cancelled.is_set():
                raise BookAbandoned("the book is no longer wanted")
            token = tokens[position]
            match token.type:
                case "heading_open":
                    self._heading(int(token.tag[1:]), plain_text(tokens[position + 1]))
                case "paragraph_open":
                    self._paragraph(plain_text(tokens[position + 1]), items)
                case "html_block" if _HTML_TABLE.match(token.content) and (rows := _html_rows(token.content)):
                    announcement = table_announcement(rows)
                    self._emit([announcement], SentenceKind.TABLE, displays=[self._source(token, dedent=True)])
                case "html_block":  # README files write headings and paragraphs in HTML too
                    self._html_block(token, items)
                case "list_item_open":
                    items.append(position)
                case "list_item_close":
                    items.pop()
                case "table_open":
                    end = _table_end(tokens, position)
                    announcement = table_announcement(_rows(tokens[position:end]))
                    self._emit([announcement], SentenceKind.TABLE, displays=[self._source(token, dedent=True)])
                    position = end
                case "fence" | "code_block":  # an indented code block stays indented: that is what makes it code
                    display = self._source(token, dedent=token.type == "fence")
                    self._emit([CODE_ANNOUNCEMENT], SentenceKind.CODE, displays=[display])
            position += 1

    def _html_block(self, token: Token, items: Sequence[int]) -> None:
        """An HTML block's text is read; the code in it (<pre>, <textarea>) is announced, as a
        fence is. A block of code alone (perhaps wrapped in a <div>) shows its source."""
        segments = html_segments(token.content)
        if any(code for code, _ in segments) and not any(_speakable(text) for code, text in segments if not code):
            self._emit([CODE_ANNOUNCEMENT], SentenceKind.CODE, displays=[self._source(token, dedent=True)])
            return
        for code, text in segments:
            if code:
                self._emit([CODE_ANNOUNCEMENT], SentenceKind.CODE, displays=[textwrap.dedent(text).strip("\n")])
            else:
                self._paragraph(text, items)

    def _paragraph(self, text: str, items: Sequence[int]) -> None:
        """A paragraph's sentences, `items` the positions of the open list items: in a list item,
        every paragraph of the item is one block."""
        kind = SentenceKind.LIST_ITEM if items else SentenceKind.PROSE
        self._emit(split_sentences(text), kind, owner=items[-1] if items else None)

    def _heading(self, level: int, text: str) -> None:
        while self._headings and self._headings[-1][0] >= level:
            self._headings.pop()  # a heading closes the sections at its level and below
        if _speakable(text):
            self._headings.append((level, text))
            self._emit(_spoken([text]), SentenceKind.HEADING)

    def _emit(
        self,
        texts: Sequence[str],
        kind: SentenceKind,
        *,
        owner: Hashable | None = None,
        displays: Sequence[str] | None = None,
    ) -> None:
        if not texts:
            return
        if owner is None or owner != self._owner:
            self._block += 1
            self._owner = owner
        path = tuple(text for _, text in self._headings)
        for text, display in zip(texts, displays if displays is not None else texts, strict=True):
            self.sentences.append(
                Sentence(
                    index=len(self.sentences),
                    text=text,
                    display=display,
                    doc_id=self._doc_id,
                    heading_path=path,
                    kind=kind,
                    block=self._block,
                )
            )

    def _source(self, token: Token, *, dedent: bool) -> str:
        """The block's original markdown (its source lines), without the indentation of a list
        item around it when `dedent`."""
        if token.map is None:
            return token.content.strip("\n")
        start, end = token.map
        text = "\n".join(self._lines[start:end])
        return (textwrap.dedent(text) if dedent else text).strip("\n")


def _table_end(tokens: Sequence[Token], start: int) -> int:
    """The position of the table_close of the table opened at `start` (tables never nest)."""
    for position in range(start, len(tokens)):
        if tokens[position].type == "table_close":
            return position
    return len(tokens) - 1


def _rows(tokens: Iterable[Token]) -> int:
    """The data rows of a table, or its header rows when it has no data."""
    head = body = 0
    in_body = False
    for token in tokens:
        if token.type == "tbody_open":
            in_body = True
        elif token.type == "tr_open":
            if in_body:
                body += 1
            else:
                head += 1
    return body or head
