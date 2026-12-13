"""Markdown to the sentences READy speaks: the Book.

The markdown-it token stream gives the structure (headings, paragraphs, list items, tables, code)
and sentencex splits the prose into sentences: it knows that "Dr." or "e.g." do not end one.
Tables and code are not read aloud: one sentence announces them, and the screen shows their
markdown."""

import re
import textwrap
from collections.abc import Hashable, Iterable, Sequence
from typing import Final
from urllib.parse import urlsplit

import sentencex
from markdown_it import MarkdownIt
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


def table_announcement(rows: int) -> str:
    return f"A table with {rows} {'row' if rows == 1 else 'rows'}, shown on screen."


def build_book(documents: Iterable[Document]) -> Book:
    """Every document, in order, as one book: sentence indexes run 0..N-1 across the documents,
    and each document starts a new paragraph (block)."""
    docs = tuple(documents)
    builder = _BookBuilder()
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
    """The sentences of a paragraph, whitespace normalised; those with nothing to say (no letter
    or digit, e.g. a lone dash) are dropped."""
    found = (" ".join(part.split()) for part in sentencex.segment(LANGUAGE, text))  # ty: ignore[missing-attribute]
    return [sentence for sentence in found if _speakable(sentence)]


def _speakable(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _parser() -> MarkdownIt:
    return MarkdownIt("commonmark").enable(["table", "strikethrough"])


class _BookBuilder:
    """Turns documents into sentences, one document after another. Indexes and blocks keep growing
    across documents, so a block never spans two of them."""

    def __init__(self) -> None:
        self._parser = _parser()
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
            token = tokens[position]
            match token.type:
                case "heading_open":
                    self._heading(int(token.tag[1:]), plain_text(tokens[position + 1]))
                case "paragraph_open":  # in a list item, every paragraph of the item is one block
                    kind = SentenceKind.LIST_ITEM if items else SentenceKind.PROSE
                    self._emit(
                        split_sentences(plain_text(tokens[position + 1])), kind, owner=items[-1] if items else None
                    )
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

    def _heading(self, level: int, text: str) -> None:
        while self._headings and self._headings[-1][0] >= level:
            self._headings.pop()  # a heading closes the sections at its level and below
        if _speakable(text):
            self._headings.append((level, text))
            self._emit([text], SentenceKind.HEADING)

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
