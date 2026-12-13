"""SentenceWindowChunker: a document's sentences in windows of about 250 words, section by section.

A window holds whole sentences only, so a retrieved chunk maps back to a span of the book. It never
crosses a heading, so a chunk speaks of one section, and it starts with its heading path, which
names that section for the retriever and for the model. Consecutive windows of a section share
their last sentence or two, so a fact that straddles two windows is still whole in one of them.
Tables and code are not read aloud but can answer a question: each becomes a chunk of its own,
searchable by its markdown."""

from collections.abc import Sequence
from itertools import pairwise
from typing import Any, Final

from ready_agent.rag.contracts import Chunk, ChunkingStrategy, SentenceSpanChunk
from ready_agent.text.book import Sentence, SentenceKind

WINDOW_WORDS: Final = 250
OVERLAP_WORDS: Final = 50
MAX_OVERLAP_SENTENCES: Final = 2
PATH_SEPARATOR: Final = " > "
SECTION_KIND: Final = "section"
_SECTION_KINDS: Final = frozenset({SentenceKind.PROSE, SentenceKind.LIST_ITEM, SentenceKind.HEADING})
_CONTENT_KINDS: Final = frozenset({SentenceKind.PROSE, SentenceKind.LIST_ITEM})


def word_count(text: str) -> int:
    return len(text.split())


class SentenceWindowChunker(ChunkingStrategy):
    """Chunks documents in rag_tool's dict shape (doc_id, tags, text) that also carry "sentences",
    the book's Sentence objects of that document in reading order, and optionally "title" and
    "keys". Only the sentences are chunked: they are what READy reads, so spans stay exact."""

    def __init__(
        self,
        documents: list[dict[str, Any]] | None = None,
        *,
        window_words: int = WINDOW_WORDS,
        overlap_words: int = OVERLAP_WORDS,
    ) -> None:
        super().__init__(documents)
        if window_words < 1:
            raise ValueError("window_words must be positive")
        if not 0 <= overlap_words < window_words:
            raise ValueError("overlap_words must be between 0 and window_words")
        self.window_words = window_words
        self.overlap_words = overlap_words

    def chunk(self, documents: list[dict[str, Any]] | dict[str, Any]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in [documents] if isinstance(documents, dict) else documents:
            chunks += self._doc_chunks(document)
        return chunks

    def _doc_chunks(self, document: dict[str, Any]) -> list[Chunk]:
        pieces: list[tuple[str, Sequence[Sentence], str]] = []  # (kind, sentences, body)
        for run in _runs(document["sentences"]):
            first = run[0]
            if first.kind not in _SECTION_KINDS:  # a table or a code block, alone in its run
                pieces.append((first.kind.value, run, first.display))
            elif any(sentence.kind in _CONTENT_KINDS for sentence in run):  # headings alone answer nothing
                pieces.extend((SECTION_KIND, window, _body(window)) for window in self._windows(run))
        doc_id: str = document["doc_id"]
        doc_title: str = document.get("title", "")
        chunks: list[Chunk] = []
        for number, (kind, sentences, body) in enumerate(pieces):
            path = sentences[0].heading_path
            line = PATH_SEPARATOR.join(path) or doc_title
            chunks.append(
                SentenceSpanChunk(
                    chunk_id=f"{doc_id}:{number}",
                    doc_id=doc_id,
                    tags=list(document.get("tags", ())),
                    text=f"{line}\n{body}" if line else body,
                    title=path[-1] if path else doc_title,
                    kind=kind,
                    keys=list(document.get("keys", ())),
                    first_sentence=sentences[0].index,
                    last_sentence=sentences[-1].index,
                )
            )
        return chunks

    def _windows(self, run: Sequence[Sentence]) -> list[Sequence[Sentence]]:
        """Consecutive windows of whole sentences, each at most window_words long unless one
        sentence alone is longer."""
        words = [word_count(sentence.text) for sentence in run]
        windows: list[Sequence[Sentence]] = []
        start = 0
        while True:
            end, total = start + 1, words[start]  # a window holds at least one sentence
            while end < len(run) and total + words[end] <= self.window_words:
                total += words[end]
                end += 1
            windows.append(run[start:end])
            if end == len(run):
                return windows
            start = self._next_start(words, start, end)

    def _next_start(self, words: Sequence[int], start: int, end: int) -> int:
        """Where the window after run[start:end] starts: on its last one or two sentences when
        they fit in overlap_words and still leave room for a new sentence, else at `end`. It
        always moves past `start`, so the windows advance."""
        for overlap in range(min(MAX_OVERLAP_SENTENCES, end - start - 1), 0, -1):
            shared = sum(words[end - overlap : end])
            if shared <= self.overlap_words and shared + words[end] <= self.window_words:
                return end - overlap
        return end


def _runs(sentences: Sequence[Sentence]) -> list[list[Sentence]]:
    """Maximal runs of consecutive prose, list items and headings under one heading path; every
    table or code sentence is a run of its own."""
    runs: list[list[Sentence]] = []
    for sentence in sentences:
        last = runs[-1][-1] if runs else None
        if (
            last is not None
            and sentence.kind in _SECTION_KINDS
            and last.kind in _SECTION_KINDS
            and sentence.heading_path == last.heading_path
        ):
            runs[-1].append(sentence)
        else:
            runs.append([sentence])
    return runs


def _body(sentences: Sequence[Sentence]) -> str:
    """The sentences' text: one line per paragraph (block), as the model reads it best."""
    breaks = ("\n" if after.block != before.block else " " for before, after in pairwise(sentences))
    return sentences[0].text + "".join(gap + sentence.text for gap, sentence in zip(breaks, sentences[1:], strict=True))
