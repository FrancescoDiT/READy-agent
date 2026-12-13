"""The book READy reads: converted documents and the sentences it speaks, in reading order."""

from dataclasses import dataclass
from enum import StrEnum


class SentenceKind(StrEnum):
    PROSE = "prose"
    HEADING = "heading"
    LIST_ITEM = "list_item"
    TABLE = "table"  # spoken as an announcement, shown as markdown
    CODE = "code"  # spoken as an announcement, shown as markdown


@dataclass(frozen=True, slots=True)
class Sentence:
    """The narration unit. `text` is what is spoken; `display` is what the live panel shows (the
    same text for prose, the original markdown for a table or a code block). Sentences that share
    `block` form one paragraph on screen."""

    index: int  # position in the book, 0-based
    text: str
    display: str
    doc_id: str
    heading_path: tuple[str, ...]
    kind: SentenceKind
    block: int


@dataclass(frozen=True, slots=True)
class Document:
    """One input file, converted to markdown."""

    doc_id: str
    title: str
    markdown: str


@dataclass(frozen=True, slots=True)
class Book:
    """Every submitted document, read one after another as one book. Immutable: it travels in
    messages and lives in the session context."""

    documents: tuple[Document, ...]
    sentences: tuple[Sentence, ...]

    def __post_init__(self) -> None:
        for position, sentence in enumerate(self.sentences):
            if sentence.index != position:
                raise ValueError(f"sentence {position} has index {sentence.index}: indexes must follow reading order")

    def __len__(self) -> int:
        return len(self.sentences)

    def __getitem__(self, index: int) -> Sentence:
        if not 0 <= index < len(self.sentences):
            raise IndexError(f"sentence {index} is outside the book (0..{len(self.sentences) - 1})")
        return self.sentences[index]

    def next_text(self, index: int) -> str | None:
        """What comes after sentence `index`, for synthesis ahead of time; None at the end."""
        return self.sentences[index + 1].text if index + 1 < len(self.sentences) else None

    def paragraph(self, index: int) -> tuple[Sentence, ...]:
        """The sentences of the paragraph (block) that holds sentence `index`, in order."""
        block = self[index].block
        start = index
        while start > 0 and self.sentences[start - 1].block == block:
            start -= 1
        end = index + 1
        while end < len(self.sentences) and self.sentences[end].block == block:
            end += 1
        return self.sentences[start:end]

    def passage(self, index: int, *, before: int, after: int) -> str:
        """The text around sentence `index` (as shown on screen), for the question's context."""
        start = max(0, index - before)
        end = min(len(self.sentences), index + after + 1)
        return " ".join(s.display for s in self.sentences[start:end])
