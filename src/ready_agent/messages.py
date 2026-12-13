"""Every message of READy, mapped onto the base_agent kinds (see the plan's message mapping).

- AgentCommand: a request of the user; only the state machine executes it.
- TurnCommand / TurnEvent: an order of a state to one worker, and its results, tied to the turn's
  request_id. A late result of an abandoned turn is dropped by the machine.
- Event: something that happened (barge-in, progress); observers decide.
- UiCommand: a screen update from a state; any number of views show it.

Raw audio never travels here except as one finished utterance (immutable bytes)."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from base_agent.bus.bus_message import AgentCommand, Event, Priority, TurnCommand, TurnEvent, UiCommand
from ready_agent.text.book import Book, Sentence

# --- requests of the user (AgentCommand) -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DocumentSubmitted(AgentCommand):
    """Files to read as one book: every file of the command line, or one file from the picker."""

    files: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class ContinueRequested(AgentCommand):
    """Enter: go on reading (in CONFIRMING)."""


@dataclass(frozen=True, slots=True)
class StopRequested(AgentCommand):
    """q: stop reading and go back to IDLE."""

    priority: int = field(default=Priority.HIGH, kw_only=True)


@dataclass(frozen=True, slots=True)
class QuitRequested(AgentCommand):
    """Esc, Ctrl-D, the window closed, or SIGINT (`interrupted`): end the program."""

    interrupted: bool = False
    priority: int = field(default=Priority.HIGH, kw_only=True)


# --- barge-in (Event) ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BargeInDetected(Event):
    """The user is talking to the agent: voice verified in hands-free mode, or Space in
    push-to-talk mode (where a second Space during a capture ends the utterance early)."""

    priority: int = field(default=Priority.HIGH, kw_only=True)


@dataclass(frozen=True, slots=True)
class BargeInSuspected(Event):
    """Speech appeared during playback: the speaker pauses while the listener verifies it."""

    priority: int = field(default=Priority.HIGH, kw_only=True)


@dataclass(frozen=True, slots=True)
class BargeInCleared(Event):
    """The suspected speech was not confirmed: the speaker resumes where it paused."""

    priority: int = field(default=Priority.HIGH, kw_only=True)


@dataclass(frozen=True, slots=True)
class IngestProgress(Event):
    """A step of ingestion (converting, indexing, downloading a model) for the status line."""

    message: str


@dataclass(frozen=True, slots=True)
class AudioUnavailable(Event):
    """A sound device cannot be used, e.g. the terminal has no microphone permission. READy goes
    on without it where it can (the keys still work); the status line says why."""

    device: str  # "microphone": the speaker's failures end the turns that need it instead
    reason: str


# --- documents and RAG (TurnCommand / TurnEvent) ------------------------------------------------


@dataclass(frozen=True, slots=True)
class ConvertDocCmd(TurnCommand):
    files: tuple[Path, ...]


@dataclass(frozen=True, slots=True)
class MarkdownReady(TurnEvent):
    """The files converted to markdown and split into the sentences to speak."""

    book: Book


@dataclass(frozen=True, slots=True)
class IngestCmd(TurnCommand):
    book: Book


@dataclass(frozen=True, slots=True)
class ChunksIndexed(TurnEvent):
    sentence_count: int
    chunk_count: int


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    """One retrieved RAG chunk, frozen for the bus. first/last_sentence map it back to the book
    (None for a chunk that does not come from spoken sentences)."""

    chunk_id: str
    doc_id: str
    title: str
    text: str
    first_sentence: int | None = None
    last_sentence: int | None = None


@dataclass(frozen=True, slots=True)
class QueryRAGCmd(TurnCommand):
    text: str
    last_sentence: int


@dataclass(frozen=True, slots=True)
class ChunksRetrieved(TurnEvent):
    top_k: tuple[RetrievedPassage, ...]


# --- speech out (TurnCommand / TurnEvent) -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SpeakSentenceCmd(TurnCommand):
    """Speak sentence `index`. `next_text` lets the speaker synthesise the following sentence
    while this one plays."""

    index: int
    text: str
    next_text: str | None = None


@dataclass(frozen=True, slots=True)
class SentencePlayed(TurnEvent):
    """Sentence `index` finished playing at the speaker (not just synthesised)."""

    index: int


@dataclass(frozen=True, slots=True)
class ResumeFromCmd(TurnCommand):
    """Resume narration at sentence `index`: PlaybackResumed when it starts playing, then
    SentencePlayed when it ends, both with this command's request_id."""

    index: int
    text: str
    next_text: str | None = None


@dataclass(frozen=True, slots=True)
class PlaybackResumed(TurnEvent):
    index: int


@dataclass(frozen=True, slots=True)
class SpeakAnswerCmd(TurnCommand):
    answer: str


@dataclass(frozen=True, slots=True)
class AnswerFinished(TurnEvent):
    pass


@dataclass(frozen=True, slots=True)
class SpeakPromptCmd(TurnCommand):
    text: str


@dataclass(frozen=True, slots=True)
class PromptSpoken(TurnEvent):
    pass


@dataclass(frozen=True, slots=True)
class StopTTSCmd(TurnCommand):
    """Silence the playback of turn `cancels`, now and for good: its later orders (still queued,
    or overtaken by this HIGH-priority stop) are dropped too. Naming the playback means a stop can
    never silence a newer one. Answered with Stopped, also when nothing of `cancels` was playing."""

    cancels: str
    priority: int = field(default=Priority.HIGH, kw_only=True)


@dataclass(frozen=True, slots=True)
class Stopped(TurnEvent):
    """Playback stopped. `last_sentence` is the narration sentence to restart from (the one at
    the speaker when it stopped, or the next one if it was between sentences); None when no
    narration was playing."""

    last_sentence: int | None


# --- speech in (TurnCommand / TurnEvent) --------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CaptureUtteranceCmd(TurnCommand):
    """Record one utterance from the microphone. A new capture replaces one still running."""


@dataclass(frozen=True, slots=True)
class StopCaptureCmd(TurnCommand):
    """End the capture ordered by this turn, if it is still recording: the state that ordered it
    is leaving, or the capture is stuck. It frees the microphone at once (and barge-in, which is
    off while capturing). Nothing is published in reply."""

    priority: int = field(default=Priority.HIGH, kw_only=True)


@dataclass(frozen=True, slots=True)
class UtteranceCaptured(TurnEvent):
    """One finished utterance: 16-bit little-endian mono PCM."""

    audio: bytes
    sample_rate: int


@dataclass(frozen=True, slots=True)
class TranscribeCmd(TurnCommand):
    audio: bytes
    sample_rate: int


@dataclass(frozen=True, slots=True)
class TranscriptReady(TurnEvent):
    text: str


@dataclass(frozen=True, slots=True)
class EmptyTranscript(TurnEvent):
    """Nobody spoke, or the speech held no words."""


# --- answers (TurnCommand / TurnEvent) ----------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GenerateAnswerCmd(TurnCommand):
    question: str
    top_k: tuple[RetrievedPassage, ...]
    reading: tuple[Sentence, ...]  # the sentences around the one being read when the user interrupted
    current: int | None  # its position among them; None after the book's last word


@dataclass(frozen=True, slots=True)
class AnswerReady(TurnEvent):
    answer: str


# --- screen (UiCommand) -------------------------------------------------------------------------


class Understood(StrEnum):
    """How a transcript was read, for the "what I understood" panel."""

    QUESTION = "question"
    YES = "yes"
    NO = "no"
    STOP = "stop"


@dataclass(frozen=True, slots=True)
class ShowLiveSentenceCmd(UiCommand):
    """The paragraph being read, with sentence `position` of it highlighted."""

    index: int
    total: int
    heading: str
    paragraph: tuple[str, ...]
    position: int


@dataclass(frozen=True, slots=True)
class HideLiveUI(UiCommand):
    pass


@dataclass(frozen=True, slots=True)
class ShowListeningUI(UiCommand):
    pass


@dataclass(frozen=True, slots=True)
class ShowTranscriptCmd(UiCommand):
    text: str
    understood: Understood


@dataclass(frozen=True, slots=True)
class ShowAnswerBoxCmd(UiCommand):
    question: str
    answer: str


@dataclass(frozen=True, slots=True)
class ShowContinuePromptCmd(UiCommand):
    prompt: str


@dataclass(frozen=True, slots=True)
class HideAnswerBoxCmd(UiCommand):
    pass


@dataclass(frozen=True, slots=True)
class NotifyErrorCmd(UiCommand):
    message: str
