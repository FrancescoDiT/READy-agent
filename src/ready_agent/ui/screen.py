"""What both front-ends show, as one immutable snapshot, and what the user can ask for."""

from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Final

from ready_agent.messages import Understood
from ready_agent.session import CaptureMode

MAX_HEARD: Final = 5  # transcripts kept in the "what I understood" panel, newest last
IDLE: Final = "IDLE"  # the state in which a file can be opened
CONFIRMING: Final = "CONFIRMING"  # the state in which Enter continues the reading
FINAL: Final = "FINAL"
# the states in which a barge-in (Space, in push-to-talk mode) starts a question
ASKING: Final = frozenset({"READING", "RESUMING", "THINKING", "ANSWERING"})


class Action(StrEnum):
    """A request of the user, from a key, a button or a signal."""

    CONTINUE = "continue"  # Enter: go on reading (in CONFIRMING)
    STOP = "stop"  # q: stop reading, back to IDLE
    QUIT = "quit"  # Esc, Ctrl-D, the window closed: end the program
    INTERRUPT = "interrupt"  # Ctrl-C or SIGINT: end the program with exit code 130
    TALK = "talk"  # Space in push-to-talk mode: start a question, or end it early


@dataclass(frozen=True, slots=True)
class LiveText:
    """The paragraph being read, with sentence `position` of it being spoken; `index` is that
    sentence's place in the book (0-based) out of `total`."""

    heading: str
    paragraph: tuple[str, ...]
    position: int
    index: int
    total: int


@dataclass(frozen=True, slots=True)
class Heard:
    """A transcript, and how READy read it."""

    text: str
    understood: Understood


@dataclass(frozen=True, slots=True)
class AnswerBox:
    """The answer to `question`; `prompt` ("Shall I continue?") once it has been spoken."""

    question: str
    answer: str
    prompt: str | None = None


@dataclass(frozen=True, slots=True)
class Screen:
    """Everything a front-end draws. Document text, transcripts and answers are untrusted: a
    front-end shows them as plain text, never as markup."""

    capture_mode: CaptureMode
    state: str = IDLE  # the state machine's current state, by name
    live: LiveText | None = None
    listening: bool = False  # READy is listening for a question or a reply
    heard: tuple[Heard, ...] = ()
    answer: AnswerBox | None = None
    activity: str = ""  # the latest step of ingestion, for the status line
    microphone: str | None = None  # why voice input is off, when it is
    error: str | None = None  # the latest error to tell the user about

    @property
    def accepts_files(self) -> bool:
        return self.state == IDLE

    @property
    def can_continue(self) -> bool:
        return self.state == CONFIRMING

    @property
    def is_reading(self) -> bool:
        """A reading is going on, so q can stop it."""
        return self.state not in (IDLE, FINAL)

    @property
    def can_ask(self) -> bool:
        """A question can be started now: READy reads, resumes, thinks or answers."""
        return self.state in ASKING

    def hearing(self, heard: Heard) -> Screen:
        """This screen with `heard` added to the transcripts, the oldest dropped past MAX_HEARD."""
        return replace(self, heard=(*self.heard, heard)[-MAX_HEARD:], listening=False)
