"""What both front-ends show for a Screen, and which of the user's keys work then.

It is pure, so the terminal UI and the window show the same text and allow the same keys, and both
are tested without a terminal or a display. Document text, transcripts, answers, file names and
error messages are untrusted: whatever a panel shows of them has been through plain() or
one_line(), which leave no character that a terminal would obey or that would make the text read
in another order than it is stored."""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

from ready_agent.session import CaptureMode
from ready_agent.ui.screen import Action, AnswerBox, Heard, LiveText, Screen

# Span tags: what a run of text is; each front-end gives them a look of its own.
HEADING: Final = "heading"
SPOKEN: Final = "spoken"  # the sentence being spoken
DIM: Final = "dim"
LABEL: Final = "label"

SEPARATOR: Final = "  ·  "  # between the parts of the status line
# What Space does now, the name of its button or footer entry: start a question, or end it early.
TALK: Final = "Talk"
DONE: Final = "Done"
_MODES: Final[dict[CaptureMode, str]] = {
    CaptureMode.PUSH_TO_TALK: "push-to-talk",
    CaptureMode.HANDS_FREE: "hands-free",
}

_DROPPED: Final = (
    *range(0x20),  # the C0 controls: ESC starts every escape sequence
    0x7F,  # DEL
    *range(0x80, 0xA0),  # the C1 controls: U+009B alone is a CSI
    *range(0xD800, 0xE000),  # lone surrogates, which neither a terminal nor Tcl can take
    *range(0x202A, 0x202F),  # LRE, RLE, PDF, LRO, RLO
    *range(0x2066, 0x206A),  # LRI, RLI, FSI, PDI
)
# Tab, VT, FF and CR part words like a space: dropped, they would run "end.\fStart" together.
_SPACED: Final = "\t\v\f\r"
_INERT: Final[dict[int, str | None]] = {
    **dict.fromkeys(_DROPPED),
    **dict.fromkeys(map(ord, _SPACED), " "),
    ord("\n"): "\n",
}


def plain(text: str) -> str:
    """Untrusted `text` as a panel may show it, its line breaks kept. Control characters, which
    could carry escape sequences, are dropped (a tab, VT, FF or CR becomes a space), and so are lone
    surrogates and the bidirectional embeddings, overrides and isolates, which would show the text
    in another order than it reads ("Trojan Source"). What is left is drawn as it is: nothing in it
    is markup."""
    return text.translate(_INERT)


def one_line(text: str) -> str:
    """plain(`text`) on one line: each run of whitespace, line breaks included, is one space."""
    return " ".join(plain(text).split())


@dataclass(frozen=True, slots=True)
class Span:
    """A run of a panel's text, with the tags that say what it is."""

    text: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class View:
    """What a front-end shows for one Screen, and which keys work then. Each panel is a tuple of
    Spans; untrusted text in them, and in the status line, has been through plain() or one_line()."""

    live: tuple[Span, ...]  # the heading, then the paragraph, its spoken sentence tagged SPOKEN
    progress: str  # "Sentence i of N", shown where scrolling cannot hide it; "" when nothing is read
    answer: tuple[Span, ...]  # the question, then the answer
    prompt: str  # "Shall I continue?", shown where scrolling the answer cannot hide it; "" until asked
    heard: tuple[Span, ...]
    status: tuple[str, ...]  # the parts of the status line
    alert: bool  # the status line tells of an error, or of the microphone being off
    can_open: bool  # a file can be opened now (the window's picker)
    can_continue: bool
    can_stop: bool
    talk_shown: bool  # push-to-talk mode, where Space is a key at all
    can_talk: bool
    talk_label: str  # TALK, or DONE while READy listens; each front-end shows the key its own way

    @classmethod
    def of(cls, screen: Screen, *, idle_hint: str = "") -> View:
        """What `screen` shows; `idle_hint`, dimmed, fills the live panel while a file can be opened."""
        live = _live(screen.live)
        if not live and idle_hint and screen.accepts_files:
            live = (Span(idle_hint, (DIM,)),)
        push_to_talk = screen.capture_mode is CaptureMode.PUSH_TO_TALK
        return cls(
            live=live,
            progress="" if screen.live is None else f"Sentence {screen.live.index + 1} of {screen.live.total}",
            answer=_answer(screen.answer),
            prompt="" if screen.answer is None or screen.answer.prompt is None else one_line(screen.answer.prompt),
            heard=_heard(screen.heard),
            status=_status(screen),
            alert=screen.error is not None or screen.microphone is not None,
            can_open=screen.accepts_files,
            can_continue=screen.can_continue,
            can_stop=screen.is_reading,
            talk_shown=push_to_talk,
            # Space starts a question where a barge-in does, and ends what READy listens to (a
            # question, or the reply to "Shall I continue?"): only with a microphone to hear it
            can_talk=push_to_talk and screen.microphone is None and (screen.can_ask or screen.listening),
            talk_label=DONE if screen.listening else TALK,
        )

    @property
    def status_line(self) -> str:
        return SEPARATOR.join(self.status)

    def allows(self, action: Action) -> bool:
        """Whether the key (or button) for `action` works now."""
        match action:
            case Action.CONTINUE:
                return self.can_continue
            case Action.STOP:
                return self.can_stop
            case Action.TALK:
                return self.can_talk
            case Action.QUIT | Action.INTERRUPT:
                return True


def _live(live: LiveText | None) -> tuple[Span, ...]:
    """The heading, then the paragraph's sentences in one flow, the spoken one tagged."""
    if live is None:
        return ()
    heading = one_line(live.heading)
    spans = [Span(heading, (HEADING,)), Span("\n\n")] if heading else []
    for place, sentence in enumerate(live.paragraph):
        if place:
            spans.append(Span(" "))
        spans.append(Span(one_line(sentence), (SPOKEN,) if place == live.position else ()))
    return tuple(spans)


def _answer(box: AnswerBox | None) -> tuple[Span, ...]:
    """The question, then the answer; the prompt to continue is View.prompt, out of their way."""
    if box is None:
        return ()
    blocks: list[tuple[Span, ...]] = []
    if question := one_line(box.question):
        blocks.append((Span("You asked: ", (LABEL,)), Span(question)))
    if answer := plain(box.answer):
        blocks.append((Span(answer),))
    return _joined(blocks, "\n\n")


def _heard(heard: tuple[Heard, ...]) -> tuple[Span, ...]:
    """Each transcript on a line of its own, labelled with how READy understood it."""
    return _joined(((Span(f"{item.understood.value}: ", (LABEL,)), Span(one_line(item.text))) for item in heard), "\n")


def _status(screen: Screen) -> tuple[str, ...]:
    """The state, the capture mode, whether READy listens, the step of ingestion, why the
    microphone is off and the latest error."""
    parts = [screen.state, _MODES[screen.capture_mode]]
    if screen.listening:
        parts.append("listening")
    if activity := one_line(screen.activity):
        parts.append(activity)
    if screen.microphone is not None:
        parts.append(f"microphone off: {one_line(screen.microphone)}")
    if screen.error is not None:
        parts.append(one_line(screen.error))
    return tuple(parts)


def _joined(blocks: Iterable[tuple[Span, ...]], separator: str) -> tuple[Span, ...]:
    spans: list[Span] = []
    for block in blocks:
        if spans:
            spans.append(Span(separator))
        spans += block
    return tuple(spans)
