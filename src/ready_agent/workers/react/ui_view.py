"""UiViewWorker: the states' screen updates, and the events worth showing, drawn by a front-end."""

from dataclasses import replace
from typing import Final

from base_agent.agent.messages import StateTransition
from base_agent.bus import ErrorMessage, Outbox, on
from base_agent.workers import ReactiveWorker
from ready_agent.messages import (
    AudioUnavailable,
    CaptureUtteranceCmd,
    HideAnswerBoxCmd,
    HideLiveUI,
    IngestProgress,
    NotifyErrorCmd,
    ShowAnswerBoxCmd,
    ShowContinuePromptCmd,
    ShowListeningUI,
    ShowLiveSentenceCmd,
    ShowTranscriptCmd,
    TranscribeCmd,
)
from ready_agent.session import CaptureMode
from ready_agent.ui.frontend import FrontEnd
from ready_agent.ui.screen import AnswerBox, Heard, LiveText, Screen

INGESTING: Final = "INGESTING"  # the state whose steps the status line shows as the activity
LISTENING: Final = "LISTENING_Q"
_FRESH_START: Final = frozenset({INGESTING, LISTENING})  # a new reading, or a new question
_MICROPHONE: Final = "microphone"
_HEARING: Final = (CaptureUtteranceCmd, TranscribeCmd)  # the orders of a state that listens


class UiViewWorker(ReactiveWorker):
    """Keeps the Screen a front-end draws, and hands it a new one after each change.

    The bus runs every reaction as a task of its own, so two reactions that awaited could
    interleave and apply their changes out of order (a HideLiveUI overtaken by the sentence
    before it). No reaction awaits: each one replaces the Screen and renders it in the order the
    bus dispatched the messages, and render() only hands the Screen over.

    Some fields outlive the message that set them, and are cleared later, mostly by the state
    machine's moves:
    - `listening` on every transition, since a capture that heard nothing, or failed, leaves no
      transcript to clear it; and as soon as a capture or a transcription fails, since CONFIRMING
      stays and may listen no more (a state that listens again says so again);
    - `activity` when INGESTING is left, since ingestion is then over (and only INGESTING shows
      the steps of an ingestion);
    - `error` when a new reading (INGESTING) or a new question (LISTENING_Q) begins, so the
      failure that ended a reading stays readable in IDLE, and one that broke a question stays
      until the next question replaces it."""

    publishes = ()

    def __init__(self, frontend: FrontEnd, *, capture_mode: CaptureMode) -> None:
        self._frontend = frontend
        self._screen = Screen(capture_mode=capture_mode)

    async def start(self) -> None:
        self._frontend.render(self._screen)

    def _show(self, screen: Screen) -> None:
        self._screen = screen
        self._frontend.render(screen)

    @on(StateTransition)
    async def _moved(self, msg: StateTransition, out: Outbox) -> None:
        screen = replace(self._screen, state=msg.to_state, listening=False)
        if msg.from_state == INGESTING:
            screen = replace(screen, activity="")
        if msg.to_state in _FRESH_START:
            screen = replace(screen, error=None)
        self._show(screen)

    @on(ShowLiveSentenceCmd)
    async def _sentence(self, msg: ShowLiveSentenceCmd, out: Outbox) -> None:
        live = LiveText(
            heading=msg.heading, paragraph=msg.paragraph, position=msg.position, index=msg.index, total=msg.total
        )
        self._show(replace(self._screen, live=live))

    @on(HideLiveUI)
    async def _hide_live(self, msg: HideLiveUI, out: Outbox) -> None:
        self._show(replace(self._screen, live=None))

    @on(ShowListeningUI)
    async def _listening(self, msg: ShowListeningUI, out: Outbox) -> None:
        self._show(replace(self._screen, listening=True))

    @on(ShowTranscriptCmd)
    async def _heard(self, msg: ShowTranscriptCmd, out: Outbox) -> None:
        self._show(self._screen.hearing(Heard(text=msg.text, understood=msg.understood)))

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage, out: Outbox) -> None:
        if self._screen.listening and msg.trigger in _HEARING:
            self._show(replace(self._screen, listening=False))

    @on(ShowAnswerBoxCmd)
    async def _answer(self, msg: ShowAnswerBoxCmd, out: Outbox) -> None:
        self._show(replace(self._screen, answer=AnswerBox(question=msg.question, answer=msg.answer)))

    @on(ShowContinuePromptCmd)
    async def _prompt(self, msg: ShowContinuePromptCmd, out: Outbox) -> None:
        box = self._screen.answer
        box = AnswerBox(question="", answer="", prompt=msg.prompt) if box is None else replace(box, prompt=msg.prompt)
        self._show(replace(self._screen, answer=box))

    @on(HideAnswerBoxCmd)
    async def _hide_answer(self, msg: HideAnswerBoxCmd, out: Outbox) -> None:
        self._show(replace(self._screen, answer=None))

    @on(NotifyErrorCmd)
    async def _error(self, msg: NotifyErrorCmd, out: Outbox) -> None:
        self._show(replace(self._screen, error=msg.message))

    @on(IngestProgress)
    async def _progress(self, msg: IngestProgress, out: Outbox) -> None:
        # An ingestion left behind (a Stop, say) stops at its next check, but a step it reported
        # before that can arrive late: in IDLE it would stay on the status line until the next
        # reading began. In INGESTING, a newer conversion has stopped the older one.
        if self._screen.state == INGESTING:
            self._show(replace(self._screen, activity=msg.message))

    @on(AudioUnavailable)
    async def _audio(self, msg: AudioUnavailable, out: Outbox) -> None:
        if msg.device == _MICROPHONE:  # the speaker's failures end the turns that need it instead
            self._show(replace(self._screen, microphone=msg.reason))
