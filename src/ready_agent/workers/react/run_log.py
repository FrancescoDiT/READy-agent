"""RunLogWorker: the story of a run, written to READy's private log."""

import logging
from typing import ClassVar, Final

from base_agent.agent.messages import StateTransition, Trajectory
from base_agent.bus import BusMessage, ErrorMessage, Outbox, on
from base_agent.workers import ReactiveWorker
from base_agent.workers.react.log.logger_worker import clip, opt
from ready_agent.messages import (
    AudioUnavailable,
    BargeInCleared,
    BargeInDetected,
    BargeInSuspected,
    ChunksIndexed,
    EmptyTranscript,
    IngestProgress,
    MarkdownReady,
    NotifyErrorCmd,
    ShowAnswerBoxCmd,
    ShowTranscriptCmd,
    Stopped,
)

MAX_TEXT: Final = 1_000  # characters of a transcript, a question or an answer kept in the log

_log = logging.getLogger("ready_agent.run")


class RunLogWorker(ReactiveWorker):
    """Logs, through `logging`, the state transitions, the book's size, what was heard and how it
    was understood, every question with the answer shown, each model call's usage and cost (and
    their total at the end), barge-ins, and every error. Where the records go is the entry point's
    choice (logfile.py).

    It only observes: Events, TurnEvents, UiCommands and ErrorMessages, never a Command (a handler
    of a Command subclass would become its executor). Document text is not logged, only its size;
    the words of the user and of the model are, cleaned of control characters and line breaks."""

    publishes: ClassVar[tuple[type[BusMessage], ...]] = ()

    def __init__(self) -> None:
        self._calls = 0
        self._cost_usd = 0.0
        self._unpriced = 0  # calls whose cost is unknown (a model missing from the price table)

    async def stop(self) -> None:
        if self._calls:
            unknown = f" ({self._unpriced} of unknown cost)" if self._unpriced else ""
            _log.info("model calls: %d, cost $%.6f%s", self._calls, self._cost_usd, unknown)

    @on(StateTransition)
    async def _transition(self, msg: StateTransition, out: Outbox) -> None:
        _log.info("state %s -> %s", msg.from_state or "(start)", msg.to_state)

    @on(IngestProgress)
    async def _progress(self, msg: IngestProgress, out: Outbox) -> None:
        _log.info("ingestion: %s", clip(msg.message, MAX_TEXT))

    @on(MarkdownReady)
    async def _book(self, msg: MarkdownReady, out: Outbox) -> None:
        _log.info("book of %d sentences", len(msg.book))

    @on(ChunksIndexed)
    async def _indexed(self, msg: ChunksIndexed, out: Outbox) -> None:
        _log.info("indexed %d sentences in %d chunks", msg.sentence_count, msg.chunk_count)

    @on(BargeInSuspected, BargeInDetected, BargeInCleared)
    async def _barge_in(self, msg: BargeInSuspected | BargeInDetected | BargeInCleared, out: Outbox) -> None:
        _log.info("barge-in: %s", type(msg).__name__)

    @on(Stopped)
    async def _stopped(self, msg: Stopped, out: Outbox) -> None:
        _log.info("playback stopped, narration at sentence %s", opt(msg.last_sentence))

    @on(AudioUnavailable)
    async def _audio_unavailable(self, msg: AudioUnavailable, out: Outbox) -> None:
        _log.warning("%s unavailable: %s", clip(msg.device, 40), clip(msg.reason, MAX_TEXT))

    @on(ShowTranscriptCmd)
    async def _heard(self, msg: ShowTranscriptCmd, out: Outbox) -> None:
        _log.info("heard (%s): %s", msg.understood, clip(msg.text, MAX_TEXT))

    @on(EmptyTranscript)
    async def _heard_nothing(self, msg: EmptyTranscript, out: Outbox) -> None:
        _log.info("heard nothing")

    @on(ShowAnswerBoxCmd)
    async def _answer(self, msg: ShowAnswerBoxCmd, out: Outbox) -> None:
        _log.info("question: %s", clip(msg.question, MAX_TEXT))
        _log.info("answer: %s", clip(msg.answer, MAX_TEXT))

    @on(Trajectory)
    async def _model_call(self, msg: Trajectory, out: Outbox) -> None:
        self._calls += 1
        if msg.cost_usd is None:
            self._unpriced += 1
        else:
            self._cost_usd += msg.cost_usd
        _log.info(
            "model call: %s, %.2fs, tokens %s in (%s cached), %s out, finish %s, cost $%s",
            clip(msg.model, 60),
            msg.latency_s,
            opt(msg.prompt_tokens),
            opt(msg.cached_tokens),
            opt(msg.completion_tokens),
            clip(opt(msg.finish_reason), 20),
            opt(msg.cost_usd),
        )

    @on(NotifyErrorCmd)
    async def _told(self, msg: NotifyErrorCmd, out: Outbox) -> None:
        _log.warning("told the user: %s", clip(msg.message, MAX_TEXT))

    @on(ErrorMessage)
    async def _error(self, msg: ErrorMessage, out: Outbox) -> None:
        trigger = msg.trigger.__name__ if msg.trigger is not None else "-"
        turn = f" (turn {msg.request_id})" if msg.request_id is not None else ""
        _log.error(
            "%s failed on %s%s: %s: %s",
            clip(msg.source, 80),
            trigger,
            turn,
            type(msg.error).__name__,
            clip(str(msg.error), MAX_TEXT),
            exc_info=msg.error if msg.error.__traceback__ is not None else None,
        )
