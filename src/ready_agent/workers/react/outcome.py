"""RunOutcome: what the command line must tell the user once the front-end has closed."""

from collections.abc import Callable
from typing import ClassVar, Final

from base_agent.agent.messages import StateTransition
from base_agent.bus import BusMessage, ErrorMessage, Outbox, on
from base_agent.workers import ReactiveWorker
from base_agent.workers.react.log.logger_worker import clip
from ready_agent.messages import NotifyErrorCmd

MAX_MESSAGE: Final = 300
# AgentRuntime reports an active worker's failure, which ends a started run, as ErrorMessage(source="<worker>.run")
_ACTIVE_RUN: Final = ".run"


class RunOutcome(ReactiveWorker):
    """Remembers why a run could not start, and what ended a run that failed after it started, for
    the command line to repeat on the terminal: while a front-end runs it owns the screen, and a
    start failure happens before any front-end is shown.

    A failure before the machine's first state can only be a worker's start() (the runtime aborts
    the run before any message flows), e.g. a speaker that cannot be used: READy does not go on
    without it. `on_started` is called once, on the event loop, when the machine enters its first
    state; the window uses it to show itself only once READy is up. It observes only."""

    publishes: ClassVar[tuple[type[BusMessage], ...]] = ()

    def __init__(self, *, on_started: Callable[[], None] | None = None) -> None:
        self._on_started = on_started
        self._started = False
        self._start_failure: str | None = None
        self._last_error: str | None = None
        self._ended_by_failure = False  # an active worker failed: that ended the run

    @property
    def started(self) -> bool:
        """The machine entered its first state: every worker started."""
        return self._started

    @property
    def start_failure(self) -> str | None:
        """Why the run could not start, cleaned for a terminal; None when it started."""
        return self._start_failure

    @property
    def last_error(self) -> str | None:
        """What ended a run that started with EXIT_FAILED, cleaned for a terminal: the first active
        worker's failure, if one failed, whatever is shown afterwards; else the latest error the
        front-end showed (NotifyErrorCmd), as a state shows its error before it fails the run. An
        error shown before a failure was one READy had recovered from."""
        return self._last_error

    @on(StateTransition)
    async def _transition(self, msg: StateTransition, out: Outbox) -> None:
        if not self._started:
            self._started = True
            if self._on_started is not None:
                self._on_started()

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage, out: Outbox) -> None:
        reason = str(msg.error) or type(msg.error).__name__
        if not self._started:
            if self._start_failure is None:
                self._start_failure = clip(reason, MAX_MESSAGE)
        elif _ends_the_run(msg) and not self._ended_by_failure:
            self._ended_by_failure = True
            self._last_error = clip(f"READy stopped after an error: {reason}", MAX_MESSAGE)

    @on(NotifyErrorCmd)
    async def _notified(self, msg: NotifyErrorCmd, out: Outbox) -> None:
        if not self._ended_by_failure:
            self._last_error = clip(msg.message, MAX_MESSAGE)


def _ends_the_run(msg: ErrorMessage) -> bool:
    """An active worker's run() failed. The other failures after the start are recovered from: a
    reaction's names the message it was handling (`trigger`), and the machine's are named after its states."""
    return msg.trigger is None and msg.source.endswith(_ACTIVE_RUN)
