"""UiInputWorker: what the user asks for in a front-end, as requests to the agent."""

import asyncio
import contextlib
import logging
import signal
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Final

from base_agent.bus import AgentCommand, Event, Outbox
from base_agent.workers import ActiveWorker
from ready_agent.messages import (
    BargeInDetected,
    ContinueRequested,
    DocumentSubmitted,
    QuitRequested,
    StopRequested,
)
from ready_agent.session import CaptureMode
from ready_agent.ui.frontend import FrontEnd
from ready_agent.ui.screen import Action

type _Request = Action | tuple[Path, ...]  # a key, a button or a signal; or the files to read

# A held key repeats every 30-180 ms, after a first delay that is usually shorter than this: a
# TALK this soon after the previous one, dropped or not, is the same press, never a deliberate "Done".
TALK_REPEAT_S: Final = 0.8
# The first delay can be longer (macOS lets it go up to 1.8 s), and then the first repeat comes
# alone. A TALK later than TALK_REPEAT_S but within this window of the previous one may be that
# repeat, so it waits TALK_SETTLE_S for the next one before it acts. A held key repeats within the
# wait, again and again; a deliberate "Done" is followed by nothing, or, tapped twice, by one TALK
# only: it acts once. A TALK with no TALK in the window before it acts at once, so starting a
# question stays instant.
TALK_SETTLE_WINDOW_S: Final = 2.0
TALK_SETTLE_S: Final = 0.25
# A press held a moment repeats too, but its first repeat comes after the key's first delay (at
# least 225 ms on macOS), later than the repeats that follow; a held key's repeats come evenly.
# Three TALKs whose first gap is at least TALK_FIRST_DELAY_S and 1.5 times the next are one
# press: with the shortest first delay, that tells it for repeats up to 150 ms apart. A gap
# shorter than TALK_BUNCHED_S is no key's repeat rate (the fastest is 30 ms) but repeats that
# reached the loop together, after it was busy: their gaps tell nothing, and they are a held key.
# The gaps are measured as the TALKs are taken, not as the keys were pressed.
TALK_FIRST_DELAY_S: Final = 0.2
TALK_BUNCHED_S: Final = 0.015
_FIRST_DELAY_RATIO: Final = 1.5  # how much longer than the next gap the first must be

_log = logging.getLogger(__name__)


class FrontEndClosedError(RuntimeError):
    """The front-end stopped although nobody cancelled it, which only a failure of its own does."""


class _Controls:
    """The Controls of one run: each request is handed over to the agent's loop, whatever thread
    makes it, and dropped once the run is over (closed, or the loop itself closed)."""

    __slots__ = ("_closed", "_loop", "_requests")

    def __init__(self, loop: asyncio.AbstractEventLoop, requests: asyncio.Queue[_Request]) -> None:
        self._loop = loop
        self._requests = requests
        self._closed = False

    def act(self, action: Action) -> None:
        self._hand_over(action)

    def open(self, files: tuple[Path, ...]) -> None:
        if files:
            self._hand_over(tuple(files))

    def close(self) -> None:
        self._closed = True

    def _hand_over(self, request: _Request) -> None:
        if self._closed:
            return
        with contextlib.suppress(RuntimeError):  # the loop is closed: the run is over
            self._loop.call_soon_threadsafe(self._deliver, request)

    def _deliver(self, request: _Request) -> None:
        if not self._closed:  # it may have closed while the request crossed over
            self._requests.put_nowait(request)


class _Sigint:
    """SIGINT taken over on the agent's loop (on the main thread): the first one is reported as
    Action.INTERRUPT. After it, and at release(), the handler that was there before is back."""

    __slots__ = ("_held", "_loop", "_previous")

    def __init__(self, loop: asyncio.AbstractEventLoop, controls: _Controls) -> None:
        self._loop = loop
        self._previous = signal.getsignal(signal.SIGINT)
        loop.add_signal_handler(signal.SIGINT, self._interrupted, controls)
        self._held = True

    def release(self) -> None:
        """Give SIGINT back to the handler before; a second call does nothing."""
        if not self._held:
            return
        self._held = False
        self._loop.remove_signal_handler(signal.SIGINT)  # which installs default_int_handler
        signal.signal(signal.SIGINT, signal.SIG_DFL if self._previous is None else self._previous)

    def _interrupted(self, controls: _Controls) -> None:
        self.release()
        controls.act(Action.INTERRUPT)


class UiInputWorker(ActiveWorker):
    """Runs the front-end, and publishes what the user asks for in it.

    The files of the command line, if any, are submitted once as the run starts. Space (TALK)
    is a barge-in only in push-to-talk mode: in hands-free mode the voice does that. Holding
    Space, or pressing it twice by accident, must not end the question it has just started, so a
    TALK less than `talk_repeat_s` after the previous one (`clock` tells) is dropped, and one less
    than `talk_settle_window_s` after it waits `talk_settle_s` for another, and again after that
    one: a TALK alone, or tapped twice, acts once; three are a held key's repeats, all dropped,
    unless the first gap is a key's first repeat delay, longer than its repeats (a press held a
    moment), which acts once. A request of another kind that comes during the waits is handled
    right after the waiting TALK, in order.

    With `handle_sigint` (valid only on the main thread) the first SIGINT is an INTERRUPT, as
    Ctrl-C is in the front-end; after it, and once run() ends, the handler that was there before
    is back. That is asyncio.run's own, which cancels the run on the next SIGINT, so that every
    worker's stop() still runs: the way out of a shutdown that hangs.

    The front-end runs until run() is cancelled, which is how the run ends; if it stops on its own
    it failed, and run() raises so the runtime ends the run instead of waiting for it.

    `on_closed` is called on the event loop once run() has closed the front-end: the run may still
    be finishing its work in flight, with nothing on screen to say so."""

    publishes = (DocumentSubmitted, ContinueRequested, StopRequested, QuitRequested, BargeInDetected)

    def __init__(
        self,
        frontend: FrontEnd,
        *,
        capture_mode: CaptureMode,
        files: tuple[Path, ...] = (),
        handle_sigint: bool = True,
        on_closed: Callable[[], None] | None = None,
        talk_repeat_s: float = TALK_REPEAT_S,
        talk_settle_window_s: float = TALK_SETTLE_WINDOW_S,
        talk_settle_s: float = TALK_SETTLE_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._frontend = frontend
        self._push_to_talk = capture_mode is CaptureMode.PUSH_TO_TALK
        self._files = files
        self._handle_sigint = handle_sigint
        self._on_closed = on_closed
        self._talk_repeat_s = talk_repeat_s
        self._talk_settle_window_s = talk_settle_window_s
        self._talk_settle_s = talk_settle_s
        self._clock = clock
        self._last_talk: float | None = None  # when the previous TALK came, dropped or not
        self._requests: asyncio.Queue[_Request] = asyncio.Queue()
        self._controls: _Controls | None = None

    async def start(self) -> None:
        self._bind()

    def _bind(self) -> _Controls:
        """Give the front-end its Controls, early enough to keep a request made before run()."""
        controls = self._controls = _Controls(asyncio.get_running_loop(), self._requests)
        self._frontend.bind(controls)
        return controls

    async def run(self, out: Outbox) -> None:
        controls = self._controls or self._bind()
        sigint = _Sigint(asyncio.get_running_loop(), controls) if self._handle_sigint else None
        tasks = (
            asyncio.create_task(self._frontend.run(), name="front-end"),
            asyncio.create_task(self._forward(out), name="front-end requests"),
        )
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()  # neither ends but by failing: raise its failure
            raise FrontEndClosedError("the front-end closed by itself")
        finally:
            controls.close()
            if sigint is not None:
                sigint.release()
            await _close(tasks)  # the front-end gives the terminal (or the window) back first
            if self._on_closed is not None:
                self._on_closed()

    async def stop(self) -> None:
        if self._controls is not None:
            self._controls.close()

    async def _forward(self, out: Outbox) -> None:
        if self._files:
            await out.publish(DocumentSubmitted(files=self._files))
        later: deque[_Request] = deque()  # what came while a TALK waited: handled after it, in order
        while True:
            request = later.popleft() if later else await self._requests.get()
            if request is Action.TALK and self._push_to_talk and not await self._talk_stands(later):
                continue
            message = self._message_for(request)
            if message is not None:
                await out.publish(message)

    def _message_for(self, request: _Request) -> AgentCommand | Event | None:
        if isinstance(request, tuple):
            return DocumentSubmitted(files=request)
        match request:
            case Action.CONTINUE:
                return ContinueRequested()
            case Action.STOP:
                return StopRequested()
            case Action.QUIT:
                return QuitRequested()
            case Action.INTERRUPT:
                return QuitRequested(interrupted=True)
            case Action.TALK:
                return BargeInDetected() if self._push_to_talk else None

    async def _talk_stands(self, later: deque[_Request]) -> bool:
        """Whether this TALK (in push-to-talk mode) is a press of its own, not a held key's repeat.
        One that may be the first repeat waits for the next ones: the other requests that come
        meanwhile go to `later`, in order."""
        now = self._clock()
        last, self._last_talk = self._last_talk, now
        if last is None or now - last >= self._talk_settle_window_s:
            return True
        if now - last < self._talk_repeat_s:
            _log.debug("Talk %.2f s after the previous one: dropped as a repeat of it", now - last)
            return False
        if not await self._another_talk(later):
            return True  # no repeat followed it: a deliberate press
        second = self._last_talk = self._clock()  # the latest TALK, for the repeats still to come
        if not await self._another_talk(later):
            _log.debug("Talk %.2f s after the previous one, then one more: a press tapped twice", now - last)
            return True
        third = self._last_talk = self._clock()
        first_gap, second_gap = second - now, third - second
        if second_gap >= TALK_BUNCHED_S and first_gap >= max(TALK_FIRST_DELAY_S, _FIRST_DELAY_RATIO * second_gap):
            _log.debug("Talk %.2f s after the previous one, then its own repeats: a press held a moment", now - last)
            return True
        _log.debug("Talk %.2f s after the previous one, then more: all dropped as repeats of it", now - last)
        return False

    async def _another_talk(self, later: deque[_Request]) -> bool:
        """Whether another TALK comes within the settle wait; the other requests go to `later`. A
        request queued when the wait ends came in time, though the loop was too busy to take it."""
        try:
            # a get() the timeout cancels leaves its request in the queue: none is lost
            async with asyncio.timeout(self._talk_settle_s):
                while (request := await self._requests.get()) is not Action.TALK:
                    later.append(request)
            return True
        except TimeoutError:
            while not self._requests.empty():
                if (request := self._requests.get_nowait()) is Action.TALK:
                    return True
                later.append(request)
            return False


async def _close(tasks: tuple[asyncio.Task[None], ...]) -> None:
    """Cancel the tasks still running and wait for them. A failure while closing has nobody left
    to raise to, so it is logged."""
    running = [task for task in tasks if not task.done()]
    for task in running:
        task.cancel()
    for task, result in zip(running, await asyncio.gather(*running, return_exceptions=True), strict=True):
        if isinstance(result, Exception):
            _log.error("%s failed while closing: %r", task.get_name(), result)
