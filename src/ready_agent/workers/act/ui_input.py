"""UiInputWorker: what the user asks for in a front-end, as requests to the agent."""

import asyncio
import contextlib
import logging
import signal
from collections.abc import Callable
from pathlib import Path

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
    is a barge-in only in push-to-talk mode: in hands-free mode the voice does that.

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
    ) -> None:
        self._frontend = frontend
        self._push_to_talk = capture_mode is CaptureMode.PUSH_TO_TALK
        self._files = files
        self._handle_sigint = handle_sigint
        self._on_closed = on_closed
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
        while True:
            message = self._message_for(await self._requests.get())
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


async def _close(tasks: tuple[asyncio.Task[None], ...]) -> None:
    """Cancel the tasks still running and wait for them. A failure while closing has nobody left
    to raise to, so it is logged."""
    running = [task for task in tasks if not task.done()]
    for task in running:
        task.cancel()
    for task, result in zip(running, await asyncio.gather(*running, return_exceptions=True), strict=True):
        if isinstance(result, Exception):
            _log.error("%s failed while closing: %r", task.get_name(), result)
