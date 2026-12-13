"""UiInputWorker on a real bus: the user's actions as requests to the agent, and the front-end's
lifecycle."""

import asyncio
import signal
import threading
import unittest
from collections.abc import Callable
from pathlib import Path

from base_agent.bus import Outbox
from ready_agent.messages import BargeInDetected, ContinueRequested, DocumentSubmitted, QuitRequested, StopRequested
from ready_agent.session import CaptureMode
from ready_agent.ui.frontend import Controls
from ready_agent.ui.screen import Action, Screen
from ready_agent.workers.act.ui_input import FrontEndClosedError, UiInputWorker
from tests.support import BusTestCase, until


class FakeFrontEnd:
    """A FrontEnd that records what it is given. run() lasts until cancelled, unless `end()` makes
    it return, or fail with `error`."""

    def __init__(self) -> None:
        self.controls: Controls | None = None
        self.screens: list[Screen] = []
        self.running = False
        self.closed = False
        self._ended = asyncio.Event()
        self._error: Exception | None = None

    def bind(self, controls: Controls) -> None:
        self.controls = controls

    async def run(self) -> None:
        self.running = True
        try:
            await self._ended.wait()
            if self._error is not None:
                raise self._error
        finally:
            self.closed = True

    def render(self, screen: Screen) -> None:
        self.screens.append(screen)

    def end(self, error: Exception | None = None) -> None:
        self._error = error
        self._ended.set()


class UiInputWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_bus()
        self.frontend = FakeFrontEnd()

    async def start(
        self,
        mode: CaptureMode = CaptureMode.PUSH_TO_TALK,
        *,
        files: tuple[Path, ...] = (),
        handle_sigint: bool = False,
        on_closed: Callable[[], None] | None = None,
    ) -> Controls:
        self.worker = UiInputWorker(
            self.frontend, capture_mode=mode, files=files, handle_sigint=handle_sigint, on_closed=on_closed
        )
        await self.worker.start()
        self.addAsyncCleanup(self.worker.stop)
        out = Outbox(self.bus, allowed=self.worker.publishes, owner="UiInput")
        self.run_task = asyncio.create_task(self.worker.run(out))
        self.addAsyncCleanup(self.cancel_run)
        await until(lambda: self.frontend.running)
        assert self.frontend.controls is not None
        return self.frontend.controls

    async def cancel_run(self) -> None:
        self.run_task.cancel()
        await asyncio.gather(self.run_task, return_exceptions=True)

    def requests(self) -> list[tuple[str, object]]:
        """What was asked for, in order: the kind of request, and what it carries."""
        kinds = (DocumentSubmitted, ContinueRequested, StopRequested, QuitRequested, BargeInDetected)
        return [(type(m).__name__, _payload(m)) for m in self.seen if isinstance(m, kinds)]

    async def test_each_action_is_its_request(self) -> None:
        controls = await self.start()
        expected = [
            ("ContinueRequested", None),
            ("StopRequested", None),
            ("QuitRequested", False),
            ("QuitRequested", True),
            ("BargeInDetected", None),
        ]
        for count, action in enumerate((Action.CONTINUE, Action.STOP, Action.QUIT, Action.INTERRUPT, Action.TALK), 1):
            controls.act(action)  # one at a time: StopRequested and QuitRequested overtake the others
            await until(lambda count=count: len(self.requests()) == count)
        self.assertEqual(self.requests(), expected)

    async def test_talk_is_ignored_in_hands_free_mode(self) -> None:
        controls = await self.start(CaptureMode.HANDS_FREE)
        controls.act(Action.TALK)
        controls.act(Action.CONTINUE)
        await until(lambda: self.of(ContinueRequested))
        await self.settle()
        self.assertEqual(self.of(BargeInDetected), [])

    async def test_opened_files_are_one_submission(self) -> None:
        controls = await self.start()
        controls.open((Path("a.md"), Path("b.pdf")))
        controls.open(())
        await until(lambda: self.of(DocumentSubmitted))
        await self.settle()
        self.assertEqual(self.requests(), [("DocumentSubmitted", (Path("a.md"), Path("b.pdf")))])

    async def test_the_command_line_files_are_submitted_once_first(self) -> None:
        controls = await self.start(files=(Path("book.md"),))
        controls.act(Action.CONTINUE)
        await until(lambda: self.of(ContinueRequested))
        await self.settle()
        self.assertEqual(self.requests(), [("DocumentSubmitted", (Path("book.md"),)), ("ContinueRequested", None)])

    async def test_a_request_made_before_run_is_kept(self) -> None:
        worker = UiInputWorker(self.frontend, capture_mode=CaptureMode.HANDS_FREE, handle_sigint=False)
        await worker.start()
        assert self.frontend.controls is not None
        self.frontend.controls.act(Action.STOP)
        self.run_task = asyncio.create_task(worker.run(Outbox(self.bus, allowed=worker.publishes, owner="UiInput")))
        self.addAsyncCleanup(self.cancel_run)
        await until(lambda: self.of(StopRequested))

    async def test_controls_work_from_another_thread(self) -> None:
        controls = await self.start()
        thread = threading.Thread(target=controls.act, args=(Action.STOP,))
        thread.start()
        await asyncio.to_thread(thread.join)
        await until(lambda: self.of(StopRequested))

    async def test_cancelling_run_closes_the_front_end_first(self) -> None:
        controls = await self.start()
        await self.cancel_run()
        self.assertTrue(self.frontend.closed)
        controls.act(Action.QUIT)  # the run is over: nothing happens
        await asyncio.sleep(0)
        await self.settle()
        self.assertEqual(self.of(QuitRequested), [])

    async def test_a_front_end_that_fails_ends_run_with_its_failure(self) -> None:
        await self.start()
        self.frontend.end(OSError("the terminal is gone"))
        with self.assertRaisesRegex(OSError, "the terminal is gone"):
            await self.run_task

    async def test_a_front_end_that_returns_by_itself_ends_run(self) -> None:
        await self.start()
        self.frontend.end()
        with self.assertRaises(FrontEndClosedError):
            await self.run_task

    async def test_on_closed_is_called_once_the_front_end_has_closed(self) -> None:
        closed_when_called: list[bool] = []
        await self.start(on_closed=lambda: closed_when_called.append(self.frontend.closed))
        await self.settle()
        self.assertEqual(closed_when_called, [])
        await self.cancel_run()
        self.assertEqual(closed_when_called, [True])

    async def test_on_closed_is_called_after_a_front_end_failure_too(self) -> None:
        closed_when_called: list[bool] = []
        await self.start(on_closed=lambda: closed_when_called.append(self.frontend.closed))
        self.frontend.end(OSError("the terminal is gone"))
        with self.assertRaises(OSError):
            await self.run_task
        self.assertEqual(closed_when_called, [True])

    def install_sigint_handler(self) -> list[int]:
        """A handler of SIGINT that is there before the worker's: the SIGINTs it got."""
        got: list[int] = []
        previous = signal.signal(signal.SIGINT, lambda signum, frame: got.append(signum))
        self.addCleanup(signal.signal, signal.SIGINT, previous)
        return got

    async def test_the_first_sigint_interrupts_then_the_handler_before_is_back(self) -> None:
        got = self.install_sigint_handler()
        await self.start(handle_sigint=True)
        signal.raise_signal(signal.SIGINT)
        await until(lambda: self.of(QuitRequested))
        signal.raise_signal(signal.SIGINT)  # asyncio.run's handler, in a real run: it cancels the run
        await self.settle()
        self.assertEqual(self.requests(), [("QuitRequested", True)])
        self.assertEqual(got, [signal.SIGINT])

    async def test_run_gives_sigint_back_to_the_handler_before_when_it_ends(self) -> None:
        got = self.install_sigint_handler()
        before = signal.getsignal(signal.SIGINT)
        await self.start(handle_sigint=True)
        self.assertIsNot(signal.getsignal(signal.SIGINT), before)
        await self.cancel_run()
        self.assertIs(signal.getsignal(signal.SIGINT), before)
        self.assertEqual((got, self.of(QuitRequested)), ([], []))


def _payload(msg: object) -> object:
    if isinstance(msg, DocumentSubmitted):
        return msg.files
    if isinstance(msg, QuitRequested):
        return msg.interrupted
    return None


class ClosedLoopTests(unittest.TestCase):
    def test_controls_do_nothing_once_the_loop_is_closed(self) -> None:
        frontend = FakeFrontEnd()
        loop = asyncio.new_event_loop()
        try:
            loop.run_until_complete(UiInputWorker(frontend, capture_mode=CaptureMode.HANDS_FREE).start())
        finally:
            loop.close()
        assert frontend.controls is not None
        frontend.controls.act(Action.QUIT)
        frontend.controls.open((Path("a.md"),))
