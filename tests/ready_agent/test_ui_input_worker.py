"""UiInputWorker on a real bus: the user's actions as requests to the agent, and the front-end's
lifecycle."""

import asyncio
import signal
import threading
import time
import unittest
from collections.abc import Callable, Sequence
from pathlib import Path

from base_agent.bus import Outbox
from ready_agent.messages import BargeInDetected, ContinueRequested, DocumentSubmitted, QuitRequested, StopRequested
from ready_agent.session import CaptureMode
from ready_agent.ui.frontend import Controls
from ready_agent.ui.screen import Action, Screen
from ready_agent.workers.act.ui_input import (
    TALK_REPEAT_S,
    TALK_SETTLE_S,
    TALK_SETTLE_WINDOW_S,
    FrontEndClosedError,
    UiInputWorker,
)
from tests.support import TIMEOUT, BusTestCase, until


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
        talk_times: Sequence[float] = (),
        settle_s: float = TALK_SETTLE_S,
        repeat_s: float = TALK_REPEAT_S,
        window_s: float = TALK_SETTLE_WINDOW_S,
    ) -> Controls:
        clock = iter(talk_times).__next__  # one reading per TALK
        self.worker = UiInputWorker(
            self.frontend,
            capture_mode=mode,
            files=files,
            handle_sigint=handle_sigint,
            on_closed=on_closed,
            talk_repeat_s=repeat_s,
            talk_settle_window_s=window_s,
            talk_settle_s=settle_s,
            clock=clock if talk_times else time.monotonic,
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

    async def talks(self, controls: Controls, count: int) -> int:
        """Press Space `count` times; how many barge-ins they made."""
        for _ in range(count):
            controls.act(Action.TALK)
        controls.act(Action.CONTINUE)  # after them all
        await until(lambda: self.of(ContinueRequested))
        await self.settle()
        return len(self.of(BargeInDetected))

    async def test_a_held_talk_key_acts_once_until_it_is_pressed_anew(self) -> None:
        held = [0.0] + [0.5 + 0.05 * repeat for repeat in range(21)]  # repeats from 0.5 s to 1.5 s
        controls = await self.start(talk_times=[*held, 2.4])  # released, then pressed again
        with self.assertLogs("ready_agent.workers.act.ui_input", "DEBUG") as logs:
            self.assertEqual(await self.talks(controls, len(held) + 1), 2)
        self.assertEqual(len(logs.records), 21)
        self.assertIn("dropped as a repeat", logs.output[0])

    async def test_a_quick_second_press_is_the_same_press(self) -> None:
        controls = await self.start(talk_times=[10.0, 10.3])
        self.assertEqual(await self.talks(controls, 2), 1)

    async def test_a_held_key_with_a_long_repeat_delay_keeps_the_question(self) -> None:
        held = [0.0] + [1.0 + 0.09 * repeat for repeat in range(23)]  # the first repeat 1 s later, then every 90 ms
        controls = await self.start(talk_times=held)
        with self.assertLogs("ready_agent.workers.act.ui_input", "DEBUG") as logs:
            self.assertEqual(await self.talks(controls, len(held)), 1)
        self.assertIn("all dropped as repeats", logs.output[0])

    async def test_repeats_that_come_late_in_the_waits_still_end_them(self) -> None:
        controls = await self.start(talk_times=[0.0, 1.0, 1.09, 1.18], settle_s=TIMEOUT)
        controls.act(Action.TALK)
        await until(lambda: self.of(BargeInDetected))
        controls.act(Action.TALK)  # the first repeat, alone: it waits
        await asyncio.sleep(0.1)  # nothing else meanwhile
        controls.act(Action.TALK)  # the next repeat: it waits for one more
        await asyncio.sleep(0.1)
        self.assertEqual(await self.talks(controls, 1), 1)  # and one more: all are dropped

    async def test_a_talk_queued_when_the_wait_ends_still_counts(self) -> None:
        controls = await self.start(talk_times=[0.0, 1.0, 1.09, 1.18], settle_s=0.0)  # the wait ends at once
        controls.act(Action.TALK)
        await until(lambda: self.of(BargeInDetected))
        self.assertEqual(await self.talks(controls, 3), 1)  # each repeat queued before its wait ended

    async def done_tapped_twice(self, second_tap: float) -> int:
        """Talk, then Done tapped twice, `second_tap` seconds apart: how many barge-ins they made."""
        controls = await self.start(talk_times=[0.0, 1.0, 1.0 + second_tap])
        controls.act(Action.TALK)
        await until(lambda: self.of(BargeInDetected))
        controls.act(Action.TALK)  # Done
        await asyncio.sleep(second_tap)
        controls.act(Action.TALK)  # the second tap: too soon after the first to be a press of its own
        await until(lambda: len(self.of(BargeInDetected)) == 2)
        return await self.talks(controls, 0)  # Continue, handled after the second tap

    async def test_a_done_tapped_twice_within_its_wait_acts_once(self) -> None:
        self.assertEqual(await self.done_tapped_twice(0.05), 2)

    async def test_a_done_tapped_twice_after_its_wait_acts_once(self) -> None:
        self.assertEqual(await self.done_tapped_twice(2 * TALK_SETTLE_S), 2)

    async def press_in_real_time(self, offsets: Sequence[float]) -> int:
        """Press Space at these offsets (in seconds, from now) on a worker with the real clock, the
        real settle wait and a short repeat window: how many barge-ins they made."""
        controls = await self.start(repeat_s=0.3, window_s=1.0)
        loop = asyncio.get_running_loop()
        for offset in offsets:
            loop.call_later(offset, controls.act, Action.TALK)
        await asyncio.sleep(offsets[-1] + 0.05)
        return await self.talks(controls, 0)  # Continue, handled after every TALK

    async def test_a_held_key_keeps_the_question_at_the_usual_repeat_rate_in_real_time(self) -> None:
        self.assertEqual(await self.press_in_real_time([0.0] + [0.4 + 0.083 * k for k in range(5)]), 1)

    async def test_a_held_key_keeps_the_question_at_a_slow_repeat_rate_in_real_time(self) -> None:
        self.assertEqual(await self.press_in_real_time([0.0] + [0.4 + 0.18 * k for k in range(5)]), 1)

    async def test_a_done_held_a_moment_acts_once_in_real_time(self) -> None:
        held = [0.5, 0.725] + [0.725 + 0.03 * k for k in range(1, 5)]  # its first repeat after 225 ms, then fast
        self.assertEqual(await self.press_in_real_time([0.0, *held]), 2)

    async def test_a_held_key_keeps_the_question_while_the_loop_is_busy_in_real_time(self) -> None:
        """The loop stalls through a wait: the repeats that came meanwhile count, though the wait
        ended before the loop could take them, and they come out together, not as a press."""
        controls = await self.start(repeat_s=0.3, window_s=1.0)
        loop = asyncio.get_running_loop()

        def stall() -> None:
            for _ in range(2):  # two repeats, from another thread, while the loop is busy
                threading.Thread(target=controls.act, args=(Action.TALK,)).start()
            time.sleep(2 * TALK_SETTLE_S)

        loop.call_later(0.0, controls.act, Action.TALK)  # start the question
        loop.call_later(0.5, controls.act, Action.TALK)  # the first repeat: it waits
        loop.call_later(0.5 + TALK_SETTLE_S / 5, stall)
        await asyncio.sleep(0.5 + 3 * TALK_SETTLE_S)
        self.assertEqual(await self.talks(controls, 0), 1)

    async def test_a_done_tapped_twice_quickly_acts_once_in_real_time(self) -> None:
        self.assertEqual(await self.press_in_real_time([0.0, 0.5, 0.56]), 2)

    async def test_a_done_tapped_twice_slowly_acts_once_in_real_time(self) -> None:
        self.assertEqual(await self.press_in_real_time([0.0, 0.5, 0.65]), 2)

    async def talk_then_done(self, gap: float, *, settle_s: float = TALK_SETTLE_S) -> float:
        """Talk, then Done `gap` seconds later (by the worker's clock): how long Done took to act."""
        controls = await self.start(talk_times=[10.0, 10.0 + gap], settle_s=settle_s)
        controls.act(Action.TALK)
        await until(lambda: self.of(BargeInDetected))
        loop = asyncio.get_running_loop()
        pressed = loop.time()
        controls.act(Action.TALK)
        await until(lambda: len(self.of(BargeInDetected)) == 2)
        return loop.time() - pressed

    async def test_a_deliberate_done_soon_after_talk_acts_when_no_repeat_follows(self) -> None:
        self.assertGreaterEqual(await self.talk_then_done(1.5), TALK_SETTLE_S)

    async def test_a_done_long_after_talk_acts_at_once(self) -> None:
        self.assertLess(await self.talk_then_done(3.0, settle_s=10 * TIMEOUT), TIMEOUT)  # it did not wait

    async def test_a_key_pressed_while_a_talk_waits_is_handled_after_it_in_order(self) -> None:
        controls = await self.start(talk_times=[10.0, 11.5])
        controls.act(Action.TALK)
        await until(lambda: self.of(BargeInDetected))
        controls.act(Action.TALK)  # Done: it waits
        controls.act(Action.STOP)  # as urgent as a barge-in on the bus, which keeps their order
        await until(lambda: self.of(StopRequested))
        self.assertEqual(
            self.requests(), [("BargeInDetected", None), ("BargeInDetected", None), ("StopRequested", None)]
        )

    async def test_a_key_pressed_while_a_repeat_waits_is_not_lost(self) -> None:
        controls = await self.start(talk_times=[0.0, 1.0, 1.09, 1.18])
        controls.act(Action.TALK)
        await until(lambda: self.of(BargeInDetected))
        for action in (Action.TALK, Action.STOP, Action.TALK, Action.TALK):  # Stop between repeats
            controls.act(action)
        await until(lambda: self.of(StopRequested))
        await self.settle()
        self.assertEqual(self.requests(), [("BargeInDetected", None), ("StopRequested", None)])

    async def test_talk_is_ignored_in_hands_free_mode(self) -> None:
        controls = await self.start(CaptureMode.HANDS_FREE, settle_s=10 * TIMEOUT)  # and makes nothing wait
        controls.act(Action.TALK)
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
