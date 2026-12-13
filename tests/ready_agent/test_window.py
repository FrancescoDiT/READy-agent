"""The Tkinter window: its keys, the hand-over between the threads and its SIGINTs, without a
display; a real window only with READY_UI_TESTS=1. What its panels show is tested in test_panels."""

import asyncio
import os
import signal
import threading
import unittest
from collections.abc import Callable, Coroutine
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Final

from ready_agent.session import CaptureMode
from ready_agent.text.convert import SUPPORTED_EXTENSIONS
from ready_agent.ui.panels import SPOKEN
from ready_agent.ui.screen import CONFIRMING, Action, AnswerBox, LiveText, Screen
from ready_agent.ui.window import FILE_TYPES, KEYS, Bridge, Sigints
from tests.support import TIMEOUT

READING: Final = "READING"
PTT: Final = CaptureMode.PUSH_TO_TALK
HOSTILE: Final = "\x1b]0;owned\x07\x1b[31m[bold red]x[/] \x9b2J\u202eevil\x00"  # escapes, C1 CSI, RLO, NUL


def reading() -> Screen:
    live = LiveText("Chapter 1", ("One.", "Two.", "Three."), position=1, index=4, total=10)
    return Screen(PTT, state=READING, live=live)


class FakeControls:
    def __init__(self) -> None:
        self.actions: list[Action] = []
        self.opened: list[tuple[Path, ...]] = []

    def act(self, action: Action) -> None:
        self.actions.append(action)

    def open(self, files: tuple[Path, ...]) -> None:
        self.opened.append(files)


class KeyTests(unittest.TestCase):
    def test_keys_follow_the_plan(self) -> None:
        self.assertEqual(
            dict(KEYS),
            {
                "<Return>": Action.CONTINUE,
                "<KP_Enter>": Action.CONTINUE,
                "q": Action.STOP,
                "<Escape>": Action.QUIT,
                "<Control-d>": Action.QUIT,
                "<space>": Action.TALK,
            },
        )

    def test_the_picker_offers_every_supported_type(self) -> None:
        ((_, patterns),) = FILE_TYPES
        self.assertEqual(patterns.split(), [f"*{extension}" for extension in SUPPORTED_EXTENSIONS])


def sentinel(signum: int, frame: object) -> None:
    """A SIGINT handler that was there before the window's."""


class SigintsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, sentinel))

    def test_the_first_sigint_is_reported_once_and_a_second_aborts(self) -> None:
        sigints = Sigints()
        with sigints.handled():
            self.assertFalse(sigints.take_interrupt() or sigints.aborted)
            signal.raise_signal(signal.SIGINT)
            self.assertEqual(
                (sigints.take_interrupt(), sigints.take_interrupt(), sigints.aborted), (True, False, False)
            )
            signal.raise_signal(signal.SIGINT)
            self.assertTrue(sigints.aborted)
            self.assertFalse(sigints.take_interrupt())
        self.assertIs(signal.getsignal(signal.SIGINT), sentinel)

    def test_two_sigints_before_a_poll_abort(self) -> None:
        sigints = Sigints()
        with sigints.handled():
            signal.raise_signal(signal.SIGINT)
            signal.raise_signal(signal.SIGINT)
        self.assertTrue(sigints.aborted)

    def test_the_handler_before_is_back_after_a_failure(self) -> None:
        with self.assertRaises(OSError), Sigints().handled():
            self.assertIsNot(signal.getsignal(signal.SIGINT), sentinel)
            raise OSError("Tk failed")
        self.assertIs(signal.getsignal(signal.SIGINT), sentinel)


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    def test_only_the_newest_screen_is_taken(self) -> None:
        bridge = Bridge()
        self.assertIsNone(bridge.take())
        bridge.post(Screen(PTT))
        bridge.post(newest := reading())
        self.assertIs(bridge.take(), newest)
        self.assertIsNone(bridge.take())

    def test_screens_posted_from_another_thread_are_taken_here(self) -> None:
        bridge = Bridge()
        screens = [Screen(PTT, activity=str(n)) for n in range(200)]

        def post_all() -> None:
            for screen in screens:
                bridge.post(screen)

        poster = threading.Thread(target=post_all)
        poster.start()
        poster.join(TIMEOUT)
        self.assertIs(bridge.take(), screens[-1])

    def test_actions_before_bind_are_dropped_and_after_it_reported(self) -> None:
        bridge, controls = Bridge(), FakeControls()
        bridge.act(Action.QUIT)
        bridge.open((Path("early.md"),))
        bridge.bind(controls)
        bridge.act(Action.STOP)
        bridge.open((Path("book.md"),))
        self.assertEqual((controls.actions, controls.opened), ([Action.STOP], [(Path("book.md"),)]))

    async def test_serves_until_cancelled_then_tells_tk_the_run_is_over(self) -> None:
        bridge = Bridge()
        task = asyncio.create_task(bridge.serve())
        await asyncio.sleep(0.01)
        self.assertFalse(task.done() or bridge.over)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(bridge.over)
        bridge.post(Screen(PTT))  # a late render is harmless
        self.assertIsNotNone(bridge.take())


class AgentThread(threading.Thread):
    """The agent's side in window mode: its own event loop on a second thread, running run()."""

    def __init__(self, run: Callable[[], Coroutine[object, object, None]]) -> None:
        super().__init__(daemon=True)
        self._run = run
        self._loop = asyncio.new_event_loop()
        self._task: asyncio.Task[None] | None = None
        self.cancelled = False

    def run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._task = self._loop.create_task(self._run())
        try:
            self._loop.run_until_complete(self._task)
        except asyncio.CancelledError:
            self.cancelled = True
        finally:
            self._loop.close()

    def stop(self) -> None:
        """Cancel run(), from any thread, as the runtime does when the run ends."""
        self._loop.call_soon_threadsafe(self._cancel)

    def _cancel(self) -> None:
        if self._task is not None:
            self._task.cancel()


@unittest.skipUnless(os.environ.get("READY_UI_TESTS") == "1", "set READY_UI_TESTS=1 to open a real Tk window")
class RealWindowTests(unittest.TestCase):
    """A real, withdrawn Tk window on this (the main) thread; a guard closes it if a test hangs."""

    def setUp(self) -> None:
        from ready_agent.ui.window import Window

        self.window = window = Window()
        window._root.withdraw()
        self.addCleanup(window._close)
        self.controls = FakeControls()
        window.bind(self.controls)
        self.hung = False

        def guard() -> None:
            self.hung = True
            window._close()

        window._root.after(int(TIMEOUT * 1000), guard)

    def test_draws_the_newest_screen_and_closes_when_run_is_cancelled_from_another_thread(self) -> None:
        window, seen = self.window, dict[str, object]()
        agent = AgentThread(window.run)
        agent.start()
        window.render(Screen(PTT))
        window.render(replace(reading(), error=HOSTILE))

        def look() -> None:
            seen["live"] = window._live.get("1.0", "end-1c")
            seen["title"] = window._live_frame.cget("text")
            seen["spoken"] = window._live.get(f"{SPOKEN}.first", f"{SPOKEN}.last")
            seen["status"] = window._status.cget("text")
            seen["stop"] = window._stop_button.instate(["!disabled"])
            seen["open"] = window._open_button.instate(["!disabled"])
            agent.stop()

        window._root.after(300, look)
        window.mainloop()
        agent.join(TIMEOUT)
        self.assertFalse(self.hung)
        self.assertTrue(agent.cancelled)
        self.assertEqual(seen["live"], "Chapter 1\n\nOne. Two. Three.")
        self.assertEqual(seen["title"], "Reading  ·  Sentence 5 of 10")
        self.assertEqual(seen["spoken"], "Two.")
        self.assertNotIn("\x1b", str(seen["status"]))
        self.assertEqual((seen["stop"], seen["open"]), (True, False))
        self.assertEqual(self.controls.actions, [])

    def test_the_talk_button_names_what_space_does_now(self) -> None:
        window, labels = self.window, list[str]()
        agent = AgentThread(window.run)
        agent.start()
        window.render(reading())

        def look(then: Callable[[], None]) -> None:
            labels.append(str(window._talk_button.cget("text")))
            then()

        listening = partial(window.render, replace(reading(), listening=True))
        window._root.after(200, partial(look, listening))
        window._root.after(400, partial(look, agent.stop))
        window.mainloop()
        agent.join(TIMEOUT)
        self.assertFalse(self.hung)
        self.assertEqual(labels, ["Talk (Space)", "Done (Space)"])

    def test_a_long_answer_is_shown_from_its_end_under_the_prompt_to_continue(self) -> None:
        window = self.window
        in_sight: dict[str, tuple[float, float]] = {}  # the part of the answer in view, by the frame's title
        texts: list[str] = []
        agent = AgentThread(window.run)
        agent.start()
        answer = " ".join(["The chapter says that retrieval grounds each answer in passages of the book."] * 16)
        box = AnswerBox("What does the chapter say?", f"{answer} LAST.")
        window.render(replace(reading(), state="ANSWERING", answer=box))

        def look(then: Callable[[], None]) -> None:
            in_sight[str(window._answer_frame.cget("text"))] = window._answer.yview()
            texts.append(window._answer.get("1.0", "end-1c"))
            then()

        prompted = partial(window.render, replace(reading(), state=CONFIRMING, answer=replace(box, prompt="Go on?")))
        window._root.after(200, partial(look, prompted))
        window._root.after(400, partial(look, agent.stop))
        window.mainloop()
        agent.join(TIMEOUT)
        self.assertFalse(self.hung)
        self.assertEqual(set(in_sight), {"Answer", "Answer  ·  Go on?"})  # on the frame, never scrolled away
        self.assertEqual(in_sight["Answer"][1], 1.0)  # the end of the answer in sight, while it is spoken
        self.assertEqual(in_sight["Answer  ·  Go on?"], in_sight["Answer"])  # the prompt alone scrolls nothing
        self.assertTrue(all(text.endswith("LAST.") for text in texts))

    def test_closing_the_window_reports_quit_and_later_calls_are_harmless(self) -> None:
        root = self.window._root
        root.after(100, lambda: root.tk.call(root.protocol("WM_DELETE_WINDOW")))
        self.window.mainloop()
        self.assertFalse(self.hung)
        self.assertEqual(self.controls.actions, [Action.QUIT])
        self.window.render(reading())
        with self.assertRaises(TimeoutError):
            asyncio.run(asyncio.wait_for(self.window.run(), 0.05))
        self.window.mainloop()  # returns at once

    def test_sigint_reports_interrupt_and_the_handler_is_restored(self) -> None:
        window, previous = self.window, signal.getsignal(signal.SIGINT)
        agent = AgentThread(window.run)
        agent.start()
        window.render(reading())
        window._root.after(100, lambda: signal.raise_signal(signal.SIGINT))
        window._root.after(400, agent.stop)
        window.mainloop()
        agent.join(TIMEOUT)
        self.assertFalse(self.hung)
        self.assertEqual(self.controls.actions, [Action.INTERRUPT])
        self.assertIs(signal.getsignal(signal.SIGINT), previous)

    def test_a_second_sigint_closes_the_window_and_raises_keyboard_interrupt(self) -> None:
        window, previous = self.window, signal.getsignal(signal.SIGINT)
        agent = AgentThread(window.run)
        agent.start()
        self.addCleanup(agent.join, TIMEOUT)
        self.addCleanup(agent.stop)
        window._root.after(100, lambda: signal.raise_signal(signal.SIGINT))
        window._root.after(300, lambda: signal.raise_signal(signal.SIGINT))
        with self.assertRaises(KeyboardInterrupt):
            window.mainloop()
        self.assertFalse(self.hung)
        self.assertFalse(window._open)
        self.assertEqual(self.controls.actions, [Action.INTERRUPT])
        self.assertIs(signal.getsignal(signal.SIGINT), previous)

    def test_every_key_is_bound(self) -> None:
        bound = self.window._root.bind()  # Tk's own spelling: <Control-Key-d>, <Key-space>...
        self.assertEqual(len(bound), len(KEYS))
        self.assertIn("<Control-Key-d>", bound)


if __name__ == "__main__":
    unittest.main()
