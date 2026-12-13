"""TerminalUI, headless: what the panels show, the keys valid in each state, the sentence being
spoken kept in view, and the end of a run."""

import asyncio
import html
import re
import unittest
from collections.abc import Coroutine
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from textual.containers import VerticalScroll
from textual.content import Content
from textual.widgets import Static

from base_agent.bus.bus_message import Event
from base_agent.bus.event_bus import EventBus
from ready_agent.messages import Understood
from ready_agent.session import CaptureMode
from ready_agent.ui.panels import DONE, SPOKEN, TALK, Span
from ready_agent.ui.screen import CONFIRMING, IDLE, Action, AnswerBox, Heard, LiveText, Screen
from ready_agent.ui.terminal import AnswerPanel, LivePanel, ReadyApp, TerminalUI, spoken_rows
from tests.support import until

READING = Screen(capture_mode=CaptureMode.PUSH_TO_TALK, state="READING")
PROMPT = "Shall I continue?"
HOSTILE = "Run [bold]x[/] then \x1b[2J\x9b31m \u202eand\u202c \x07 done"
SHOWN = "Run [bold]x[/] then [2J31m and done"  # the controls dropped, the whitespace collapsed
UNSAFE = frozenset(map(chr, (*range(0x20), *range(0x7F, 0xA0), *range(0x202A, 0x202F), *range(0x2066, 0x206A))))


class RecordingControls:
    def __init__(self) -> None:
        self.actions: list[Action] = []
        self.opened: list[tuple[Path, ...]] = []

    def act(self, action: Action) -> None:
        self.actions.append(action)

    def open(self, files: tuple[Path, ...]) -> None:
        self.opened.append(files)


class HeadlessTerminalUI(TerminalUI):
    async def _serve(self) -> None:
        await self.app.run_async(headless=True, size=(80, 24))


def text_of(app: ReadyApp, panel: str) -> str:
    content = app.query_one(f"#{panel}", Static).content
    assert isinstance(content, Content)
    return content.plain


def on_screen(app: ReadyApp) -> str:
    """The text of what the terminal shows now."""
    return html.unescape(re.sub(r"<[^>]+>", "", app.export_screenshot())).replace("\xa0", " ")


def paragraph(count: int) -> tuple[str, ...]:
    """Sentences that begin and end with words of their own, so that one wholly in view can be told."""
    return tuple(
        f"a{n:02d} is the start of sentence {n:02d} of a long paragraph from a PDF, and z{n:02d}." for n in range(count)
    )


def in_view(app: ReadyApp, position: int) -> bool:
    """Whether the whole sentence at `position` of paragraph() is on the terminal."""
    shown = on_screen(app)
    return f"a{position:02d}" in shown and f"z{position:02d}." in shown


def long_answer(last: str) -> str:
    """An answer of the longest kind the model gives (200 tokens), which ends with `last`."""
    return " ".join(["The chapter says that retrieval grounds each answer in passages of the book."] * 10 + [last])


def confirming(answer: str, *, prompt: str | None = PROMPT) -> Screen:
    """READy asks whether to continue after `answer`, and listens to the reply."""
    live = LiveText("Chapter", ("One sentence.", "Two sentences."), position=0, index=0, total=2)
    box = AnswerBox("What does the chapter say about retrieval?", answer, prompt)
    return replace(READING, state=CONFIRMING, live=live, answer=box, listening=prompt is not None)


class TerminalUITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.ui = TerminalUI()
        self.controls = RecordingControls()
        self.ui.bind(self.controls)

    async def press(self, screen: Screen, *keys: str) -> list[Action]:
        """The actions `keys` report while `screen` is shown, in an app of their own."""
        ui = TerminalUI()
        controls = RecordingControls()
        ui.bind(controls)
        ui.render(screen)
        async with ui.app.run_test() as pilot:
            await pilot.pause()
            await pilot.press(*keys)
            await pilot.pause()
            self.assertTrue(ui.app.is_running)  # no key ends the app by itself
        return controls.actions

    async def test_enter_continues_only_when_asked(self) -> None:
        self.assertEqual(await self.press(READING, "enter"), [])
        self.assertEqual(await self.press(replace(READING, state=CONFIRMING), "enter"), [Action.CONTINUE])

    async def test_q_stops_only_a_reading(self) -> None:
        self.assertEqual(await self.press(replace(READING, state=IDLE), "q"), [])
        self.assertEqual(await self.press(READING, "q"), [Action.STOP])

    async def test_space_talks_only_in_push_to_talk_mode_during_a_reading_with_a_microphone(self) -> None:
        self.assertEqual(await self.press(replace(READING, capture_mode=CaptureMode.HANDS_FREE), "space"), [])
        self.assertEqual(await self.press(replace(READING, state=IDLE), "space"), [])
        self.assertEqual(await self.press(replace(READING, microphone="no input device"), "space"), [])
        self.assertEqual(await self.press(READING, "space"), [Action.TALK])
        self.assertEqual(await self.press(replace(READING, listening=True), "space"), [Action.TALK])  # done talking

    async def test_space_works_only_where_it_does_something(self) -> None:
        self.assertEqual(await self.press(replace(READING, state="INGESTING"), "space"), [])
        self.assertEqual(await self.press(confirming("Yes.", prompt=None), "space"), [])  # the prompt is spoken
        self.assertEqual(await self.press(confirming("Yes."), "space"), [Action.TALK])  # done replying

    async def test_every_way_out_is_reported_not_taken(self) -> None:
        actions = await self.press(READING, "escape", "ctrl+d", "ctrl+q", "ctrl+c")
        self.assertEqual(actions, [Action.QUIT, Action.QUIT, Action.QUIT, Action.INTERRUPT])

    async def test_the_footer_shows_the_keys_valid_now(self) -> None:
        self.ui.render(replace(READING, state=IDLE))
        async with self.ui.app.run_test() as pilot:
            await pilot.pause()
            self.assertNotIn("enter", self.ui.app.screen.active_bindings)
            self.assertNotIn("q", self.ui.app.screen.active_bindings)
            self.ui.render(replace(READING, state=CONFIRMING))  # "Shall I continue?" being spoken
            await pilot.pause()
            self.assertTrue({"enter", "q", "escape"} <= set(self.ui.app.screen.active_bindings))
            self.assertNotIn("space", self.ui.app.screen.active_bindings)
            self.ui.render(replace(READING, state=CONFIRMING, listening=True))  # then READy listens to the reply
            await pilot.pause()
            self.assertTrue({"enter", "q", "space", "escape"} <= set(self.ui.app.screen.active_bindings))
            self.assertEqual(self.ui.app.screen.active_bindings["space"].binding.description, DONE)

    async def test_the_footer_names_what_space_does_now_as_the_window_does(self) -> None:
        self.ui.render(READING)
        async with self.ui.app.run_test() as pilot:
            await pilot.pause()
            self.assertEqual(self.ui.app.screen.active_bindings["space"].binding.description, TALK)
            self.assertRegex(on_screen(self.ui.app), rf"space\s+{TALK}")
            self.ui.render(replace(READING, listening=True))  # a push-to-talk question is being heard
            await pilot.pause()
            self.assertEqual(self.ui.app.screen.active_bindings["space"].binding.description, DONE)
            self.assertRegex(on_screen(self.ui.app), rf"space\s+{DONE}")

    async def test_the_panels_show_the_screen(self) -> None:
        screen = replace(
            READING,
            live=LiveText(heading="Intro", paragraph=("One.", "Two."), position=1, index=4, total=9),
            heard=(Heard(text="why?", understood=Understood.QUESTION),),
            answer=AnswerBox(question="why?", answer="Because.", prompt="Shall I continue?"),
            activity="Indexing 3 chunks",
            microphone="no permission",
            error="Could not answer",
        )
        async with self.ui.app.run_test() as pilot:
            self.ui.render(screen)  # also once the app runs
            await pilot.pause()
            self.assertEqual(text_of(self.ui.app, "live-text"), "Intro\n\nOne. Two.")
            self.assertEqual(self.ui.app.query_one("#live", VerticalScroll).border_subtitle, "Sentence 5 of 9")
            self.assertEqual(text_of(self.ui.app, "answer-text"), "You asked: why?\n\nBecause.")
            self.assertEqual(self.ui.app.query_one(AnswerPanel).border_subtitle, PROMPT)
            self.assertEqual(text_of(self.ui.app, "heard"), "question: why?")
            self.assertEqual(
                text_of(self.ui.app, "status"),
                "READING  ·  push-to-talk  ·  Indexing 3 chunks  ·  microphone off: no permission  ·  Could not answer",
            )

    async def test_untrusted_text_is_shown_literally_and_inert(self) -> None:
        screen = replace(
            READING,
            live=LiveText(heading=HOSTILE, paragraph=(HOSTILE,), position=0, index=0, total=1),
            heard=(Heard(text=HOSTILE, understood=Understood.STOP),),
            answer=AnswerBox(question=HOSTILE, answer=HOSTILE),
            error=HOSTILE,
        )
        self.ui.render(screen)
        async with self.ui.app.run_test() as pilot:
            await pilot.pause()
            for panel in ("live-text", "heard", "status"):
                self.assertIn(SHOWN, text_of(self.ui.app, panel))
            for panel in ("live-text", "answer-text", "heard", "status"):
                shown = text_of(self.ui.app, panel)
                self.assertIn("[bold]x[/]", shown)
                self.assertFalse(UNSAFE - {"\n"} & set(shown), ascii(shown))

    async def test_the_sentence_being_spoken_and_its_place_are_always_in_view(self) -> None:
        for count, positions in ((20, (19,)), (40, (35,)), (40, (*range(40), 0, 39, 5))):
            self.ui = TerminalUI()
            async with self.ui.app.run_test(size=(80, 24)) as pilot:
                for position in positions:
                    live = LiveText("Chapter", paragraph(count), position=position, index=100 + position, total=400)
                    self.ui.render(replace(READING, live=live))
                    await pilot.pause()
                    self.assertTrue(in_view(self.ui.app, position), (count, position))
                    self.assertIn(f"Sentence {101 + position} of 400", on_screen(self.ui.app), (count, position))

    async def test_the_sentence_being_spoken_stays_in_view_when_the_layout_changes(self) -> None:
        """Each change lays the text out anew after it is drawn; the panel scrolls again then."""
        live = LiveText("Chapter", paragraph(40), position=30, index=30, total=40)
        async with self.ui.app.run_test(size=(80, 30)) as pilot:
            self.ui.render(replace(READING, state=IDLE))  # an empty panel first
            await pilot.pause()
            self.ui.render(replace(READING, live=live))  # a long paragraph, drawn first at a late sentence
            await pilot.pause()
            self.assertTrue(in_view(self.ui.app, 30), "first draw")
            answer = AnswerBox("why?", "\n".join(f"answer line {n}" for n in range(12)))
            self.ui.render(replace(READING, live=live, answer=answer))  # the answer panel takes room
            await pilot.pause()
            self.assertTrue(in_view(self.ui.app, 30), "answer shown")
            self.ui.render(replace(READING, live=live))
            await pilot.pause()
            self.assertTrue(in_view(self.ui.app, 30), "answer gone")
            await pilot.resize_terminal(60, 16)  # with no new sentence drawn
            await pilot.pause()
            self.assertTrue(in_view(self.ui.app, 30), "resized")
            self.assertIn("Sentence 31 of 40", on_screen(self.ui.app))

    async def test_the_users_own_scrolling_stays_until_the_next_sentence(self) -> None:
        live = LiveText("Chapter", paragraph(40), position=30, index=30, total=40)
        async with self.ui.app.run_test(size=(80, 30)) as pilot:
            self.ui.render(replace(READING, live=live))
            await pilot.pause()
            panel = self.ui.app.query_one(LivePanel)
            panel.scroll_home(animate=False, immediate=True)  # the user scrolls up to read again
            await pilot.pause()
            self.ui.render(replace(READING, live=live, state="LISTENING_Q", listening=True))  # only the status changes
            await pilot.pause()
            self.assertEqual(panel.scroll_y, 0)
            self.ui.render(replace(READING, live=replace(live, position=31, index=31)))  # the next sentence
            await pilot.pause()
            self.assertTrue(in_view(self.ui.app, 31))

    async def test_a_long_answer_never_hides_the_prompt_nor_its_own_end(self) -> None:
        for size in ((80, 24), (100, 30)):
            ui = TerminalUI()
            async with ui.app.run_test(size=size) as pilot:
                ui.render(confirming(long_answer("LAST."), prompt=None))  # the answer, being spoken
                await pilot.pause()
                self.assertIn("LAST.", on_screen(ui.app), size)
                ui.render(confirming(long_answer("LAST.")))  # then READy asks whether to continue
                await pilot.pause()
                shown = on_screen(ui.app)
                self.assertIn(PROMPT, shown, size)
                self.assertIn("LAST.", shown, size)
                self.assertIn("One sentence.", shown, size)  # the reading keeps its room
                self.assertRegex(shown, rf"space\s+{DONE}")

    async def test_each_new_answer_is_shown_from_its_end_and_the_users_scrolling_kept_meanwhile(self) -> None:
        async with self.ui.app.run_test(size=(80, 24)) as pilot:
            self.ui.render(confirming(long_answer("FIRST."), prompt=None))
            await pilot.pause()
            panel = self.ui.app.query_one(AnswerPanel)
            self.assertGreater(panel.max_scroll_y, 0)  # it does not fit: the panel scrolls
            self.assertEqual(panel.scroll_y, panel.max_scroll_y)
            panel.scroll_home(animate=False, immediate=True)  # the user scrolls up to read it again
            await pilot.pause()
            self.ui.render(confirming(long_answer("FIRST.")))  # only the prompt and the status change
            await pilot.pause()
            self.assertEqual(panel.scroll_y, 0)
            self.assertIn(PROMPT, on_screen(self.ui.app))
            self.ui.render(confirming(long_answer("SECOND."), prompt=None))  # the next answer
            await pilot.pause()
            self.assertEqual(panel.scroll_y, panel.max_scroll_y)
            self.assertIn("SECOND.", on_screen(self.ui.app))
            await pilot.resize_terminal(70, 20)  # it stays at the end as the text wraps anew
            await pilot.pause()
            self.assertIn("SECOND.", on_screen(self.ui.app))

    async def test_a_terminal_too_small_for_the_text_still_runs(self) -> None:
        live = LiveText("Chapter", paragraph(40), position=30, index=30, total=40)
        self.ui.render(replace(READING, live=live))
        async with self.ui.app.run_test(size=(6, 5)) as pilot:
            await pilot.pause()
            self.ui.render(replace(READING, live=replace(live, position=31)))
            await pilot.pause()
            self.assertTrue(self.ui.app.is_running)


class SpokenRowsTests(unittest.TestCase):
    def test_the_rows_of_the_spoken_sentence_once_wrapped(self) -> None:
        spans = (Span("Head"), Span("\n\n"), Span("aaaa bbbb"), Span(" "), Span("cccc dddd", (SPOKEN,)), Span(" e"))
        self.assertEqual(spoken_rows(spans, 10), (2, 3))  # "aaaa bbbb", then "cccc dddd" alone on the next row
        self.assertEqual(spoken_rows(spans, 80), (2, 2))
        self.assertEqual(spoken_rows((Span("only", (SPOKEN,)),), 80), (0, 0))
        self.assertIsNone(spoken_rows((Span("nothing spoken"),), 80))
        self.assertIsNone(spoken_rows(spans, 0))


def task_factory(loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, Any], **kwargs: Any) -> asyncio.Task[Any]:
    """A task factory of the agent's own: the default behaviour, under another name."""
    return asyncio.Task(coro, loop=loop, **kwargs)


@dataclass(frozen=True, slots=True)
class Ping(Event):
    pass


class TerminalUIRunTests(unittest.IsolatedAsyncioTestCase):
    async def test_while_the_app_runs_the_loop_keeps_its_own_task_factory(self) -> None:
        loop = asyncio.get_running_loop()
        before = loop.get_task_factory()
        self.addCleanup(loop.set_task_factory, before)
        loop.set_task_factory(task_factory)
        ui = HeadlessTerminalUI()
        ui.render(READING)
        running = asyncio.create_task(ui.run())
        await until(lambda: ui.app.is_running and "q" in ui.app.screen.active_bindings)
        self.assertIs(loop.get_task_factory(), task_factory)  # not asyncio's eager one, which run_async() set
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertIs(loop.get_task_factory(), task_factory)

    async def test_the_bus_never_dispatches_under_asyncio_s_eager_task_factory(self) -> None:
        """run_async() installs it before its first await: a bus busy on the same loop meanwhile
        must not make a single dispatch task with it."""
        made_eagerly: list[str] = []  # the coroutines asyncio's eager factory made tasks of
        eager = asyncio.eager_task_factory

        def recording(
            loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, Any], **kwargs: Any
        ) -> asyncio.Task[Any]:
            made_eagerly.append(getattr(coro, "__qualname__", ""))
            return eager(loop, coro, **kwargs)

        bus, handled = EventBus(), list[Ping]()

        async def handle(ping: Ping) -> None:
            handled.append(ping)

        async def publish_on_every_turn_of_the_loop() -> None:
            while True:
                await bus.publish(Ping())
                await asyncio.sleep(0)

        bus.subscribe(Ping, handle)
        ui = HeadlessTerminalUI()
        ui.render(READING)
        with patch.object(asyncio, "eager_task_factory", recording):  # Textual finds it there
            busy = (asyncio.create_task(bus.run()), asyncio.create_task(publish_on_every_turn_of_the_loop()))
            await asyncio.sleep(0)  # the bus is at work before the app starts
            running = asyncio.create_task(ui.run())
            await until(lambda: ui.app.is_running and "q" in ui.app.screen.active_bindings)
            running.cancel()
            for task in busy:
                task.cancel()
            await asyncio.gather(running, *busy, return_exceptions=True)
        self.assertTrue(made_eagerly)  # Textual installed it, for its own first step
        self.assertTrue(handled)
        self.assertEqual([name for name in made_eagerly if name.startswith("EventBus.")], [])

    async def test_cancelling_run_exits_the_app_and_restores_the_loop(self) -> None:
        ui = HeadlessTerminalUI()
        ui.render(READING)
        factory = asyncio.get_running_loop().get_task_factory()
        running = asyncio.create_task(ui.run())
        await until(lambda: ui.app.is_running and "q" in ui.app.screen.active_bindings)
        self.assertIn("Stop", str(ui.app.screen.active_bindings["q"].binding.description))
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await running
        self.assertFalse(ui.app.is_running)
        self.assertIs(asyncio.get_running_loop().get_task_factory(), factory)

    async def test_cancelling_run_before_the_app_is_up_does_not_hang(self) -> None:
        ui = HeadlessTerminalUI()
        running = asyncio.create_task(ui.run())
        await asyncio.sleep(0)
        running.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(running, 5)
        self.assertFalse(ui.app.is_running)
