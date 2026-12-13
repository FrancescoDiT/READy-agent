"""Unit tests of the LoggerWorker: one safe, readable line per bus message."""

import io
import unittest
from dataclasses import dataclass
from functools import singledispatchmethod

from base_agent.agent.messages import StateTransition, Trajectory
from base_agent.bus import BusMessage, Command, ErrorMessage, Event, UiCommand
from base_agent.runtime import attach
from base_agent.workers.react.log.logger_worker import LoggerWorker, clip, row, safe
from tests.support import Ask, BusTestCase, Work


@dataclass(frozen=True, slots=True)
class CustomEvent(Event):
    pass


@dataclass(frozen=True, slots=True)
class CustomCommand(Command):
    pass


@dataclass(frozen=True, slots=True)
class CustomMessage(BusMessage):
    pass


@dataclass(frozen=True, slots=True)
class CustomUi(UiCommand):
    pass


@dataclass(frozen=True, slots=True)
class Said(Event):
    text: str


class AgentLogger(LoggerWorker):
    """How an agent adds renderers for its own messages: a subclass with its own dispatcher."""

    @singledispatchmethod
    def render(self, msg: BusMessage) -> str:
        return super().render(msg)

    @render.register
    def _(self, msg: Said) -> str:
        return row("EVENT", "Said", f"text={clip(msg.text)!r}")

    @render.register
    def _(self, msg: Work) -> str:
        return row("COMMAND", "Work", f"#{msg.request_id} answer={safe(msg.query, keep_newlines=True)}")


def trajectory(**overrides: object) -> Trajectory:
    fields: dict[str, object] = {
        "request_id": "r1",
        "step": 1,
        "model": "gpt-test",
        "sent_messages": 2,
        "latency_s": 0.25,
        "finish_reason": "stop",
        "prompt_tokens": 25,
        "cached_tokens": 0,
        "completion_tokens": 9,
        "cost_usd": 0.0001,
    }
    return Trajectory(**(fields | overrides))  # ty: ignore[invalid-argument-type]


class RenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.render = LoggerWorker().render

    def test_the_renderer_of_the_closest_class_is_chosen(self) -> None:
        error = ErrorMessage(source="src", error=ValueError("bad"), trigger=Work, request_id="r1")
        cases = [
            (Ask(query="q"), "COMMAND  Ask"),
            (CustomUi(), "UI       CustomUi"),
            (StateTransition(from_state=None, to_state="IDLE"), "STATE    (start) -> IDLE"),
            (StateTransition(from_state="IDLE", to_state="READING"), "STATE    IDLE -> READING"),
            (error, "ERROR    src              #r1 on Work: ValueError: bad"),
        ]
        for msg, expected in cases:
            with self.subTest(type(msg).__name__):
                self.assertEqual(self.render(msg), expected)

    def test_an_error_outside_a_turn_has_no_turn_and_may_have_no_trigger(self) -> None:
        self.assertEqual(
            self.render(ErrorMessage(source="src", error=RuntimeError("x"))),
            "ERROR    src              on -: RuntimeError: x",
        )

    def test_the_trajectory_row(self) -> None:
        self.assertEqual(
            self.render(trajectory()),
            "STEP     Trajectory       #r1 step=1 model=gpt-test messages=2 tokens=25(cached 0)->9 "
            "finish=stop cost=0.0001 0.250s",
        )

    def test_the_trajectory_row_without_usage(self) -> None:
        line = self.render(
            trajectory(
                prompt_tokens=None, cached_tokens=None, completion_tokens=None, cost_usd=None, finish_reason=None
            )
        )
        self.assertIn("tokens=-(cached -)->- finish=- cost=- ", line)

    def test_types_without_a_renderer_fall_back_to_the_closest_ancestor(self) -> None:
        self.assertEqual(self.render(CustomEvent()), "EVENT    CustomEvent")
        self.assertEqual(self.render(CustomCommand()), "COMMAND  CustomCommand")
        self.assertTrue(self.render(CustomMessage()).startswith("MSG      CustomMessage    prio="))


class AgentRendererTests(unittest.TestCase):
    def setUp(self) -> None:
        self.render = AgentLogger().render

    def test_a_subclass_renders_its_own_messages_and_falls_back_to_the_base(self) -> None:
        self.assertEqual(self.render(Said(text="hi")), "EVENT    Said             text='hi'")
        self.assertEqual(self.render(StateTransition(from_state=None, to_state="IDLE")), "STATE    (start) -> IDLE")
        self.assertEqual(self.render(CustomEvent()), "EVENT    CustomEvent")

    def test_the_subclass_does_not_change_the_base_renderers(self) -> None:
        self.assertEqual(LoggerWorker().render(Said(text="hi")), "EVENT    Said")

    def test_a_long_text_may_be_printed_in_full_with_its_newlines(self) -> None:
        text = "line one\n" + "x" * 500
        self.assertTrue(self.render(Work(query=text, request_id="r1")).endswith(text))

    def test_short_fields_are_clipped_on_one_line(self) -> None:
        line = self.render(Said(text="a\n  b " + "y" * 200))
        self.assertNotIn("\n", line)
        self.assertIn("text='a b yyy", line)
        self.assertTrue(line.endswith("…'"))


class TerminalSafetyTests(unittest.TestCase):
    """Model output, typed input and error texts are untrusted: they must not drive the terminal."""

    def test_escape_sequences_are_shown_not_interpreted(self) -> None:
        hostile = "ok\x1b[2J\x1b]0;pwned\x07\r\x9b31m"
        render = AgentLogger().render
        for msg in (
            Work(query=hostile, request_id="r1"),
            Said(text=hostile),
            ErrorMessage(source=hostile, error=RuntimeError(hostile)),
            trajectory(model=hostile, finish_reason=hostile),
        ):
            with self.subTest(type(msg).__name__):
                line = render(msg)
                for raw in ("\x1b", "\x07", "\r", "\x9b"):
                    self.assertNotIn(raw, line)
                self.assertIn("\\x1b[2J", line)

    def test_bidi_overrides_are_shown_not_applied(self) -> None:
        rlo, lri = chr(0x202E), chr(0x2066)  # right-to-left override, left-to-right isolate
        text = safe(f"abc{rlo}def{lri}", keep_newlines=True)
        self.assertNotIn(rlo, text)
        self.assertNotIn(lri, text)
        self.assertIn("abc\\u202edef\\u2066", text)

    def test_ordinary_unicode_and_tabs_are_kept(self) -> None:
        text = "perché è così\tok 🙂"
        self.assertEqual(safe(text, keep_newlines=True), text)


class PrintTests(BusTestCase):
    async def test_every_bus_message_is_printed_on_a_numbered_line(self) -> None:
        stream = io.StringIO()
        attach(self.bus, LoggerWorker(stream=stream))
        self.run_bus()
        await self.bus.publish(Ask(query="q"))  # nobody executes it: an error follows
        await self.settle()
        await self.bus.publish(CustomEvent())
        await self.settle()
        lines = stream.getvalue().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertRegex(lines[0], r"^  1 \+ *\d+\.\d{3}s  COMMAND  Ask$")
        self.assertRegex(lines[1], r"^  2 \+ *\d+\.\d{3}s  ERROR    EventBus .*UnroutedCommandError")
        self.assertRegex(lines[2], r"^  3 \+ *\d+\.\d{3}s  EVENT    CustomEvent$")

    def test_the_logger_is_a_reactive_worker_that_publishes_nothing(self) -> None:
        self.assertEqual([topic for topic, _ in LoggerWorker().reactions()], [BusMessage])


if __name__ == "__main__":
    unittest.main()
