"""What both front-ends show for a Screen, and the keys that work then: untrusted text made inert,
each panel's spans, the status line and the key rules."""

import unittest
from dataclasses import replace
from typing import Final

from base_agent.bus.handlers import handlers_of, resolve
from ready_agent.fsm.answering import AnsweringState
from ready_agent.fsm.confirming import ConfirmingState
from ready_agent.fsm.idle import IdleState
from ready_agent.fsm.ingesting import IngestingState
from ready_agent.fsm.listening import ListeningState
from ready_agent.fsm.reading import ReadingState
from ready_agent.fsm.resuming import ResumingState
from ready_agent.fsm.thinking import ThinkingState
from ready_agent.messages import BargeInDetected, Understood
from ready_agent.session import CaptureMode
from ready_agent.ui.panels import DIM, DONE, HEADING, LABEL, SPOKEN, TALK, Span, View, one_line, plain
from ready_agent.ui.screen import ASKING, CONFIRMING, FINAL, IDLE, Action, AnswerBox, Heard, LiveText, Screen

READING: Final = "READING"
INGESTING: Final = "INGESTING"
LISTENING: Final = "LISTENING_Q"
STATES: Final = (
    IdleState,
    IngestingState,
    ReadingState,
    ListeningState,
    ThinkingState,
    AnsweringState,
    ConfirmingState,
    ResumingState,
)
PTT: Final = CaptureMode.PUSH_TO_TALK
HANDS_FREE: Final = CaptureMode.HANDS_FREE
HOSTILE: Final = "\x1b]0;owned\x07\x1b[31m[bold red]x[/] \x9b2J\u202eevil\u2066\x00\ud800\x7f"
UNSAFE: Final = frozenset(
    map(chr, (*range(0x20), *range(0x7F, 0xA0), *range(0xD800, 0xE000), *range(0x202A, 0x202F), *range(0x2066, 0x206A)))
)


def text(spans: tuple[Span, ...]) -> str:
    return "".join(span.text for span in spans)


def tagged(spans: tuple[Span, ...], tag: str) -> list[str]:
    return [span.text for span in spans if tag in span.tags]


def reading(**changes: object) -> Screen:
    live = LiveText("Chapter 1", ("One.", "Two.", "Three."), position=1, index=4, total=10)
    return replace(Screen(PTT, state=READING, live=live), **changes)


class PlainTests(unittest.TestCase):
    def test_drops_every_control_surrogate_and_bidi_character_and_nothing_else(self) -> None:
        everything = "".join(map(chr, range(0x2100)))
        kept = {*map(chr, range(0x2100))} - UNSAFE
        self.assertEqual(set(plain(everything)), kept | {"\n", " "})
        self.assertEqual(plain("".join(map(chr, range(0xD800, 0xE000)))), "")

    def test_no_escape_sequence_survives(self) -> None:
        self.assertEqual(plain("a\x1b[31mb\x07c\x00d\x9b2Je\nf\x7fg"), "a[31mbcd2Je\nfg")

    def test_tab_vt_ff_and_cr_become_spaces_and_line_breaks_stay(self) -> None:
        self.assertEqual(plain("a\tb\nc\vd\fe\rf"), "a b\nc d e f")
        self.assertEqual(plain("end.\fStart\x01ed\r\n"), "end. Started \n")  # words stay apart

    def test_keeps_text_markup_and_symbols_as_they_are(self) -> None:
        kept = "[bold]Café[/bold] <b>&amp;</b> $x {y} \U0001f600 \u200b z\nw"
        self.assertEqual(plain(kept), kept)

    def test_one_line_collapses_whitespace(self) -> None:
        self.assertEqual(one_line("  a\tb\n\n c\x1b \u202e "), "a b c")
        self.assertEqual(one_line("end.\fStart\r\nNext\vone"), "end. Start Next one")


class ViewTests(unittest.TestCase):
    def test_idle_shows_the_hint_only_when_files_can_be_opened(self) -> None:
        self.assertEqual(View.of(Screen(HANDS_FREE), idle_hint="Open").live, (Span("Open", (DIM,)),))
        self.assertEqual(View.of(Screen(HANDS_FREE)).live, ())
        self.assertEqual(View.of(Screen(HANDS_FREE, state=FINAL), idle_hint="Open").live, ())
        view = View.of(Screen(HANDS_FREE))
        self.assertEqual((view.progress, view.answer, view.heard), ("", (), ()))
        self.assertEqual(
            (view.can_open, view.can_continue, view.can_stop, view.talk_shown, view.can_talk),
            (True, False, False, False, False),
        )

    def test_live_panel_highlights_the_spoken_sentence_under_its_heading(self) -> None:
        view = View.of(reading())
        self.assertEqual(text(view.live), "Chapter 1\n\nOne. Two. Three.")
        self.assertEqual(tagged(view.live, SPOKEN), ["Two."])
        self.assertEqual(tagged(view.live, HEADING), ["Chapter 1"])
        self.assertEqual(view.progress, "Sentence 5 of 10")

    def test_a_sentence_and_the_heading_stay_on_one_line(self) -> None:
        live = LiveText("Part\n1", ("One\nline.", "Two."), position=0, index=0, total=2)
        self.assertEqual(text(View.of(Screen(PTT, state=READING, live=live)).live), "Part 1\n\nOne line. Two.")

    def test_live_panel_without_heading(self) -> None:
        live = LiveText("", ("Only.",), position=0, index=0, total=1)
        view = View.of(Screen(PTT, state=READING, live=live))
        self.assertEqual((text(view.live), view.progress), ("Only.", "Sentence 1 of 1"))

    def test_reading_offers_stop_and_talk_in_push_to_talk(self) -> None:
        view = View.of(reading())
        self.assertEqual(
            (view.can_open, view.can_continue, view.can_stop, view.talk_shown, view.can_talk),
            (False, False, True, True, True),
        )
        self.assertEqual(view.talk_label, TALK)
        self.assertEqual(View.of(reading(listening=True)).talk_label, DONE)  # Space now ends the question

    def test_talk_needs_push_to_talk_a_reading_and_the_microphone(self) -> None:
        self.assertFalse(View.of(reading(microphone="no input device")).can_talk)
        self.assertTrue(View.of(reading(microphone="no input device")).talk_shown)
        hands_free = View.of(reading(capture_mode=HANDS_FREE))
        self.assertFalse(hands_free.talk_shown or hands_free.can_talk)
        for state in (IDLE, FINAL):
            self.assertFalse(View.of(Screen(PTT, state=state)).can_talk, state)

    def test_space_starts_a_question_where_a_barge_in_does(self) -> None:
        """The states that start a question on BargeInDetected, which Space is in push-to-talk mode."""
        asking = {state.name for state in STATES if resolve(handlers_of(state), BargeInDetected) is not None}
        self.assertEqual(asking, ASKING)
        for state in STATES:
            view = View.of(Screen(PTT, state=state.name))
            self.assertEqual(view.can_talk, state.name in ASKING, state.name)
            self.assertEqual(view.talk_label, TALK, state.name)

    def test_space_ends_what_ready_listens_to(self) -> None:
        """A question in LISTENING_Q, or the reply to "Shall I continue?" in CONFIRMING; not while the
        prompt is spoken, nor once voice replies are off: then nothing listens, and Space does nothing."""
        for state in (LISTENING, CONFIRMING):
            listening = View.of(Screen(PTT, state=state, listening=True))
            self.assertEqual((listening.can_talk, listening.talk_label), (True, DONE), state)
            self.assertIn("listening", listening.status)
            self.assertFalse(View.of(Screen(PTT, state=state)).can_talk, state)
        self.assertFalse(View.of(Screen(PTT, state=CONFIRMING, listening=True, microphone="denied")).can_talk)

    def test_ingesting_offers_no_space(self) -> None:
        view = View.of(Screen(PTT, state=INGESTING, activity="Converting a.md (1/1)"))
        self.assertTrue(view.talk_shown and view.can_stop)
        self.assertFalse(view.can_talk)

    def test_answer_with_the_continue_prompt_apart(self) -> None:
        box = AnswerBox("Why?", "Because.\nThat is all.")
        view = View.of(reading(answer=box))
        self.assertEqual((text(view.answer), view.prompt), ("You asked: Why?\n\nBecause.\nThat is all.", ""))
        prompted = View.of(
            Screen(PTT, state=CONFIRMING, listening=True, answer=AnswerBox("Why?", "Because.", "Shall I\ncontinue?"))
        )
        self.assertEqual(text(prompted.answer), "You asked: Why?\n\nBecause.")  # the answer is still shown
        self.assertEqual(tagged(prompted.answer, LABEL), ["You asked: "])
        self.assertEqual(prompted.prompt, "Shall I continue?")  # on one line, where scrolling cannot hide it
        self.assertTrue(prompted.can_continue and prompted.can_stop)
        self.assertEqual(View.of(Screen(PTT, state=CONFIRMING)).prompt, "")

    def test_a_prompt_alone_is_shown_alone(self) -> None:
        view = View.of(Screen(PTT, state=CONFIRMING, answer=AnswerBox("", "", "Shall I continue?")))
        self.assertEqual((view.answer, view.prompt), ((), "Shall I continue?"))

    def test_each_transcript_is_labelled_with_how_it_was_read(self) -> None:
        heard = (Heard("what is a qubit", Understood.QUESTION), Heard("yes please", Understood.YES))
        view = View.of(Screen(PTT, state=CONFIRMING, heard=heard))
        self.assertEqual(text(view.heard), "question: what is a qubit\nyes: yes please")
        self.assertEqual(tagged(view.heard, LABEL), ["question: ", "yes: "])

    def test_status_line_tells_state_mode_and_what_is_wrong(self) -> None:
        quiet = View.of(Screen(HANDS_FREE))
        self.assertEqual((quiet.status_line, quiet.alert), (f"{IDLE}  ·  hands-free", False))
        busy = View.of(reading(listening=True, activity="Indexing", microphone="no microphone", error="bad\nfile"))
        self.assertEqual(
            busy.status,
            (READING, "push-to-talk", "listening", "Indexing", "microphone off: no microphone", "bad file"),
        )
        self.assertTrue(busy.alert)
        self.assertTrue(View.of(reading(microphone="denied")).alert)

    def test_untrusted_text_reaches_no_panel_with_a_control_or_bidi_character(self) -> None:
        live = LiveText(HOSTILE, (HOSTILE, HOSTILE), position=0, index=0, total=2)
        screen = Screen(
            PTT,
            state=CONFIRMING,
            live=live,
            heard=(Heard(HOSTILE, Understood.QUESTION),),
            answer=AnswerBox(HOSTILE, HOSTILE, HOSTILE),
            activity=HOSTILE,
            microphone=HOSTILE,
            error=HOSTILE,
        )
        view = View.of(screen)
        for shown in (text(view.live), text(view.answer), view.prompt, text(view.heard), view.status_line):
            self.assertFalse(UNSAFE - {"\n"} & set(shown), ascii(shown))
            self.assertIn("[bold red]x[/]", shown)  # markup stays visible text

    def test_the_keys_that_work_in_each_state(self) -> None:
        def allowed(screen: Screen) -> set[Action]:
            return {action for action in Action if View.of(screen).allows(action)}

        ways_out = {Action.QUIT, Action.INTERRUPT}
        self.assertEqual(allowed(Screen(PTT)), ways_out)
        self.assertEqual(allowed(reading()), ways_out | {Action.STOP, Action.TALK})
        self.assertEqual(allowed(Screen(PTT, state=INGESTING)), ways_out | {Action.STOP})
        self.assertEqual(allowed(Screen(PTT, state=CONFIRMING)), ways_out | {Action.CONTINUE, Action.STOP})
        self.assertEqual(
            allowed(Screen(PTT, state=CONFIRMING, listening=True)),
            ways_out | {Action.CONTINUE, Action.STOP, Action.TALK},
        )
        self.assertEqual(allowed(reading(microphone="off")), ways_out | {Action.STOP})
        self.assertEqual(allowed(reading(capture_mode=HANDS_FREE)), ways_out | {Action.STOP})
        self.assertEqual(allowed(Screen(PTT, state=FINAL)), ways_out)


if __name__ == "__main__":
    unittest.main()
