"""UiViewWorker on a real bus: each screen update and event becomes the Screen a front-end draws;
with the state machine, what CONFIRMING shows; and in the whole agent, an abandoned ingestion."""

import asyncio
import logging
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Final
from unittest import mock

from base_agent.agent.messages import StateTransition
from base_agent.bus import BusMessage, ErrorMessage
from base_agent.runtime import EXIT_OK, attach
from ready_agent.app import build_agent
from ready_agent.fsm.confirming import CONTINUE_PROMPT, MAX_VOICE_FAILURES
from ready_agent.fsm.ingesting import IngestingState
from ready_agent.fsm.listening import ListeningState
from ready_agent.messages import (
    AnswerFinished,
    AudioUnavailable,
    BargeInDetected,
    CaptureUtteranceCmd,
    HideAnswerBoxCmd,
    HideLiveUI,
    IngestProgress,
    NotifyErrorCmd,
    PromptSpoken,
    ShowAnswerBoxCmd,
    ShowContinuePromptCmd,
    ShowListeningUI,
    ShowLiveSentenceCmd,
    ShowTranscriptCmd,
    SpeakAnswerCmd,
    SpeakPromptCmd,
    StopTTSCmd,
    TranscribeCmd,
    Understood,
)
from ready_agent.session import CaptureMode
from ready_agent.text.book import Document
from ready_agent.text.convert import DocumentConverter
from ready_agent.ui.panels import DONE, View
from ready_agent.ui.screen import CONFIRMING, IDLE, Action, AnswerBox, Heard, LiveText, Screen
from ready_agent.workers.react.ui_view import INGESTING, LISTENING, UiViewWorker
from tests.ready_agent import app_fakes
from tests.ready_agent.test_fsm import FsmTestCase
from tests.ready_agent.test_ui_input_worker import FakeFrontEnd
from tests.support import TIMEOUT, BusTestCase, until

READING: Final = "READING"


def sentence(position: int, *, index: int = 0) -> ShowLiveSentenceCmd:
    return ShowLiveSentenceCmd(index=index, total=9, heading="Intro", paragraph=("One.", "Two."), position=position)


class UiViewWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.frontend = FakeFrontEnd()
        self.worker = UiViewWorker(self.frontend, capture_mode=CaptureMode.HANDS_FREE)
        attach(self.bus, self.worker)
        await self.worker.start()
        self.run_bus()

    async def show(self, *messages: BusMessage) -> Screen:
        """Publish `messages` and return the last Screen rendered."""
        for msg in messages:
            await self.bus.publish(msg)
        await self.settle()
        return self.frontend.screens[-1]

    def test_the_state_names_are_the_machines(self) -> None:
        self.assertEqual((INGESTING, LISTENING), (IngestingState.name, ListeningState.name))

    async def test_start_renders_an_idle_screen_in_the_capture_mode(self) -> None:
        self.assertEqual(self.frontend.screens, [Screen(capture_mode=CaptureMode.HANDS_FREE)])

    async def test_the_live_sentence_is_shown_and_hidden(self) -> None:
        screen = await self.show(sentence(1, index=4))
        self.assertEqual(
            screen.live, LiveText(heading="Intro", paragraph=("One.", "Two."), position=1, index=4, total=9)
        )
        self.assertIsNone((await self.show(HideLiveUI())).live)

    async def test_updates_apply_in_bus_order(self) -> None:
        for position in range(20):
            self.bus.publish_nowait(sentence(position))
        self.bus.publish_nowait(HideLiveUI())
        await self.settle()
        shown = [screen.live.position for screen in self.frontend.screens[1:] if screen.live is not None]
        self.assertEqual(shown, list(range(20)))
        self.assertIsNone(self.frontend.screens[-1].live)

    async def test_a_transcript_ends_the_listening(self) -> None:
        self.assertTrue((await self.show(ShowListeningUI())).listening)
        screen = await self.show(ShowTranscriptCmd(text="why?", understood=Understood.QUESTION))
        self.assertEqual(screen.heard, (Heard(text="why?", understood=Understood.QUESTION),))
        self.assertFalse(screen.listening)

    async def test_any_transition_ends_the_listening(self) -> None:
        await self.show(ShowListeningUI())
        screen = await self.show(StateTransition(from_state=LISTENING, to_state="RESUMING"))
        self.assertEqual(screen.state, "RESUMING")
        self.assertFalse(screen.listening)

    async def test_a_failed_capture_or_transcription_ends_the_listening(self) -> None:
        """CONFIRMING stays after it, and listens again only up to MAX_VOICE_FAILURES times."""
        for order in (CaptureUtteranceCmd, TranscribeCmd):
            await self.show(StateTransition(from_state="ANSWERING", to_state=CONFIRMING), ShowListeningUI())
            screen = await self.show(ErrorMessage(source="Utterance", error=OSError("mic"), trigger=order))
            self.assertFalse(screen.listening, order.__name__)
            self.assertEqual(screen.state, CONFIRMING)

    async def test_other_failures_leave_the_listening_alone(self) -> None:
        await self.show(StateTransition(from_state="ANSWERING", to_state=CONFIRMING), ShowListeningUI())
        rendered = len(self.frontend.screens)
        await self.show(ErrorMessage(source="SpeakerWorker", error=RuntimeError("stuck"), trigger=StopTTSCmd))
        await self.show(ErrorMessage(source="RunLogWorker", error=RuntimeError("full")))
        self.assertEqual(len(self.frontend.screens), rendered)  # the capture goes on: nothing to show
        self.assertTrue(self.frontend.screens[-1].listening)

    async def test_the_answer_then_the_prompt_then_nothing(self) -> None:
        screen = await self.show(ShowAnswerBoxCmd(question="why?", answer="Because."))
        self.assertEqual(screen.answer, AnswerBox(question="why?", answer="Because."))
        screen = await self.show(ShowContinuePromptCmd(prompt="Shall I continue?"))
        self.assertEqual(screen.answer, AnswerBox(question="why?", answer="Because.", prompt="Shall I continue?"))
        self.assertIsNone((await self.show(HideAnswerBoxCmd())).answer)

    async def test_a_prompt_without_an_answer_is_shown_alone(self) -> None:
        screen = await self.show(ShowContinuePromptCmd(prompt="Shall I continue?"))
        self.assertEqual(screen.answer, AnswerBox(question="", answer="", prompt="Shall I continue?"))

    async def test_the_activity_lasts_while_ingesting(self) -> None:
        await self.show(StateTransition(from_state="IDLE", to_state=INGESTING))
        self.assertEqual(
            (await self.show(IngestProgress(message="Converting a.md (1/1)"))).activity, "Converting a.md (1/1)"
        )
        self.assertEqual((await self.show(StateTransition(from_state=INGESTING, to_state="READING"))).activity, "")

    async def test_the_steps_of_an_ingestion_left_behind_are_not_shown(self) -> None:
        """q in INGESTING: a step the conversion or the indexing reported before it stopped comes late."""
        await self.show(StateTransition(from_state=IDLE, to_state=INGESTING), IngestProgress(message="Converting"))
        await self.show(StateTransition(from_state=INGESTING, to_state=IDLE))
        rendered = len(self.frontend.screens)
        for late in ("Converting b.md (2/3)", "Indexing 42 chunks", "Loading the embedding model"):
            await self.show(IngestProgress(message=late))
        self.assertEqual(len(self.frontend.screens), rendered)
        self.assertEqual(self.frontend.screens[-1].activity, "")
        await self.show(StateTransition(from_state=IDLE, to_state=INGESTING))  # the next file
        self.assertEqual(self.frontend.screens[-1].activity, "")
        self.assertEqual(
            (await self.show(IngestProgress(message="Converting c.md (1/1)"))).activity, "Converting c.md (1/1)"
        )
        await self.show(StateTransition(from_state=INGESTING, to_state=READING))
        await self.show(IngestProgress(message="Indexing 7 chunks"))  # the one left behind, during the reading
        self.assertEqual(self.frontend.screens[-1].activity, "")

    async def test_an_error_stays_until_a_new_reading_begins(self) -> None:
        screen = await self.show(NotifyErrorCmd(message="Could not read a.md"), StateTransition("INGESTING", "IDLE"))
        self.assertEqual(screen.error, "Could not read a.md")
        self.assertIsNone((await self.show(StateTransition(from_state="IDLE", to_state=INGESTING))).error)

    async def test_an_error_stays_until_a_new_question_begins(self) -> None:
        screen = await self.show(NotifyErrorCmd(message="Could not answer"), StateTransition("THINKING", "RESUMING"))
        screen = await self.show(StateTransition(from_state="RESUMING", to_state="READING"))
        self.assertEqual(screen.error, "Could not answer")
        self.assertIsNone((await self.show(StateTransition(from_state="READING", to_state=LISTENING))).error)

    async def test_a_missing_microphone_is_shown(self) -> None:
        screen = await self.show(AudioUnavailable(device="microphone", reason="no permission"))
        self.assertEqual(screen.microphone, "no permission")
        rendered = len(self.frontend.screens)
        await self.show(AudioUnavailable(device="speaker", reason="unplugged"))
        self.assertEqual(len(self.frontend.screens), rendered)  # nothing to show


class ConfirmingOnScreenTests(FsmTestCase):
    """What CONFIRMING shows, from the messages of the real state machine."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.frontend = FakeFrontEnd()
        attach(self.bus, UiViewWorker(self.frontend, capture_mode=CaptureMode.PUSH_TO_TALK))

    @property
    def view(self) -> View:
        return View.of(self.frontend.screens[-1])

    async def test_ready_says_it_listens_to_the_reply_and_space_ends_it(self) -> None:
        await self.to_answering()
        await self.send(AnswerFinished(request_id=self.rid(SpeakAnswerCmd)))
        self.assertEqual(self.frontend.screens[-1].state, CONFIRMING)
        self.assertNotIn("listening", self.view.status)  # "Shall I continue?" is being spoken
        self.assertFalse(self.view.can_talk)  # Space would do nothing yet
        await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
        view = self.view
        self.assertIn("listening", view.status)
        self.assertEqual((view.can_talk, view.talk_label), (True, DONE))
        self.assertEqual(view.prompt, CONTINUE_PROMPT)  # the answer and its prompt are still shown
        self.assertIn("It is a number.", "".join(span.text for span in view.answer))

    async def test_an_interrupted_answer_listens_at_once(self) -> None:
        await self.to_answering()
        await self.send(BargeInDetected())
        self.assertEqual(self.frontend.screens[-1].state, CONFIRMING)
        self.assertEqual((self.view.can_talk, self.view.talk_label), (True, DONE))

    async def test_once_voice_replies_are_off_nothing_listens_and_space_is_not_offered(self) -> None:
        await self.to_confirming()
        turn = self.rid(SpeakPromptCmd)
        await self.send(PromptSpoken(request_id=turn))
        for attempt in range(MAX_VOICE_FAILURES + 1):
            failure = ErrorMessage(
                source="Utterance", error=OSError("mic"), trigger=CaptureUtteranceCmd, request_id=turn
            )
            await self.send(failure)
            listening = attempt < MAX_VOICE_FAILURES  # READy listens again after each of the first ones
            self.assertEqual("listening" in self.view.status, listening, attempt)
            self.assertEqual(self.view.can_talk, listening, attempt)
        self.assertEqual(self.frontend.screens[-1].state, CONFIRMING)
        self.assertTrue(self.view.can_continue)


class AbandonedIngestionTests(unittest.IsolatedAsyncioTestCase):
    """The whole agent in window mode, on the fakes of app_fakes: q while the first of three files
    is converted. The order is stopped with its turn: it converts no other file, and shows nothing."""

    async def test_no_step_of_the_conversion_left_behind_is_shown(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        files = tuple(write_part(directory, name) for name in ("part0", "part1", "part2"))
        gate = threading.Event()
        convert = DocumentConverter.convert
        converted: list[str] = []

        def gated(
            converter: DocumentConverter, path: Path, *, doc_id: str, cancelled: threading.Event | None = None
        ) -> Document:
            converted.append(path.name)
            if not gate.wait(TIMEOUT):
                raise AssertionError("the conversion was never let go")
            return convert(converter, path, doc_id=doc_id, cancelled=cancelled)

        frontend, started = app_fakes.FakeFrontEnd(), asyncio.Event()
        settings = app_fakes.settings_for(directory / "cache")
        agent = build_agent(settings, frontend, parts=app_fakes.FakeParts().parts, on_started=started.set)
        with (
            mock.patch.object(DocumentConverter, "convert", gated),
            self.assertLogs("ready_agent.run", logging.INFO) as logs,
        ):
            run = asyncio.create_task(agent.runtime.run())
            await asyncio.wait_for(started.wait(), TIMEOUT)
            await until(frontend.running.is_set)
            controls = frontend.controls
            assert controls is not None
            controls.open(files)
            await until(lambda: frontend.screens[-1].activity == "Converting part0.md (1/3)")
            controls.act(Action.STOP)
            await until(lambda: frontend.screens[-1].state == IDLE)
            stopped = len(frontend.screens) - 1
            gate.set()  # the order of the turn that is over ends with the file at work
            controls.open((write_part(directory, "next"),))
            await until(lambda: frontend.screens[-1].state == READING)
            self.assertEqual(converted, ["part0.md", "next.md"])
            self.assertEqual([line for line in logs.output if "part1" in line or "part2" in line], [])
            steps = [screen.activity for screen in frontend.screens[stopped:] if screen.state == INGESTING]
            self.assertIn("Converting next.md (1/1)", steps)
            self.assertEqual([step for step in steps if "part" in step], [])
            controls.act(Action.QUIT)
            self.assertEqual(await asyncio.wait_for(run, 6 * TIMEOUT), EXIT_OK)


def write_part(directory: Path, name: str) -> Path:
    path = directory / f"{name}.md"
    path.write_text(f"# {name}\n\nSome text of {name}.\n", encoding="utf-8")
    return path
