"""UiViewWorker on a real bus: each screen update and event becomes the Screen a front-end draws."""

from base_agent.agent.messages import StateTransition
from base_agent.bus import BusMessage
from base_agent.runtime import attach
from ready_agent.fsm.ingesting import IngestingState
from ready_agent.fsm.listening import ListeningState
from ready_agent.messages import (
    AudioUnavailable,
    HideAnswerBoxCmd,
    HideLiveUI,
    IngestProgress,
    NotifyErrorCmd,
    ShowAnswerBoxCmd,
    ShowContinuePromptCmd,
    ShowListeningUI,
    ShowLiveSentenceCmd,
    ShowTranscriptCmd,
    Understood,
)
from ready_agent.session import CaptureMode
from ready_agent.ui.screen import AnswerBox, Heard, LiveText, Screen
from ready_agent.workers.react.ui_view import INGESTING, LISTENING, UiViewWorker
from tests.ready_agent.test_ui_input_worker import FakeFrontEnd
from tests.support import BusTestCase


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
