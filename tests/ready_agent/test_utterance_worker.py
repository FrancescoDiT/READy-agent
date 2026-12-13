"""UtteranceWorker on a real bus: one capture per turn, replacement, StopCaptureCmd, push-to-talk."""

from dataclasses import dataclass

from base_agent.bus import ErrorMessage, Event, TurnCommand
from base_agent.runtime import attach
from ready_agent.audio.listener import MIC_UNAVAILABLE, MicrophoneError
from ready_agent.audio.vad import SAMPLE_RATE, WINDOW
from ready_agent.messages import (
    BargeInDetected,
    CaptureUtteranceCmd,
    EmptyTranscript,
    StopCaptureCmd,
    UtteranceCaptured,
)
from ready_agent.session import CaptureMode
from ready_agent.workers.react.utterance import UtteranceWorker
from tests.ready_agent.test_listener_fakes import FakeMicrophone, Feeder, SpyListener, fed, tape
from tests.support import BusTestCase, until


@dataclass(frozen=True, slots=True)
class Tick(Event):
    """Published after a message: once it is recorded, the reactions to that message have run
    their first step (the bus starts them in order)."""


class UtteranceWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_bus()

    def make(self, mode: CaptureMode = CaptureMode.HANDS_FREE, mic: FakeMicrophone | None = None) -> None:
        self.mic = mic if mic is not None else FakeMicrophone()
        self.listener = SpyListener(self.mic)
        self.addCleanup(self.listener.close)
        attach(self.bus, UtteranceWorker(self.listener, capture_mode=mode))

    def play(self, *parts: tuple[str, int]) -> Feeder:
        return Feeder(tape(*parts), self.mic.feed)

    async def order(self, request_id: str) -> None:
        """Order a capture, and wait until the listener has queued it (ahead of any later audio)."""
        expected = self.listener.captures + 1
        await self.bus.publish(CaptureUtteranceCmd(request_id=request_id))
        await until(lambda: self.listener.captures == expected)

    async def send(self, msg: TurnCommand | Event) -> None:
        """Publish and wait until the worker has reacted to it."""
        await self.bus.publish(msg)
        await self.bus.publish(Tick())
        await until(lambda: self.of(Tick))
        self.seen.clear()

    def results(self) -> list[tuple[str, str]]:
        kinds = (UtteranceCaptured, EmptyTranscript, ErrorMessage)
        return [(type(m).__name__, m.request_id or "") for m in self.seen if isinstance(m, kinds)]

    async def test_an_utterance_is_captured_for_its_turn(self) -> None:
        self.make()
        self.listener.open()
        await self.order("t1")
        f = self.play(("quiet", 10), ("loud", 5), ("quiet", 6))
        f.to(20)
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t1")])
        captured = self.of(UtteranceCaptured)[0]
        self.assertEqual(captured.sample_rate, SAMPLE_RATE)
        self.assertTrue(captured.audio == f.pcm(8, 20 * WINDOW), "not the utterance with its pre-roll")

    async def test_nobody_speaking_is_an_empty_transcript(self) -> None:
        self.make()
        self.listener.open()
        await self.order("t1")
        self.play(("quiet", 21)).to(20)
        await self.settle()
        self.assertEqual(self.results(), [("EmptyTranscript", "t1")])

    async def test_a_replaced_capture_publishes_nothing(self) -> None:
        self.make()
        self.listener.open()
        await self.order("t1")
        await self.order("t2")
        self.play(("quiet", 10), ("loud", 5), ("quiet", 6)).to(20)
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t2")])

    async def test_stop_capture_ends_the_capture_of_its_turn_silently(self) -> None:
        self.make()
        self.listener.open()
        await self.order("t1")
        await self.bus.publish(StopCaptureCmd(request_id="t1"))
        await self.settle()  # the capture is over: the reaction returned
        self.assertEqual(self.results(), [])
        await self.order("t2")  # the microphone is free for the next one
        self.play(("quiet", 10), ("loud", 5), ("quiet", 6)).to(20)
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t2")])

    async def test_stop_capture_of_another_turn_is_ignored(self) -> None:
        self.make()
        self.listener.open()
        await self.order("t1")
        await self.send(StopCaptureCmd(request_id="t0"))
        self.play(("quiet", 10), ("loud", 5), ("quiet", 6)).to(20)
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t1")])

    async def test_a_stuck_capture_stopped_and_ordered_again_by_the_same_turn(self) -> None:
        # CONFIRMING's retry: StopCaptureCmd then CaptureUtteranceCmd with one request_id
        self.make()
        self.listener.open()
        await self.order("t1")
        await self.bus.publish(StopCaptureCmd(request_id="t1"))
        await self.order("t1")
        self.play(("quiet", 10), ("loud", 5), ("quiet", 6)).to(20)
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t1")])

    async def test_push_to_talk_second_space_ends_the_capture_with_the_speech_so_far(self) -> None:
        self.make(CaptureMode.PUSH_TO_TALK)
        self.listener.open()
        await self.order("t1")
        f = self.play(("quiet", 10), ("loud", 5))
        f.to(13)
        await self.bus.publish(BargeInDetected())
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t1")])
        self.assertTrue(self.of(UtteranceCaptured)[0].audio == f.pcm(8, fed(13)), "not the speech so far")

    async def test_push_to_talk_second_space_before_any_speech_is_an_empty_transcript(self) -> None:
        self.make(CaptureMode.PUSH_TO_TALK)
        self.listener.open()
        await self.order("t1")
        self.play(("quiet", 4)).to(3)
        await self.bus.publish(BargeInDetected())
        await self.settle()
        self.assertEqual(self.results(), [("EmptyTranscript", "t1")])

    async def test_hands_free_ignores_barge_in_during_a_capture(self) -> None:
        self.make(CaptureMode.HANDS_FREE)
        self.listener.open()
        await self.order("t1")
        f = self.play(("quiet", 10), ("loud", 5), ("quiet", 6))
        f.to(13)
        await self.send(BargeInDetected())
        f.to(20)
        await self.settle()
        self.assertEqual(self.results(), [("UtteranceCaptured", "t1")])
        self.assertTrue(self.of(UtteranceCaptured)[0].audio == f.pcm(8, 20 * WINDOW), "cut short")

    async def test_without_a_microphone_a_capture_fails_at_once_for_its_turn(self) -> None:
        self.make(mic=FakeMicrophone(error=MicrophoneError(MIC_UNAVAILABLE)))
        with self.assertRaises(MicrophoneError):
            self.listener.open()
        await self.bus.publish(CaptureUtteranceCmd(request_id="t1"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertEqual((error.request_id, error.trigger), ("t1", CaptureUtteranceCmd))
        self.assertIsInstance(error.error, MicrophoneError)
        self.assertEqual(str(error.error), MIC_UNAVAILABLE)
