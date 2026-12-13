"""BargeInWorker on a real bus: the microphone's lifecycle and the barge-in events."""

import asyncio
import contextlib

from base_agent.bus import Outbox
from ready_agent.audio.listener import MIC_STOPPED, MIC_UNAVAILABLE, MicrophoneError
from ready_agent.messages import AudioUnavailable, BargeInCleared, BargeInDetected, BargeInSuspected
from ready_agent.session import CaptureMode
from ready_agent.workers.act.barge_in import BargeInWorker
from tests.ready_agent.test_listener_fakes import FakeMicrophone, Feeder, LoudnessVad, SpyListener, tape
from tests.support import BusTestCase, until


class BrokenVad(LoudnessVad):
    def load(self) -> None:
        raise OSError("the VAD model is missing")


class BargeInWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_bus()

    async def start(self, mode: CaptureMode, mic: FakeMicrophone | None = None) -> BargeInWorker:
        self.mic = mic if mic is not None else FakeMicrophone()
        self.listener = SpyListener(self.mic)
        worker = BargeInWorker(self.listener, capture_mode=mode)
        await worker.start()
        self.addAsyncCleanup(worker.stop)
        self.run_task = asyncio.create_task(worker.run(Outbox(self.bus, allowed=worker.publishes, owner="BargeIn")))
        self.addAsyncCleanup(self._cancel_run)
        return worker

    async def _cancel_run(self) -> None:
        self.run_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self.run_task

    def barge_ins(self) -> list[type]:
        kinds = (BargeInSuspected, BargeInDetected, BargeInCleared)
        return [type(m) for m in self.seen if isinstance(m, kinds)]

    async def test_hands_free_publishes_what_the_listener_hears(self) -> None:
        await self.start(CaptureMode.HANDS_FREE)
        # a sentence (suspected, then detected), silence, then a click (suspected, then cleared)
        Feeder(tape(("quiet", 10), ("loud", 6), ("quiet", 10), ("loud", 1), ("quiet", 6)), self.mic.feed).to(31)
        await until(lambda: len(self.barge_ins()) == 4)
        self.assertEqual(self.barge_ins(), [BargeInSuspected, BargeInDetected, BargeInSuspected, BargeInCleared])

    async def test_push_to_talk_leaves_barge_in_to_the_keys(self) -> None:
        await self.start(CaptureMode.PUSH_TO_TALK)
        self.assertIs(self.listener.barge_in_enabled, False)
        self.assertTrue(self.listener.available)  # the microphone is open for the captures

    async def test_a_microphone_that_cannot_open_is_reported_once_and_the_run_goes_on(self) -> None:
        with self.assertLogs("ready_agent.workers.act.barge_in", "WARNING"):
            await self.start(CaptureMode.HANDS_FREE, FakeMicrophone(error=MicrophoneError(MIC_UNAVAILABLE)))
        await until(lambda: self.of(AudioUnavailable))
        await self.settle()
        self.assertEqual([(m.device, m.reason) for m in self.of(AudioUnavailable)], [("microphone", MIC_UNAVAILABLE)])
        self.assertFalse(self.run_task.done())  # it idles: READy goes on with the keys

    async def test_a_microphone_that_stops_later_is_reported(self) -> None:
        await self.start(CaptureMode.PUSH_TO_TALK)
        with self.assertLogs("ready_agent.audio.listener", "WARNING"):
            self.mic.stop_by_itself()
            await until(lambda: self.of(AudioUnavailable))
        self.assertEqual(self.of(AudioUnavailable)[0].reason, MIC_STOPPED)

    async def test_stop_closes_the_microphone(self) -> None:
        worker = await self.start(CaptureMode.HANDS_FREE)
        await worker.stop()
        self.assertEqual(self.mic.closed, 1)
        self.assertFalse(self.listener.available)

    async def test_any_other_failure_aborts_the_start(self) -> None:
        listener = SpyListener(FakeMicrophone(), vad=BrokenVad())
        with self.assertRaisesRegex(OSError, "VAD model is missing"):
            await BargeInWorker(listener, capture_mode=CaptureMode.HANDS_FREE).start()
