"""The listener: its decisions on synthetic audio (ListenerEngine, no thread), its thread and
lifecycle (Listener with a fake microphone), the PortAudio device and the echo canceller."""

import asyncio
import concurrent.futures
import contextlib
import dataclasses
import inspect
import threading
import time
import unittest
from collections.abc import Callable
from unittest.mock import patch

import numpy as np
import sounddevice as sd

from ready_agent.audio.echo import EchoReference
from ready_agent.audio.listener import (
    FRAME,
    MIC_OFF,
    MIC_STOPPED,
    MIC_UNAVAILABLE,
    BargeIn,
    Capture,
    Listener,
    ListenerEngine,
    ListenerTiming,
    LiveKitEchoCanceller,
    MicrophoneError,
    Pcm,
    SoundDeviceInput,
)
from ready_agent.audio.speaker import Speaker
from ready_agent.audio.vad import SAMPLE_RATE, WINDOW
from tests.ready_agent.test_listener_fakes import (
    TIMING,
    FakeMicrophone,
    Feeder,
    LoudnessVad,
    PassThroughCanceller,
    W,
    fed,
    tape,
)
from tests.support import TIMEOUT, until

S, D, C = BargeIn.SUSPECTED, BargeIn.DETECTED, BargeIn.CLEARED


def future() -> Capture:
    return concurrent.futures.Future()


def assert_audio(test: unittest.TestCase, audio: bytes | None, expected: bytes) -> None:
    """Compare captures without printing kilobytes of PCM."""
    test.assertIsNotNone(audio)
    if audio != expected:
        test.fail(f"{len(audio or b'') // 2} samples captured, {len(expected) // 2} expected, or not the same ones")


class EngineTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.signals: list[BargeIn] = []
        self.failures: list[str] = []
        self.canceller = PassThroughCanceller()

    def make(
        self,
        *,
        hands_free: bool = True,
        far_rate: int | None = None,
        input_rate: int = SAMPLE_RATE,
        timing: ListenerTiming = TIMING,
    ) -> ListenerEngine:
        return ListenerEngine(
            input_rate=input_rate,
            vad=LoudnessVad(),
            canceller=self.canceller,
            far_rate=far_rate,
            timing=timing,
            on_barge_in=self.signals.append if hands_free else None,
            on_failure=self.failures.append,
        )

    def play(self, engine: ListenerEngine, *parts: tuple[str, int]) -> Feeder:
        return Feeder(tape(*parts), engine.audio)


class BargeInTests(EngineTestCase):
    def test_speech_is_suspected_at_once_and_detected_after_the_verification(self) -> None:
        f = self.play(self.make(), ("quiet", 10), ("loud", 20))
        f.to(10)
        self.assertEqual(self.signals, [])
        f.to(11)
        self.assertEqual(self.signals, [S])  # the speaker pauses now
        f.to(13)
        self.assertEqual(self.signals, [S])
        f.to(14)  # 4 windows (verify_s) later
        self.assertEqual(self.signals, [S, D])

    def test_one_sentence_fires_once_and_the_next_one_fires_again(self) -> None:
        f = self.play(self.make(), ("quiet", 10), ("loud", 30), ("quiet", 5), ("loud", 5))
        f.to(45)
        self.assertEqual(self.signals, [S, D])  # still the same sentence, however long
        f.to(46)  # speech after end_silence_s: a new sentence
        self.assertEqual(self.signals, [S, D, S])

    def test_a_short_noise_is_cleared_and_cools_down(self) -> None:
        f = self.play(self.make(), ("quiet", 10), ("loud", 1), ("quiet", 3), ("loud", 10))
        f.to(14)
        self.assertEqual(self.signals, [S, C])  # the speaker resumes
        f.to(18)
        self.assertEqual(self.signals, [S, C])  # cooldown_s: 4 windows
        f.to(19)
        self.assertEqual(self.signals, [S, C, S])

    def test_half_of_the_verification_in_speech_is_enough(self) -> None:
        f = self.play(self.make(), ("quiet", 10), ("loud", 1), ("quiet", 1), ("loud", 1), ("quiet", 2))
        f.to(14)
        self.assertEqual(self.signals, [S, D])

    def test_push_to_talk_detects_no_barge_in(self) -> None:
        f = self.play(self.make(hands_free=False), ("quiet", 10), ("loud", 20))
        f.to(30)
        self.assertEqual(self.signals, [])

    def test_no_barge_in_while_capturing(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 20))
        engine.begin(future())
        f.to(30)
        self.assertEqual(self.signals, [])

    def test_a_capture_clears_the_suspicion_it_interrupts_and_keeps_the_speech(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 5), ("quiet", 5))
        f.to(12)
        self.assertEqual(self.signals, [S])
        capture = future()
        engine.begin(capture)
        self.assertEqual(self.signals, [S, C])  # a paused speaker is never left paused
        f.to(20)
        assert_audio(self, capture.result(0), f.pcm(8, 20 * WINDOW))

    def test_barge_in_comes_back_after_a_capture_but_not_for_the_captured_speech(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 50), ("quiet", 5), ("loud", 2))
        capture = future()
        engine.begin(capture)
        f.to(55)
        self.assertTrue(capture.done())  # cut at max_utterance_s while the user went on talking
        self.assertEqual(self.signals, [])
        f.to(66)
        self.assertEqual(self.signals, [S])


class CaptureTests(EngineTestCase):
    def test_from_the_onset_minus_the_preroll_until_the_end_silence(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 5), ("quiet", 10))
        capture = future()
        engine.begin(capture)
        f.to(19)
        self.assertFalse(capture.done())
        f.to(20)  # 5 windows (end_silence_s) of silence
        assert_audio(self, capture.result(0), f.pcm(8, 20 * WINDOW))

    def test_speech_going_on_when_the_capture_begins_is_taken_from_its_onset(self) -> None:
        # the barge-in case: the user has been talking for a while when the capture is ordered
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 10), ("quiet", 5))
        f.to(16)
        self.assertEqual(self.signals, [S, D])
        capture = future()
        engine.begin(capture)
        f.to(25)
        assert_audio(self, capture.result(0), f.pcm(8, 25 * WINDOW))

    def test_a_pause_shorter_than_the_end_silence_is_still_speech_going_on(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 4), ("quiet", 3), ("loud", 2), ("quiet", 6))
        f.to(17)
        capture = future()
        engine.begin(capture)
        f.to(24)
        assert_audio(self, capture.result(0), f.pcm(8, 24 * WINDOW))

    def test_speech_that_ended_before_the_capture_is_left_out(self) -> None:
        engine = self.make(hands_free=False)
        f = self.play(engine, ("quiet", 10), ("loud", 4), ("quiet", 6), ("loud", 3), ("quiet", 6))
        f.to(20)
        capture = future()
        engine.begin(capture)
        f.to(28)
        assert_audio(self, capture.result(0), f.pcm(18, 28 * WINDOW))

    def test_the_look_back_is_limited_to_the_history(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 5), ("loud", 35), ("quiet", 5))
        f.to(40)
        capture = future()
        engine.begin(capture)
        f.to(45)
        assert_audio(self, capture.result(0), f.pcm(10, 45 * WINDOW))  # history_s: 30 windows back

    # windows: the narration's echo scored as speech (10-13) just before the capture begins (14),
    # the user's question after a pause longer than end_silence_s (22-26)
    ECHO_THEN_QUESTION = (("quiet", 10), ("loud", 4), ("quiet", 8), ("loud", 5), ("quiet", 6))

    def test_push_to_talk_never_takes_the_speech_before_the_capture(self) -> None:
        engine = self.make(hands_free=False)
        f = self.play(engine, *self.ECHO_THEN_QUESTION)
        f.to(14)
        capture = future()
        engine.begin(capture)
        f.to(31)
        self.assertFalse(capture.done())  # the echo alone did not make an utterance
        f.to(32)
        assert_audio(self, capture.result(0), f.pcm(20, 32 * WINDOW))  # the question, with its pre-roll

    def test_push_to_talk_keeps_the_preroll_of_speech_that_starts_with_the_capture(self) -> None:
        engine = self.make(hands_free=False)
        f = self.play(engine, ("quiet", 10), ("loud", 5), ("quiet", 10))
        f.to(11)  # the user starts talking as they press Space
        capture = future()
        engine.begin(capture)
        f.to(20)
        assert_audio(self, capture.result(0), f.pcm(9, 20 * WINDOW))  # its first window after the begin (11), pre-roll

    def test_hands_free_takes_the_speech_going_on_as_the_barge_in_that_led_to_the_capture(self) -> None:
        engine = self.make()
        f = self.play(engine, *self.ECHO_THEN_QUESTION)
        f.to(14)
        capture = future()
        engine.begin(capture)
        f.to(19)
        assert_audio(self, capture.result(0), f.pcm(8, 19 * WINDOW))

    def test_an_utterance_is_cut_at_the_maximum(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 50))
        capture = future()
        engine.begin(capture)
        f.to(47)
        self.assertFalse(capture.done())
        f.to(48)
        assert_audio(self, capture.result(0), f.pcm(8, 48 * WINDOW))  # 40 windows in all

    def test_nobody_speaking_returns_none_after_the_timeout(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 30))
        f.to(5)
        capture = future()
        engine.begin(capture)
        f.to(24)
        self.assertFalse(capture.done())
        f.to(25)  # 20 windows after the capture began
        self.assertIsNone(capture.result(0))

    def test_ending_keeps_the_speech_so_far(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 5))
        capture = future()
        engine.begin(capture)
        f.to(13)
        engine.finish(None, keep=True)
        assert_audio(self, capture.result(0), f.pcm(8, fed(13)))  # up to the last sample heard

    def test_ending_before_any_speech_returns_none(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 5))
        capture = future()
        engine.begin(capture)
        f.to(3)
        engine.finish(None, keep=True)
        self.assertIsNone(capture.result(0))

    def test_cancelling_returns_none(self) -> None:
        engine = self.make()
        f = self.play(engine, ("quiet", 10), ("loud", 5))
        capture = future()
        engine.begin(capture)
        f.to(13)
        engine.finish(None, keep=False)
        self.assertIsNone(capture.result(0))

    def test_a_new_capture_replaces_the_running_one(self) -> None:
        engine = self.make()
        first, second = future(), future()
        engine.begin(first)
        engine.begin(second)
        self.assertIsNone(first.result(0))
        engine.finish(first, keep=False)  # aimed at the replaced one: no effect
        self.assertFalse(second.done())
        engine.finish(second, keep=False)
        self.assertIsNone(second.result(0))

    def test_a_capture_given_up_before_it_began_changes_nothing(self) -> None:
        engine = self.make()
        running, abandoned = future(), future()
        engine.begin(running)
        abandoned.cancel()
        engine.begin(abandoned)
        self.assertFalse(running.done())


def level(index: int) -> float:
    """A reference sample that says which block of the speaker it comes from."""
    return (index + 1) / 100


def levels(far: list[tuple[Pcm, int]]) -> list[int]:
    """The speaker block each frame was cancelled against (-1: silence), from the canceller's record."""
    return [round(int(frame[0]) / 327.67) - 1 if frame.any() else -1 for frame, _ in far]


class EchoAndDeviceTests(EngineTestCase):
    def test_each_frame_is_cancelled_against_the_reference_that_came_with_its_block(self) -> None:
        engine = self.make(far_rate=24_000)
        for block in range(5):
            engine.audio(np.ones(FRAME, dtype=np.int16), np.full(240, level(block), dtype=np.float32))
        self.assertEqual(levels(self.canceller.far), [0, 1, 2, 3, 4])
        far, rate = self.canceller.far[0]
        self.assertEqual((len(far), rate, int(far[0])), (240, 24_000, 327))

    def test_a_device_at_another_rate_keeps_each_reference_with_its_own_audio(self) -> None:
        engine = self.make(far_rate=24_000, input_rate=48_000)
        for block in range(100):  # one second; the resampler holds a few blocks back
            engine.audio(np.full(480, 100, dtype=np.int16), np.full(240, level(block % 50), dtype=np.float32))
        frames = self.canceller.frames
        self.assertTrue(95 <= frames <= 100, frames)
        self.assertEqual(levels(self.canceller.far), [block % 50 for block in range(frames)])

    def test_without_a_reference_the_far_end_is_silence(self) -> None:
        self.play(self.make(), ("quiet", 2)).to(1)
        far, rate = self.canceller.far[0]
        self.assertEqual((len(far), rate), (FRAME, SAMPLE_RATE))
        self.assertFalse(far.any())

    def test_a_device_at_another_rate_is_resampled_to_16_khz(self) -> None:
        engine = self.make(input_rate=48_000)
        for _ in range(100):  # one second
            engine.audio(np.full(480, 100, dtype=np.int16))
        self.assertTrue(95 <= self.canceller.frames <= 100, self.canceller.frames)

    def test_pure_digital_silence_means_no_permission(self) -> None:
        engine = self.make(timing=dataclasses.replace(TIMING, mute_check_s=10 * W))
        capture = future()
        engine.begin(capture)
        for _ in range(32):  # 10 windows
            engine.audio(np.zeros(FRAME, dtype=np.int16))
        self.assertEqual(self.failures, [MIC_UNAVAILABLE])
        self.assertIsInstance(capture.exception(0), MicrophoneError)
        later = future()
        engine.begin(later)
        self.assertEqual(str(later.exception(0)), MIC_UNAVAILABLE)

    def test_a_live_microphone_is_never_taken_for_a_muted_one(self) -> None:
        engine = self.make(timing=dataclasses.replace(TIMING, mute_check_s=10 * W))
        engine.audio(np.ones(FRAME, dtype=np.int16))
        for _ in range(100):
            engine.audio(np.zeros(FRAME, dtype=np.int16))
        self.assertEqual(self.failures, [])

    def test_a_failure_clears_the_suspicion_and_is_reported_once(self) -> None:
        engine = self.make()
        self.play(engine, ("quiet", 10), ("loud", 3)).to(12)
        engine.fail("broken")
        engine.fail("broken again")
        self.assertEqual(self.signals, [S, C])
        self.assertEqual(self.failures, ["broken"])


class ListenerTimingTests(unittest.TestCase):
    def test_bad_timings_are_refused(self) -> None:
        for bad in ({"verify_s": 0}, {"preroll_s": -1}, {"min_speech": 1.5}, {"history_s": 0.5}):
            with self.subTest(bad), self.assertRaises(ValueError):
                ListenerTiming(**bad)

    def test_a_stall_limit_must_be_positive(self) -> None:
        with self.assertRaisesRegex(ValueError, "stall_s"):
            Listener(FakeMicrophone(), vad=LoudnessVad(), canceller=PassThroughCanceller(), stall_s=0)

    def test_the_microphone_waits_out_a_stall_as_long_as_the_speaker_does(self) -> None:
        # a stalled microphone is off for the rest of the run: a hiccup the speaker survives must not do that
        default = inspect.signature(Listener).parameters["stall_s"].default
        self.assertEqual(default, inspect.signature(Speaker).parameters["stall_s"].default)
        self.assertGreaterEqual(default, 5.0)


class GatedCanceller(PassThroughCanceller):
    """A PassThroughCanceller that holds the listener's thread while `gate` is clear: a listener
    that falls behind the microphone."""

    def __init__(self) -> None:
        super().__init__()
        self.gate = threading.Event()
        self.gate.set()

    def process(self, near: Pcm, far: Pcm, far_rate: int) -> Pcm:
        self.gate.wait(TIMEOUT)
        return super().process(near, far, far_rate)


class ListenerTests(unittest.IsolatedAsyncioTestCase):
    def make(
        self,
        mic: FakeMicrophone | None = None,
        vad: LoudnessVad | None = None,
        *,
        echo: EchoReference | None = None,
        stall_s: float = 2.0,
    ) -> Listener:
        self.mic = mic if mic is not None else FakeMicrophone()
        self.vad = vad if vad is not None else LoudnessVad()
        self.canceller = GatedCanceller()
        listener = Listener(
            self.mic,
            vad=self.vad,
            canceller=self.canceller,
            echo=echo,
            timing=TIMING,
            output_latency_s=0.1,
            stall_s=stall_s,
        )
        self.addCleanup(listener.close)
        return listener

    async def begin(self, listener: Listener) -> asyncio.Task[bytes | None]:
        task = asyncio.create_task(listener.capture())
        await asyncio.sleep(0)  # its first step queues the capture, ahead of any later audio
        return task

    async def test_open_loads_the_vad_opens_the_device_and_sets_the_echo_delay(self) -> None:
        listener = self.make()
        self.assertFalse(listener.available)
        listener.open()
        self.assertTrue(listener.available)
        self.assertEqual((self.vad.loads, self.vad.resets, self.mic.opened), (1, 1, 1))
        self.assertEqual(self.canceller.delay_ms, 120)  # input 20 ms + output 100 ms
        with self.assertRaises(RuntimeError):
            listener.open()

    async def test_a_capture_runs_in_the_listener_thread(self) -> None:
        listener = self.make()
        listener.open()
        task = await self.begin(listener)
        f = Feeder(tape(("quiet", 10), ("loud", 5), ("quiet", 5)), self.mic.feed)
        f.to(20)
        assert_audio(self, await asyncio.wait_for(task, TIMEOUT), f.pcm(8, 20 * WINDOW))

    async def test_ending_and_cancelling_go_through_the_thread_in_order(self) -> None:
        listener = self.make()
        listener.open()
        task = await self.begin(listener)
        f = Feeder(tape(("quiet", 10), ("loud", 10)), self.mic.feed)
        f.to(13)
        listener.end_capture()
        assert_audio(self, await asyncio.wait_for(task, TIMEOUT), f.pcm(8, fed(13)))
        task = await self.begin(listener)
        listener.cancel_capture()
        self.assertIsNone(await asyncio.wait_for(task, TIMEOUT))

    async def test_a_microphone_that_cannot_open_makes_every_capture_fail_at_once(self) -> None:
        listener = self.make(FakeMicrophone(error=MicrophoneError(MIC_UNAVAILABLE)))
        with self.assertRaises(MicrophoneError):
            listener.open()
        self.assertFalse(listener.available)
        with self.assertRaisesRegex(MicrophoneError, "System Settings > Privacy & Security > Microphone"):
            await listener.capture()

    async def test_a_close_while_the_device_opens_leaves_nothing_running(self) -> None:
        mic, opening, closed = FakeMicrophone(), threading.Event(), threading.Event()
        plain_open = mic.open

        def slow_open(on_block: Callable[[Pcm], None], on_stopped: Callable[[], None]) -> None:
            opening.set()
            closed.wait(TIMEOUT)
            plain_open(on_block, on_stopped)

        mic.open = slow_open
        listener = self.make(mic)
        opened = asyncio.create_task(asyncio.to_thread(listener.open))
        await asyncio.to_thread(opening.wait, TIMEOUT)
        listener.close()
        closed.set()
        with self.assertRaisesRegex(MicrophoneError, MIC_OFF):
            await opened
        self.assertEqual(mic.closed, 2)  # by close(), then by open() for the stream it opened late
        self.assertFalse(listener.available)
        self.assertFalse(any(t.name == "ready-listener" for t in threading.enumerate()))

    async def test_a_capture_before_open_fails(self) -> None:
        with self.assertRaisesRegex(MicrophoneError, MIC_OFF):
            await self.make().capture()

    async def test_a_microphone_that_stops_by_itself_is_reported(self) -> None:
        listener = self.make()
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        task = await self.begin(listener)
        with self.assertLogs("ready_agent.audio.listener", "WARNING"):
            self.mic.stop_by_itself()
            with self.assertRaisesRegex(MicrophoneError, MIC_STOPPED):
                await asyncio.wait_for(task, TIMEOUT)
            await until(lambda: failures == [MIC_STOPPED])
        self.assertFalse(listener.available)
        with self.assertRaisesRegex(MicrophoneError, MIC_STOPPED):
            await listener.capture()

    async def test_a_microphone_that_stops_delivering_without_a_word_is_reported(self) -> None:
        listener = self.make(stall_s=0.2)
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        Feeder(tape(("quiet", 10)), self.mic.feed).to(5)  # a quiet room, then nothing at all
        task = await self.begin(listener)
        with self.assertLogs("ready_agent.audio.listener", "WARNING") as logs:
            with self.assertRaisesRegex(MicrophoneError, MIC_STOPPED):
                await asyncio.wait_for(task, TIMEOUT)
            await until(lambda: failures == [MIC_STOPPED])
        self.assertIn("no audio for 0.2 s", logs.output[0])
        self.assertFalse(listener.available)

    async def test_a_barge_in_being_verified_is_cleared_when_the_microphone_stalls(self) -> None:
        listener = self.make(stall_s=0.2)
        signals: list[BargeIn] = []
        listener.open(on_barge_in=signals.append, on_failure=lambda reason: None)
        with self.assertLogs("ready_agent.audio.listener", "WARNING"):
            Feeder(tape(("quiet", 10), ("loud", 2)), self.mic.feed).to(11)
            await until(lambda: signals == [S, C])  # the paused speaker is not left paused

    async def test_a_device_that_has_not_started_yet_is_not_a_stall(self) -> None:
        listener = self.make(stall_s=0.05)
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        await asyncio.sleep(0.2)  # no block yet: the device may still be starting
        self.assertEqual(failures, [])
        self.assertTrue(listener.available)

    async def test_a_steady_microphone_is_never_taken_for_a_stopped_one(self) -> None:
        listener = self.make(stall_s=0.3)
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        task = await self.begin(listener)
        for _ in range(30):  # 0.6 s of blocks, one every 20 ms
            self.mic.feed(np.full(FRAME, 3, dtype=np.int16))
            await asyncio.sleep(0.02)
        self.assertEqual(failures, [])
        self.assertFalse(task.done())  # still waiting for speech
        listener.cancel_capture()
        self.assertIsNone(await asyncio.wait_for(task, TIMEOUT))

    async def test_a_pause_shorter_than_the_stall_limit_is_waited_out(self) -> None:
        listener = self.make(stall_s=1.0)
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        task = await self.begin(listener)
        block = np.full(FRAME, 3, dtype=np.int16)
        self.mic.feed(block)
        await until(lambda: self.canceller.frames > 0)  # the watch has begun
        await asyncio.sleep(0.3)  # a hiccup: no block at all
        for _ in range(5):
            self.mic.feed(block)
            await asyncio.sleep(0.02)
        self.assertEqual(failures, [])
        self.assertTrue(listener.available)
        listener.cancel_capture()
        self.assertIsNone(await asyncio.wait_for(task, TIMEOUT))

    async def test_closing_is_neither_slowed_nor_taken_for_a_stall(self) -> None:
        listener = self.make(stall_s=1.0)
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        Feeder(tape(("quiet", 2)), self.mic.feed).to(1)
        await until(lambda: self.canceller.frames > 0)  # the watch has begun
        started = time.monotonic()
        listener.close()
        self.assertLess(time.monotonic() - started, 0.5)  # its thread does not wait out the stall
        self.assertFalse(any(t.name == "ready-listener" for t in threading.enumerate()))
        self.assertEqual(failures, [])

    async def test_a_listener_that_falls_behind_keeps_each_block_with_its_reference(self) -> None:
        echo = EchoReference(24_000)
        listener = self.make(echo=echo)
        listener.open()
        self.canceller.gate.clear()  # the listener's thread is busy: 300 ms of blocks queue up
        for tick in range(30):  # a 10 ms microphone block per tick, a 20 ms speaker block every other tick
            if tick % 2 == 0:
                echo.write(np.full(480, level(tick // 2), dtype=np.float32))
            self.mic.feed(np.full(FRAME, 3, dtype=np.int16))
        self.canceller.gate.set()
        await until(lambda: self.canceller.frames == 30)
        self.assertEqual(levels(self.canceller.far), [tick // 2 for tick in range(30)])

    async def test_what_the_speaker_played_before_the_listener_started_is_skipped(self) -> None:
        echo = EchoReference(24_000)
        echo.write(np.zeros(24_000 - 960, dtype=np.float32))  # a second of silence nobody read
        echo.write(np.full(960, 0.5, dtype=np.float32))  # what is playing now: MAX_FAR_BACKLOG_S
        listener = self.make(echo=echo)
        listener.open()
        self.mic.feed(np.full(FRAME, 3, dtype=np.int16))
        await until(lambda: self.canceller.frames == 1)
        far, rate = self.canceller.far[0]
        self.assertEqual((len(far), rate), (240, 24_000))  # 10 ms, at the reference's own rate
        self.assertTrue(np.all(far == 16383), "the reference lags behind the echo")
        self.assertEqual(len(echo), 960 - 240)

    async def test_the_reference_of_a_device_at_another_rate_is_as_long_as_its_blocks(self) -> None:
        echo = EchoReference(24_000)
        listener = self.make(FakeMicrophone(22_050), echo=echo)
        listener.open()
        taken: list[int] = []
        for _ in range(100):  # 10 ms blocks of 220 samples: 239.46 samples of the reference each
            echo.write(np.zeros(960 - len(echo), dtype=np.float32))  # MAX_FAR_BACKLOG_S is waiting
            self.mic.feed(np.full(220, 3, dtype=np.int16))
            taken.append(960 - len(echo))
        self.assertEqual(taken[:3], [239, 239, 240])
        self.assertEqual(sum(taken), 100 * 220 * 24_000 // 22_050)  # the remainders add up: no drift

    async def test_a_failing_vad_is_reported_as_a_microphone_error(self) -> None:
        listener = self.make(vad=LoudnessVad(fail=True))
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        task = await self.begin(listener)
        with self.assertLogs("ready_agent.audio.listener", "ERROR"):
            Feeder(tape(("quiet", 2)), self.mic.feed).to(1)
            with self.assertRaisesRegex(MicrophoneError, "Microphone error: inference failed"):
                await asyncio.wait_for(task, TIMEOUT)
            await until(lambda: failures == ["Microphone error: inference failed"])

    async def test_a_failing_callback_does_not_stop_the_microphone(self) -> None:
        def broken(what: BargeIn) -> None:
            raise RuntimeError("bug")

        listener = self.make()
        listener.open(on_barge_in=broken)
        f = Feeder(tape(("quiet", 10), ("loud", 1), ("quiet", 30)), self.mic.feed)
        with self.assertLogs("ready_agent.audio.listener", "ERROR") as logs:
            f.to(14)  # suspected, then cleared: both callbacks fail
            await until(lambda: len(logs.records) == 2)
        f.to(16)  # the noise is over
        task = await self.begin(listener)
        f.to(36)
        self.assertIsNone(await asyncio.wait_for(task, TIMEOUT))  # 20 windows of silence: still listening
        self.assertTrue(listener.available)

    async def test_closing_fails_a_running_capture_and_closes_the_device_once(self) -> None:
        listener = self.make()
        listener.open()
        task = await self.begin(listener)
        listener.close()
        with self.assertRaisesRegex(MicrophoneError, MIC_OFF):
            await asyncio.wait_for(task, TIMEOUT)
        listener.close()
        self.assertEqual(self.mic.closed, 1)
        self.assertFalse(listener.available)
        with self.assertRaises(MicrophoneError):
            await listener.capture()

    async def test_a_cancelled_capture_frees_the_microphone(self) -> None:
        listener = self.make()
        signals: list[BargeIn] = []
        listener.open(on_barge_in=signals.append)
        task = await self.begin(listener)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        Feeder(tape(("quiet", 10), ("loud", 2)), self.mic.feed).to(11)
        await until(lambda: signals == [S])  # barge-in is back: nothing is capturing


def hold_the_gil(seconds: float) -> None:
    """Keep every other Python thread waiting for about `seconds`: one long builtin call, as a
    native library that does not release the GIL makes."""
    probe = 1_000_000
    started = time.perf_counter()
    sum(range(probe))
    sum(range(round(probe * seconds / (time.perf_counter() - started))))


class HeldUpProcessTests(unittest.TestCase):
    def test_a_process_held_up_past_the_stall_limit_is_not_a_stopped_microphone(self) -> None:
        mic, canceller = FakeMicrophone(), PassThroughCanceller()
        listener = Listener(mic, vad=LoudnessVad(), canceller=canceller, timing=TIMING, stall_s=0.1)
        self.addCleanup(listener.close)
        failures: list[str] = []
        listener.open(on_failure=failures.append)
        delivering = threading.Event()
        delivering.set()

        def device() -> None:  # PortAudio's thread: a block every 10 ms, while it gets the GIL
            while delivering.is_set():
                mic.feed(np.full(FRAME, 3, dtype=np.int16))
                time.sleep(0.01)

        feeder = threading.Thread(target=device, daemon=True)
        feeder.start()
        started = time.monotonic()
        while not canceller.frames and time.monotonic() - started < TIMEOUT:
            time.sleep(0.001)  # the watch has begun
        hold_the_gil(0.3)  # the listener's thread wakes up past the stall limit, as the device does
        time.sleep(0.2)
        delivering.clear()
        feeder.join(TIMEOUT)
        listener.close()
        self.assertEqual(failures, [])
        self.assertGreater(canceller.frames, 10)


class SoundDeviceInputTests(unittest.TestCase):
    def test_opens_at_16_khz_when_the_device_supports_it_and_hands_over_copies(self) -> None:
        blocks: list[np.ndarray] = []
        with patch.object(sd, "check_input_settings"), patch.object(sd, "InputStream") as stream_class:
            stream_class.return_value.latency = 0.03
            mic = SoundDeviceInput("2")
            mic.open(blocks.append, lambda: None)
        settings = stream_class.call_args.kwargs
        self.assertEqual(
            (
                settings["samplerate"],
                settings["blocksize"],
                settings["device"],
                settings["channels"],
                settings["dtype"],
            ),
            (16_000, 160, 2, 1, "int16"),
        )
        stream_class.return_value.start.assert_called_once()
        self.assertEqual((mic.sample_rate, mic.latency_s), (16_000, 0.03))
        indata = np.arange(160, dtype=np.int16).reshape(160, 1)
        settings["callback"](indata, 160, None, None)
        np.testing.assert_array_equal(blocks[0], indata[:, 0])
        self.assertFalse(np.shares_memory(blocks[0], indata))  # PortAudio reuses its buffer
        mic.close()
        mic.close()
        stream_class.return_value.close.assert_called_once()

    def test_falls_back_to_the_rate_of_the_device(self) -> None:
        with (
            patch.object(sd, "check_input_settings", side_effect=sd.PortAudioError("Invalid sample rate")),
            patch.object(sd, "query_devices", return_value={"default_samplerate": 48_000.0}),
            patch.object(sd, "InputStream") as stream_class,
        ):
            stream_class.return_value.latency = 0.01
            mic = SoundDeviceInput()
            rates_at_start: list[int] = []  # the first blocks may come before start() returns
            stream_class.return_value.start.side_effect = lambda: rates_at_start.append(mic.sample_rate)
            mic.open(lambda block: None, lambda: None)
        self.assertEqual(
            (stream_class.call_args.kwargs["samplerate"], stream_class.call_args.kwargs["blocksize"]), (48_000, 480)
        )
        self.assertEqual((mic.sample_rate, rates_at_start), (48_000, [48_000]))

    def test_a_device_that_cannot_open_is_a_clear_microphone_error(self) -> None:
        with (
            patch.object(sd, "check_input_settings"),
            patch.object(sd, "InputStream", side_effect=sd.PortAudioError("Error opening InputStream")),
            self.assertLogs("ready_agent.audio.listener", "WARNING"),
            self.assertRaisesRegex(MicrophoneError, "^Microphone not available: allow your terminal"),
        ):
            SoundDeviceInput().open(lambda block: None, lambda: None)

    def test_an_unknown_device_is_named(self) -> None:
        with (
            patch.object(sd, "check_input_settings", side_effect=ValueError("No input device matching 'Yeti'")),
            self.assertLogs("ready_agent.audio.listener", "WARNING"),
            self.assertRaisesRegex(MicrophoneError, "'Yeti' not found"),
        ):
            SoundDeviceInput("Yeti").open(lambda block: None, lambda: None)

    def test_a_stream_that_cannot_start_is_closed(self) -> None:
        with patch.object(sd, "check_input_settings"), patch.object(sd, "InputStream") as stream_class:
            stream_class.return_value.start.side_effect = sd.PortAudioError("Internal PortAudio error")
            with self.assertLogs("ready_agent.audio.listener", "WARNING"), self.assertRaises(MicrophoneError):
                SoundDeviceInput().open(lambda block: None, lambda: None)
        stream_class.return_value.close.assert_called_once()


class LiveKitEchoCancellerTests(unittest.TestCase):
    def test_cleans_a_16_khz_frame_against_a_24_khz_reference(self) -> None:
        canceller = LiveKitEchoCanceller()
        canceller.set_delay_ms(120)
        near = (np.sin(np.arange(FRAME) / 5) * 3000).astype(np.int16)
        clean = canceller.process(near, np.zeros(240, dtype=np.int16), 24_000)
        self.assertEqual((clean.dtype, len(clean)), (np.dtype(np.int16), FRAME))


if __name__ == "__main__":
    unittest.main()
