"""The Speaker component, on a fake synthesizer and a fake output device driven block by block.

The fake synthesizer says every word as 10 samples of one level, so the audio that reached the
device tells what played, in which order, and whether anything was cut or repeated."""

import asyncio
import os
import threading
import unittest
from collections.abc import Callable
from functools import partial
from typing import Final

import numpy as np
import numpy.typing as npt

from ready_agent.audio.echo import EchoReference
from ready_agent.audio.speaker import Playback, SoundDeviceOutput, Speaker, SpeakerError, split_sentences
from ready_agent.audio.tts import Samples, load_kokoro
from ready_agent.settings import default_cache_dir
from tests.support import TIMEOUT, until

RATE: Final = 100  # samples per second, so a block of 10 frames is 0.1 s
BLOCK: Final = 10
WORD: Final = 10  # samples per word
TURN: Final = "turn-1"
LOGGER: Final = "ready_agent.audio.speaker"


class FakeSynthesizer:
    """Says each word of a text as WORD samples of its level (0.5 unless set); fails on "boom".
    A text can be held until the test releases it."""

    sample_rate = RATE

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.levels: dict[str, float] = {}
        self._held: dict[str, threading.Event] = {}

    def hold(self, text: str) -> threading.Event:
        return self._held.setdefault(text, threading.Event())

    def synthesize(self, text: str) -> Samples:
        self.calls.append(text)
        held = self._held.get(text)
        if held is not None and not held.wait(TIMEOUT):
            raise TimeoutError("the test never released the synthesis")
        if "boom" in text:
            raise RuntimeError("the model crashed")
        return np.full(WORD * len(text.split()), self.levels.get(text, 0.5), dtype=np.float32)


class FakeOutputDevice:
    """Plays a block only when the test calls pump(), and keeps everything it played."""

    sample_rate = RATE

    def __init__(self) -> None:
        self.render: Callable[[Samples], None] | None = None
        self.on_failure: Callable[[str], None] | None = None
        self.blocks: list[npt.NDArray[np.float32]] = []
        self.closed = False
        self.open_error: Exception | None = None

    def open(self, render: Callable[[Samples], None], on_failure: Callable[[str], None]) -> None:
        if self.open_error is not None:
            raise self.open_error
        self.render, self.on_failure = render, on_failure

    def close(self) -> None:
        self.render = None
        self.closed = True

    def pump(self, blocks: int = 1) -> npt.NDArray[np.float32]:
        """Play `blocks` blocks and return them."""
        if self.render is None:
            raise AssertionError("the stream is not open")
        start = len(self.blocks)
        for _ in range(blocks):
            block = np.full(BLOCK, np.nan, dtype=np.float32)  # the speaker must fill all of it
            self.render(block)
            self.blocks.append(block)
        return np.concatenate(self.blocks[start:])

    @property
    def audio(self) -> npt.NDArray[np.float32]:
        return np.concatenate(self.blocks) if self.blocks else np.zeros(0, dtype=np.float32)

    @property
    def heard(self) -> npt.NDArray[np.float32]:
        """What was played, silence left out."""
        audio = self.audio
        return audio[audio != 0]


async def pump_until(device: FakeOutputDevice, condition: Callable[[], object]) -> None:
    """Play blocks until `condition` holds, letting the event loop run between blocks."""
    async with asyncio.timeout(TIMEOUT):
        while not condition():
            device.pump()
            await asyncio.sleep(0)


def done(playback: Playback) -> bool:
    return playback._ended.done()


def tone(words: int, level: float = 0.5) -> npt.NDArray[np.float32]:
    return np.full(WORD * words, level, dtype=np.float32)


class SpeakerTestCase(unittest.IsolatedAsyncioTestCase):
    pause_s = 0.0

    async def asyncSetUp(self) -> None:
        self.synth = FakeSynthesizer()
        self.device = FakeOutputDevice()
        self.echo = EchoReference(RATE, capacity_s=10.0)
        self.speaker = Speaker(self.device, self.echo, lambda: self.synth, pause_s=self.pause_s)
        await self.speaker.start()

    async def asyncTearDown(self) -> None:
        for held in self.synth._held.values():
            held.set()
        await self.speaker.stop()

    async def play(self, playback: Playback) -> None:
        await pump_until(self.device, lambda: done(playback))


class PlaybackTests(SpeakerTestCase):
    async def test_a_sentence_plays_completely_then_finishes(self) -> None:
        playback = self.speaker.narrate(TURN, 0, "one two three")
        await self.play(playback)
        self.assertTrue(await playback.started())
        self.assertTrue(await playback.finished())
        np.testing.assert_array_equal(self.device.heard, tone(3))

    async def test_orders_play_one_at_a_time_in_order(self) -> None:
        self.synth.levels.update({"one two": 0.25, "three": 0.75, "Shall I?": 0.125})
        first = self.speaker.narrate(TURN, 0, "one two")
        second = self.speaker.narrate(TURN, 1, "three")
        prompt = self.speaker.prompt("turn-2", "Shall I?")
        await self.play(prompt)
        self.assertTrue(await first.finished() and await second.finished() and await prompt.finished())
        np.testing.assert_array_equal(self.device.heard, np.concatenate([tone(2, 0.25), tone(1, 0.75), tone(2, 0.125)]))

    async def test_the_next_sentence_is_synthesised_while_this_one_plays(self) -> None:
        first = self.speaker.narrate(TURN, 0, "one", next_text="two words")
        await until(lambda: self.synth.calls == ["one", "two words"])
        await self.play(first)
        await self.play(self.speaker.narrate(TURN, 1, "two words"))
        self.assertEqual(self.synth.calls, ["one", "two words"])  # not synthesised twice
        np.testing.assert_array_equal(self.device.heard, tone(3))

    async def test_an_answer_starts_after_its_first_sentence_is_synthesised(self) -> None:
        released = self.synth.hold("Second one here.")
        playback = self.speaker.answer(TURN, "First one.  Second one here.")
        await pump_until(self.device, lambda: len(self.device.heard) == WORD * 2)
        self.device.pump(5)
        self.assertFalse(done(playback))  # waiting for its second sentence, not finished
        released.set()
        await self.play(playback)
        self.assertTrue(await playback.finished())
        self.assertEqual(self.synth.calls, ["First one.", "Second one here."])
        np.testing.assert_array_equal(self.device.heard, tone(5))

    async def test_every_block_played_reaches_the_echo_reference_silence_included(self) -> None:
        self.device.pump(3)
        await self.play(self.speaker.narrate(TURN, 0, "one two"))
        self.device.pump(2)
        np.testing.assert_array_equal(self.echo.read(len(self.echo)), self.device.audio[-self.echo.capacity :])
        self.assertFalse(np.isnan(self.device.audio).any())


class PausedSpeakerTests(SpeakerTestCase):
    pause_s = 0.1  # one block

    async def test_a_pause_separates_consecutive_sentences(self) -> None:
        self.synth.levels.update({"one": 0.25, "two": 0.75})
        self.speaker.narrate(TURN, 0, "one")
        await self.play(self.speaker.narrate(TURN, 1, "two"))
        audio = self.device.audio
        end_of_first = np.flatnonzero(audio == 0.25)[-1]
        start_of_second = np.flatnonzero(audio == 0.75)[0]
        self.assertGreaterEqual(start_of_second - end_of_first - 1, RATE * self.pause_s)


class StopTests(SpeakerTestCase):
    async def test_a_stop_silences_the_next_block_and_reports_the_sentence_playing(self) -> None:
        playback = self.speaker.narrate(TURN, 3, "one two three four")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.assertEqual(self.speaker.cancel(TURN), 3)
        self.assertFalse(self.device.pump().any())
        self.assertTrue(await playback.started())
        self.assertFalse(await playback.finished())

    async def test_between_sentences_the_cursor_is_the_next_sentence(self) -> None:
        await self.play(self.speaker.narrate(TURN, 3, "one"))
        self.assertEqual(self.speaker.cancel(TURN), 4)

    async def test_no_narration_of_the_turn_means_no_cursor(self) -> None:
        answer = self.speaker.answer(TURN, "An answer that plays.")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.assertIsNone(self.speaker.cancel(TURN))  # answers never move the cursor
        self.assertFalse(await answer.finished())
        self.assertIsNone(self.speaker.cancel("never-played"))

    async def test_a_sentence_still_being_synthesised_has_not_moved_the_cursor(self) -> None:
        self.synth.hold("slow")
        playback = self.speaker.narrate(TURN, 5, "slow")
        await until(lambda: self.synth.calls == ["slow"])
        self.assertIsNone(self.speaker.cancel(TURN))
        self.assertFalse(await playback.started())
        self.assertFalse(await playback.finished())

    async def test_queued_and_later_orders_of_the_turn_are_dropped(self) -> None:
        self.synth.levels["other turn"] = 0.25
        playing = self.speaker.narrate(TURN, 0, "one two")
        queued = self.speaker.prompt(TURN, "queued")
        other = self.speaker.narrate("turn-2", 7, "other turn")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.speaker.cancel(TURN)
        later = self.speaker.narrate(TURN, 1, "later", next_text="never")
        for playback in (playing, queued, later):
            self.assertFalse(await playback.finished())
        self.assertFalse(await later.started())
        await self.play(other)
        self.assertTrue(await other.finished())  # a stop never silences another turn
        self.assertNotIn("later", self.synth.calls)
        self.assertNotIn("never", self.synth.calls)
        np.testing.assert_array_equal(self.device.heard[-WORD * 2 :], tone(2, 0.25))

    async def test_a_stop_of_another_turn_leaves_the_playback_alone(self) -> None:
        playback = self.speaker.narrate(TURN, 2, "one two")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.assertIsNone(self.speaker.cancel("older-turn"))
        await self.play(playback)
        self.assertTrue(await playback.finished())
        np.testing.assert_array_equal(self.device.heard, tone(2))

    async def test_the_remaining_sentences_of_a_stopped_answer_are_not_synthesised(self) -> None:
        self.synth.hold("Second.").set()
        third = self.synth.hold("Third.")
        answer = self.speaker.answer(TURN, "First. Second. Third. Fourth.")
        await until(lambda: "Third." in self.synth.calls)  # the synthesis thread is busy with it
        self.speaker.cancel(TURN)
        await asyncio.sleep(0)  # the cancellation reaches the executor's queue in a done callback
        third.set()
        await self.play(self.speaker.prompt("turn-2", "done"))
        self.assertFalse(await answer.finished())
        self.assertNotIn("Fourth.", self.synth.calls)


class PauseTests(SpeakerTestCase):
    async def test_a_paused_narration_keeps_its_place_and_does_not_finish(self) -> None:
        playback = self.speaker.narrate(TURN, 0, "one two three")
        await pump_until(self.device, lambda: len(self.device.heard) >= WORD)
        self.speaker.pause()
        self.assertFalse(self.device.pump(20).any())
        await asyncio.sleep(0)
        self.assertFalse(done(playback))
        self.assertEqual(self.speaker.cancel("other"), None)  # still paused, untouched
        self.speaker.resume()
        await self.play(playback)
        self.assertTrue(await playback.finished())
        np.testing.assert_array_equal(self.device.heard, tone(3))  # nothing lost, nothing repeated

    async def test_a_paused_narration_can_be_stopped_at_its_sentence(self) -> None:
        playback = self.speaker.narrate(TURN, 4, "one two")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.speaker.pause()
        self.assertEqual(self.speaker.cancel(TURN), 4)
        self.assertFalse(await playback.finished())

    async def test_a_sentence_ordered_during_the_suspicion_waits_for_it(self) -> None:
        first = self.speaker.narrate(TURN, 0, "one")
        await self.play(first)  # the user starts talking between two sentences
        self.speaker.pause()
        second = self.speaker.narrate(TURN, 1, "two three")
        heard = len(self.device.heard)
        self.device.pump(20)
        await asyncio.sleep(0)
        self.assertEqual(len(self.device.heard), heard)
        self.assertFalse(done(second))
        self.speaker.resume()
        await self.play(second)
        self.assertTrue(await second.finished())

    async def test_a_confirmed_barge_in_holds_nothing_new(self) -> None:
        held = self.speaker.narrate(TURN, 0, "one two")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.speaker.pause()
        self.speaker.release()
        self.device.pump(5)
        self.assertFalse(done(held))  # held until its turn is stopped
        self.assertEqual(self.speaker.cancel(TURN), 0)
        later = self.speaker.narrate("next turn", 1, "three")
        await self.play(later)
        self.assertTrue(await later.finished())

    async def test_a_prompt_is_not_paused(self) -> None:
        playback = self.speaker.prompt(TURN, "Shall I continue?")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        self.speaker.pause()
        await self.play(playback)
        self.assertTrue(await playback.finished())


class FailureTests(SpeakerTestCase):
    async def test_a_failed_synthesis_fails_its_order_only(self) -> None:
        failed = self.speaker.narrate(TURN, 0, "boom")
        with self.assertLogs(LOGGER, "WARNING"), self.assertRaisesRegex(SpeakerError, "synthesis failed") as caught:
            await failed.finished()
        self.assertIsInstance(caught.exception.__cause__, RuntimeError)
        self.assertFalse(await failed.started())
        await self.play(self.speaker.narrate(TURN, 1, "fine"))
        np.testing.assert_array_equal(self.device.heard, tone(1))

    async def test_a_failed_pre_synthesis_is_tried_again_by_its_order(self) -> None:
        with self.assertLogs(LOGGER, "WARNING") as logs:
            await self.play(self.speaker.narrate(TURN, 0, "one", next_text="boom"))
            with self.assertRaises(SpeakerError):
                await self.speaker.narrate(TURN, 1, "boom").finished()
        self.assertEqual(self.synth.calls.count("boom"), 2)
        self.assertEqual(len(logs.records), 2)  # each failure logged once

    async def test_a_device_failure_fails_the_playback_and_every_later_order(self) -> None:
        playback = self.speaker.narrate(TURN, 0, "one two")
        queued = self.speaker.answer(TURN, "Queued.")
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        assert self.device.on_failure is not None
        self.device.on_failure("the device was unplugged")
        for pending in (playback, queued, self.speaker.prompt("turn-2", "later")):
            with self.assertRaisesRegex(SpeakerError, "Check the output device"):
                await pending.finished()


class LifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_stop_ends_what_is_playing_and_closes_the_device(self) -> None:
        device = FakeOutputDevice()
        speaker = Speaker(device, EchoReference(RATE), FakeSynthesizer)
        await speaker.start()
        playing = speaker.narrate(TURN, 0, "one two")
        queued = speaker.prompt(TURN, "next")
        await pump_until(device, lambda: device.heard.size > 0)
        await speaker.stop()
        self.assertTrue(device.closed)
        self.assertFalse(await playing.finished())
        self.assertFalse(await queued.finished())
        with self.assertRaisesRegex(RuntimeError, "not started"):
            speaker.narrate(TURN, 1, "after")

    async def test_a_device_that_stops_asking_for_audio_fails_the_playback(self) -> None:
        speaker = Speaker(FakeOutputDevice(), EchoReference(RATE), FakeSynthesizer, stall_s=0.05)
        await speaker.start()
        try:
            with self.assertLogs(LOGGER, "ERROR"), self.assertRaisesRegex(SpeakerError, "Check the output device"):
                await speaker.narrate(TURN, 0, "never pumped").finished()  # the fake plays only when pumped
        finally:
            await speaker.stop()

    async def test_start_refuses_mismatched_sample_rates(self) -> None:
        speaker = Speaker(FakeOutputDevice(), EchoReference(RATE * 2), FakeSynthesizer)
        with self.assertRaisesRegex(ValueError, "sample rates"):
            await speaker.start()

    async def test_start_fails_when_the_device_cannot_open(self) -> None:
        device = FakeOutputDevice()
        device.open_error = SpeakerError("Cannot open the speaker")
        with self.assertRaises(SpeakerError):
            await Speaker(device, EchoReference(RATE), FakeSynthesizer).start()

    async def test_a_start_cancelled_while_the_device_opens_closes_it(self) -> None:
        device, opening, release = FakeOutputDevice(), threading.Event(), threading.Event()
        plain_open = device.open

        def slow_open(render: Callable[[Samples], None], on_failure: Callable[[str], None]) -> None:
            opening.set()
            release.wait(TIMEOUT)
            plain_open(render, on_failure)

        device.open = slow_open
        start = asyncio.create_task(Speaker(device, EchoReference(RATE), FakeSynthesizer).start())
        await asyncio.to_thread(opening.wait, TIMEOUT)
        start.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await start
        release.set()
        await until(lambda: device.closed)

    async def test_start_fails_when_the_model_cannot_load(self) -> None:
        def broken() -> FakeSynthesizer:
            raise FileNotFoundError("kokoro-v1.0.fp16.onnx")

        with self.assertRaises(FileNotFoundError):
            await Speaker(FakeOutputDevice(), EchoReference(RATE), broken).start()


class SplitSentencesTests(unittest.TestCase):
    def test_an_answer_is_split_into_sentences(self) -> None:
        self.assertEqual(
            split_sentences("Dr. Smith agreed.  It is  short! Is it?"), ["Dr. Smith agreed.", "It is short!", "Is it?"]
        )

    def test_blank_text_stays_one_silent_part(self) -> None:
        self.assertEqual(split_sentences("  "), ["  "])


@unittest.skipUnless(os.environ.get("READY_AUDIO_TESTS") == "1", "set READY_AUDIO_TESTS=1 to play through the speaker")
class RealSpeakerTests(unittest.IsolatedAsyncioTestCase):
    async def test_kokoro_reads_a_sentence_aloud_on_the_default_device(self) -> None:
        echo = EchoReference(24_000)
        load = partial(load_kokoro, default_cache_dir(), "fp16", "af_heart", 1.0)
        speaker = Speaker(SoundDeviceOutput(), echo, load)
        await speaker.start()
        try:
            async with asyncio.timeout(20):
                self.assertTrue(await speaker.narrate(TURN, 0, "This is READy, testing the speaker.").finished())
        finally:
            await speaker.stop()


if __name__ == "__main__":
    unittest.main()
