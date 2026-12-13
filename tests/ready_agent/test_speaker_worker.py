"""SpeakerWorker on a real EventBus: speech orders in, results out, as the state machine expects."""

import unittest
from dataclasses import fields
from typing import Final

import numpy as np

from base_agent.bus.bus_message import ErrorMessage, TurnEvent
from base_agent.runtime import attach
from ready_agent.audio.echo import EchoReference
from ready_agent.audio.speaker import Speaker
from ready_agent.messages import (
    AnswerFinished,
    BargeInCleared,
    BargeInDetected,
    BargeInSuspected,
    PlaybackResumed,
    PromptSpoken,
    ResumeFromCmd,
    SentencePlayed,
    SpeakAnswerCmd,
    SpeakPromptCmd,
    SpeakSentenceCmd,
    Stopped,
    StopTTSCmd,
)
from ready_agent.workers.react.speaker import SpeakerWorker
from tests.ready_agent.test_speaker import RATE, WORD, FakeOutputDevice, FakeSynthesizer, pump_until, tone
from tests.support import BusTestCase, until

TURN: Final = "reading-turn"
LISTENING: Final = "listening-turn"
_ENVELOPE: Final = ("timestamp", "priority", "request_id")


class SpeakerWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.synth = FakeSynthesizer()
        self.device = FakeOutputDevice()
        self.worker = SpeakerWorker(Speaker(self.device, EchoReference(RATE), lambda: self.synth, pause_s=0.0))
        attach(self.bus, self.worker)
        await self.worker.start()

    async def asyncTearDown(self) -> None:
        await self.worker.stop()
        self.assertTrue(self.device.closed)
        await super().asyncTearDown()

    def results(self, *kinds: type[TurnEvent]) -> list[tuple[object, ...]]:
        """The results of these kinds, in order, as (kind, request_id, *payload) without timestamps."""
        return [
            (type(m).__name__, m.request_id, *(getattr(m, f.name) for f in fields(m) if f.name not in _ENVELOPE))
            for m in self.seen
            if isinstance(m, kinds) and isinstance(m, TurnEvent)
        ]

    async def test_a_sentence_is_reported_once_its_audio_has_completely_played(self) -> None:
        self.run_bus()
        await self.bus.publish(SpeakSentenceCmd(index=2, text="one two three", next_text="four", request_id=TURN))
        await pump_until(self.device, lambda: len(self.device.heard) == WORD * 2)
        self.assertEqual(self.of(SentencePlayed), [])
        await pump_until(self.device, lambda: self.of(SentencePlayed))
        self.assertEqual(self.results(SentencePlayed), [("SentencePlayed", TURN, 2)])
        np.testing.assert_array_equal(self.device.heard, tone(3))
        self.assertEqual(self.synth.calls, ["one two three", "four"])

    async def test_a_resumed_sentence_is_reported_when_it_starts_and_when_it_ends(self) -> None:
        self.run_bus()
        await self.bus.publish(ResumeFromCmd(index=5, text="one two", request_id=TURN))
        await pump_until(self.device, lambda: self.of(SentencePlayed))
        self.assertEqual(
            self.results(PlaybackResumed, SentencePlayed), [("PlaybackResumed", TURN, 5), ("SentencePlayed", TURN, 5)]
        )

    async def test_answers_and_prompts_report_their_end(self) -> None:
        self.run_bus()
        await self.bus.publish(SpeakAnswerCmd(answer="It is. It was.", request_id="answering"))
        await self.bus.publish(SpeakPromptCmd(text="Shall I continue?", request_id="confirming"))
        await pump_until(self.device, lambda: self.of(PromptSpoken))
        expected = [("AnswerFinished", "answering"), ("PromptSpoken", "confirming")]
        self.assertEqual(self.results(AnswerFinished, PromptSpoken), expected)
        np.testing.assert_array_equal(self.device.heard, tone(7))

    async def test_a_stop_reports_the_sentence_playing_and_its_order_publishes_nothing(self) -> None:
        self.run_bus()
        await self.bus.publish(SpeakSentenceCmd(index=4, text="one two three", request_id=TURN))
        await pump_until(self.device, lambda: len(self.device.heard) > 0)
        await self.bus.publish(StopTTSCmd(cancels=TURN, request_id=LISTENING))
        await until(lambda: self.of(Stopped))
        self.device.pump(10)
        await self.settle()  # the order's handler has returned
        self.assertEqual(self.results(Stopped), [("Stopped", LISTENING, 4)])
        self.assertEqual(self.of(SentencePlayed), [])
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_a_stop_between_sentences_reports_the_next_one(self) -> None:
        self.run_bus()
        await self.bus.publish(SpeakSentenceCmd(index=4, text="one", request_id=TURN))
        await pump_until(self.device, lambda: self.of(SentencePlayed))
        await self.bus.publish(StopTTSCmd(cancels=TURN, request_id=LISTENING))
        await self.settle()
        self.assertEqual(self.results(Stopped), [("Stopped", LISTENING, 5)])

    async def test_a_stop_that_overtakes_the_orders_of_its_turn_drops_them(self) -> None:
        await self.bus.publish(SpeakSentenceCmd(index=0, text="one", next_text="two", request_id=TURN))
        await self.bus.publish(SpeakPromptCmd(text="Shall I continue?", request_id=TURN))
        await self.bus.publish(StopTTSCmd(cancels=TURN, request_id=TURN))  # HIGH: dispatched first
        self.run_bus()
        await self.settle()
        self.device.pump(10)
        self.assertEqual(self.results(Stopped), [("Stopped", TURN, None)])
        self.assertEqual(self.results(SentencePlayed, PromptSpoken), [])
        self.assertEqual(self.synth.calls, [])
        self.assertFalse(self.device.audio.any())

    async def test_a_suspected_barge_in_pauses_the_narration_until_it_is_cleared(self) -> None:
        sentence = " ".join(["word"] * 20)
        self.run_bus()
        await self.bus.publish(SpeakSentenceCmd(index=1, text=sentence, request_id=TURN))
        await pump_until(self.device, lambda: len(self.device.heard) >= WORD)
        await self.bus.publish(BargeInSuspected())
        await pump_until(self.device, lambda: not self.device.blocks[-1].any())  # paused within a few blocks
        self.assertFalse(self.device.pump(20).any())
        self.assertEqual(self.of(SentencePlayed), [])
        await self.bus.publish(BargeInCleared())
        await pump_until(self.device, lambda: self.of(SentencePlayed))
        np.testing.assert_array_equal(self.device.heard, tone(20))  # nothing lost, nothing repeated

    async def test_after_a_confirmed_barge_in_the_next_turn_plays(self) -> None:
        self.run_bus()
        await self.bus.publish(BargeInSuspected())  # between sentences: nothing is playing
        await self.bus.publish(BargeInDetected())  # the state that hears it may say nothing
        await self.bus.publish(SpeakSentenceCmd(index=0, text="one two", request_id="resumed"))
        await pump_until(self.device, lambda: self.of(SentencePlayed))
        self.assertEqual(self.results(SentencePlayed), [("SentencePlayed", "resumed", 0)])

    async def test_a_failed_synthesis_ends_the_turn_of_its_order(self) -> None:
        self.run_bus()
        await self.bus.publish(SpeakSentenceCmd(index=0, text="boom", request_id=TURN))
        await self.bus.publish(SpeakAnswerCmd(answer="It went boom.", request_id="answering"))
        with self.assertLogs("ready_agent.audio.speaker", "WARNING"):
            await until(lambda: len(self.of(ErrorMessage)) == 2)
        errors = {error.request_id: error.trigger for error in self.of(ErrorMessage)}
        self.assertEqual(errors, {TURN: SpeakSentenceCmd, "answering": SpeakAnswerCmd})
        self.assertEqual(self.results(SentencePlayed, AnswerFinished), [])


if __name__ == "__main__":
    unittest.main()
