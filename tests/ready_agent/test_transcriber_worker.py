"""TranscriberWorker on a real bus: text, no words, failures; the model runs off the event loop."""

import threading

from base_agent.bus import ErrorMessage
from base_agent.runtime import attach
from ready_agent.messages import EmptyTranscript, TranscribeCmd, TranscriptReady
from ready_agent.workers.react.transcriber import TranscriberWorker
from tests.support import BusTestCase


class ScriptedTranscriber:
    """A Transcriber that hears `text` (or fails with it) and remembers the thread it ran in."""

    def __init__(self, text: str = "", *, fail: bool = False) -> None:
        self.text = text
        self.worker = TranscriberWorker(self)
        self.fail = fail
        self.threads: list[int] = []
        self.calls: list[tuple[bytes, int]] = []

    def load(self) -> None:
        self.threads.append(threading.get_ident())

    def transcribe(self, audio: bytes, sample_rate: int) -> str:
        self.threads.append(threading.get_ident())
        self.calls.append((audio, sample_rate))
        if self.fail:
            raise RuntimeError(self.text)
        return self.text


class TranscriberWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.run_bus()

    async def transcribe(self, transcriber: ScriptedTranscriber) -> None:
        attach(self.bus, transcriber.worker)  # attaching the same worker again is a no-op
        await self.bus.publish(TranscribeCmd(audio=b"\x01\x00\x02\x00", sample_rate=16_000, request_id="t1"))
        await self.settle()

    async def test_start_loads_the_model_off_the_event_loop(self) -> None:
        transcriber = ScriptedTranscriber()
        await TranscriberWorker(transcriber).start()
        self.assertNotEqual(transcriber.threads, [threading.get_ident()])
        self.assertEqual(len(transcriber.threads), 1)

    async def test_words_are_a_transcript_of_the_turn(self) -> None:
        transcriber = ScriptedTranscriber("What is a monad?")
        await self.transcribe(transcriber)
        self.assertEqual([(m.text, m.request_id) for m in self.of(TranscriptReady)], [("What is a monad?", "t1")])
        self.assertEqual(transcriber.calls, [(b"\x01\x00\x02\x00", 16_000)])
        self.assertNotIn(threading.get_ident(), transcriber.threads)

    async def test_no_words_is_an_empty_transcript(self) -> None:
        transcriber = ScriptedTranscriber()
        for heard in ("", "   ", " . ", "...?"):
            with self.subTest(heard=heard):
                self.seen.clear()
                transcriber.text = heard
                await self.transcribe(transcriber)
                self.assertEqual([m.request_id for m in self.of(EmptyTranscript)], ["t1"])
                self.assertEqual(self.of(TranscriptReady), [])

    async def test_a_failure_ends_the_turn(self) -> None:
        await self.transcribe(ScriptedTranscriber("decoder crashed", fail=True))
        (error,) = self.of(ErrorMessage)
        self.assertEqual((error.request_id, error.trigger, str(error.error)), ("t1", TranscribeCmd, "decoder crashed"))
