"""Whole runs of READy on the fake workers: the runtime, the bus and the state machine together."""

import asyncio
import unittest
from pathlib import Path
from typing import Final

from base_agent.agent import StateMachine
from base_agent.bus import BusMessage, EventBus
from base_agent.runtime import EXIT_FAILED, EXIT_OK, AgentRuntime
from ready_agent.fsm.idle import IdleState
from ready_agent.messages import SentencePlayed, ShowTranscriptCmd, Understood
from ready_agent.session import EXIT_INTERRUPTED, CaptureMode, ReadingSession, RunMode
from ready_agent.text.book import Book
from tests.ready_agent.fakes import (
    BOOK,
    FakeCommandLine,
    FakeDocuments,
    FakeEars,
    FakeModel,
    FakeRag,
    FakeSpeaker,
    make_book,
)
from tests.support import TIMEOUT, until

FILES: Final = (Path("a.md"), Path("b.pdf"))


class FlowTestCase(unittest.IsolatedAsyncioTestCase):
    """A command-line run of READy whose workers are all fakes."""

    def build(
        self,
        *,
        book: Book = BOOK,
        barge_in_at: tuple[int, ...] = (),
        script: tuple[str, ...] = (),
        quit_after: asyncio.Event | None = None,
    ) -> AgentRuntime:
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus.subscribe(BusMessage, self._record)
        self.session = ReadingSession(run_mode=RunMode.CLI, capture_mode=CaptureMode.HANDS_FREE)
        machine = StateMachine(self.bus, self.session, initial=IdleState, turn_timeout=TIMEOUT)
        self.documents = FakeDocuments(book)
        self.rag = FakeRag()
        self.speaker = FakeSpeaker(barge_in_at=barge_in_at)
        self.ears = FakeEars(script)
        self.model = FakeModel()
        return AgentRuntime(
            self.bus,
            machine,
            reactive=(self.documents, self.rag, self.speaker, self.ears, self.model),
            active=(FakeCommandLine(FILES, quit_after=quit_after),),
            shutdown_timeout=TIMEOUT,
        )

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    async def run_agent(self, runtime: AgentRuntime) -> int:
        return await asyncio.wait_for(runtime.run(), 2 * TIMEOUT)


class FlowTests(FlowTestCase):
    async def test_a_book_is_read_to_the_end(self) -> None:
        code = await self.run_agent(self.build())
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(self.documents.converted, [FILES])
        self.assertEqual(self.speaker.spoken, [0, 1, 2, 3])

    async def test_a_question_is_answered_and_the_reading_resumes(self) -> None:
        code = await self.run_agent(self.build(barge_in_at=(1,), script=("What is two?", "", "yes")))
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(self.speaker.spoken, [0, 1, 1, 2, 3])  # the interrupted sentence is read again
        self.assertEqual([m.question for m in self.model.asked], ["What is two?"])
        self.assertEqual(self.rag.queries[0].last_sentence, 1)
        self.assertEqual(self.speaker.answers, [FakeModel.ANSWER])
        self.assertEqual(self.speaker.prompts, ["Shall I continue?"])
        understood = [m.understood for m in self.seen if isinstance(m, ShowTranscriptCmd)]
        self.assertEqual(understood, [Understood.QUESTION, Understood.YES])

    async def test_a_follow_up_question_is_answered_before_resuming(self) -> None:
        script = ("What is two?", "And three?", "go on")
        code = await self.run_agent(self.build(barge_in_at=(2,), script=script))
        self.assertEqual(code, EXIT_OK)
        self.assertEqual([m.question for m in self.model.asked], ["What is two?", "And three?"])
        self.assertEqual(self.speaker.spoken, [0, 1, 2, 2, 3])

    async def test_no_after_an_answer_ends_the_run(self) -> None:
        code = await self.run_agent(self.build(barge_in_at=(0,), script=("Why?", "no")))
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(self.speaker.spoken, [0])
        self.assertEqual(self.session.last_sentence, 0)

    async def test_files_without_text_fail_the_run(self) -> None:
        code = await self.run_agent(self.build(book=make_book()))
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(self.speaker.spoken, [])

    async def test_ctrl_c_ends_the_run_with_130(self) -> None:
        interrupt = asyncio.Event()
        runtime = self.build(book=make_book([f"Sentence {i}." for i in range(1000)]), quit_after=interrupt)
        run = asyncio.create_task(self.run_agent(runtime))
        await until(lambda: any(isinstance(m, SentencePlayed) for m in self.seen))
        interrupt.set()
        self.assertEqual(await run, EXIT_INTERRUPTED)
        self.assertLess(len(self.speaker.spoken), 1000)
        last_stop = self.speaker.stops[-1]
        self.assertEqual(last_stop.cancels, last_stop.request_id)  # the reading silenced its own turn


if __name__ == "__main__":
    unittest.main()
