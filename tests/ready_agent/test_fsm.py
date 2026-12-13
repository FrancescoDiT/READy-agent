"""Every transition of the READy state machine (v2), with the workers played by the test: each
order of a state is only recorded, and the test publishes the replies the workers would send."""

import asyncio
import unittest
from pathlib import Path
from typing import Final

from base_agent.agent import CommandNotAllowedError, StateMachine, TurnTimeoutError
from base_agent.bus import BusMessage, ErrorMessage, TurnCommand
from base_agent.runtime import EXIT_FAILED, EXIT_OK
from ready_agent.fsm.confirming import CONTINUE_PROMPT, MAX_VOICE_FAILURES
from ready_agent.fsm.idle import IdleState
from ready_agent.messages import (
    AnswerFinished,
    AnswerReady,
    BargeInDetected,
    CaptureUtteranceCmd,
    ChunksIndexed,
    ChunksRetrieved,
    ContinueRequested,
    ConvertDocCmd,
    DocumentSubmitted,
    EmptyTranscript,
    GenerateAnswerCmd,
    HideAnswerBoxCmd,
    HideLiveUI,
    IngestCmd,
    MarkdownReady,
    NotifyErrorCmd,
    PlaybackResumed,
    PromptSpoken,
    QueryRAGCmd,
    QuitRequested,
    ResumeFromCmd,
    RetrievedPassage,
    SentencePlayed,
    ShowAnswerBoxCmd,
    ShowContinuePromptCmd,
    ShowListeningUI,
    ShowLiveSentenceCmd,
    ShowTranscriptCmd,
    SpeakAnswerCmd,
    SpeakPromptCmd,
    SpeakSentenceCmd,
    StopCaptureCmd,
    Stopped,
    StopRequested,
    StopTTSCmd,
    TranscribeCmd,
    TranscriptReady,
    Understood,
    UtteranceCaptured,
)
from ready_agent.session import EXIT_INTERRUPTED, CaptureMode, ReadingSession, RunMode
from ready_agent.text.book import Book
from tests.ready_agent.fakes import BOOK, SAMPLE_RATE, make_book
from tests.support import BusTestCase

FILES: Final = (Path("notes.md"),)
QUESTION: Final = "What is two?"
PASSAGE: Final = (RetrievedPassage(chunk_id="c0", doc_id="doc", title="Intro", text="One. Two."),)
ACTIVE_STATES: Final = ("INGESTING", "READING", "LISTENING_Q", "THINKING", "ANSWERING", "CONFIRMING", "RESUMING")


class FsmTestCase(BusTestCase):
    """A READy state machine on a running bus; the test plays every worker."""

    run_mode = RunMode.WINDOW
    turn_timeout: float | None = None

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.bus.subscribe(TurnCommand, self._take_order)
        self.session = ReadingSession(run_mode=self.run_mode, capture_mode=CaptureMode.PUSH_TO_TALK)
        self.fsm = StateMachine(self.bus, self.session, initial=IdleState, turn_timeout=self.turn_timeout)
        self.run_bus()
        await self.fsm.start()
        await self.settle()

    async def _take_order(self, msg: TurnCommand) -> None:
        """Executes every order by doing nothing: the test sends the replies (`seen` has the order)."""

    @property
    def state(self) -> str:
        return self.fsm.state_name

    def last[M: BusMessage](self, kind: type[M]) -> M:
        found = self.of(kind)
        self.assertTrue(found, f"no {kind.__name__} was published")
        return found[-1]

    def count(self, kind: type[BusMessage]) -> int:
        return len(self.of(kind))

    def rid(self, kind: type[TurnCommand]) -> str:
        """The turn of the last order of `kind`: the request_id its worker answers with."""
        return self.last(kind).request_id

    async def send(self, *messages: BusMessage) -> None:
        """Publish each message once the previous one is fully handled."""
        for msg in messages:
            await self.bus.publish(msg)
            await self.settle()

    async def burst(self, *messages: BusMessage) -> None:
        """Publish the messages together, as workers racing each other would: the bus then
        delivers them by priority, so a HIGH one overtakes the NORMAL ones queued before it."""
        for msg in messages:
            await self.bus.publish(msg)
        await self.settle()

    def errors(self) -> list[ErrorMessage]:
        return self.of(ErrorMessage)

    def assert_reading_over(self, *, exit_code: int = EXIT_OK) -> None:
        """Back to IDLE with the live panel hidden, and the run's outcome recorded."""
        self.assertEqual(self.state, "IDLE")
        hidden = [i for i, m in enumerate(self.seen) if isinstance(m, HideLiveUI)]
        shown = [i for i, m in enumerate(self.seen) if isinstance(m, ShowLiveSentenceCmd)]
        self.assertTrue(hidden, "the live panel was never hidden")
        self.assertGreater(hidden[-1], max(shown, default=-1), "the live panel was shown again after hiding it")
        self.assertEqual(self.session.exit_code, exit_code)

    async def restart(self) -> None:
        """A fresh bus and machine: for subtests that each end the run."""
        await self.asyncTearDown()
        await self.asyncSetUp()

    # --- driving the machine to a state -------------------------------------------------------

    async def to_ingesting(self) -> None:
        await self.send(DocumentSubmitted(files=FILES))

    async def to_reading(self, book: Book = BOOK) -> None:
        await self.to_ingesting()
        await self.send(MarkdownReady(book=book, request_id=self.rid(ConvertDocCmd)))
        await self.send(ChunksIndexed(sentence_count=len(book), chunk_count=1, request_id=self.rid(IngestCmd)))

    async def to_listening(self, *, at: int = 1, book: Book = BOOK, stopped: bool = True) -> None:
        """Barge in while sentence `at` plays; the speaker reports it stopped there (`stopped`)."""
        await self.to_reading(book)
        for index in range(at):
            await self.send(SentencePlayed(index=index, request_id=self.rid(SpeakSentenceCmd)))
        await self.send(BargeInDetected())
        if stopped:
            await self.send(Stopped(last_sentence=at, request_id=self.rid(StopTTSCmd)))

    async def to_thinking(self) -> None:
        await self.to_listening()
        await self.send(TranscriptReady(text=QUESTION, request_id=self.rid(CaptureUtteranceCmd)))

    async def to_answering(self) -> None:
        await self.to_thinking()
        await self.send(ChunksRetrieved(top_k=PASSAGE, request_id=self.rid(QueryRAGCmd)))
        await self.send(AnswerReady(answer="It is a number.", request_id=self.rid(GenerateAnswerCmd)))

    async def to_confirming(self) -> None:
        await self.to_answering()
        await self.send(AnswerFinished(request_id=self.rid(SpeakAnswerCmd)))

    async def to_resuming(self) -> None:
        await self.to_confirming()
        await self.send(TranscriptReady(text="yes", request_id=self.rid(SpeakPromptCmd)))

    async def to(self, state: str) -> None:
        drive = {
            "INGESTING": self.to_ingesting,
            "READING": self.to_reading,
            "LISTENING_Q": self.to_listening,
            "THINKING": self.to_thinking,
            "ANSWERING": self.to_answering,
            "CONFIRMING": self.to_confirming,
            "RESUMING": self.to_resuming,
        }[state]
        await drive()
        self.assertEqual(self.state, state)


class IdleTests(FsmTestCase):
    async def test_the_agent_starts_idle(self) -> None:
        self.assertEqual(self.transitions(), [(None, "IDLE")])

    async def test_a_submission_starts_ingesting_the_files(self) -> None:
        await self.to_ingesting()
        self.assertEqual(self.state, "INGESTING")
        self.assertEqual(self.last(ConvertDocCmd).files, FILES)
        self.assertTrue(self.session.submitted)
        self.assertEqual(self.session.exit_code, EXIT_FAILED)  # until the reading ends cleanly

    async def test_a_submission_without_files_is_rejected(self) -> None:
        await self.send(DocumentSubmitted(files=()))
        self.assertEqual(self.state, "IDLE")
        self.assertIsInstance(self.last(ErrorMessage).error, ValueError)
        self.assertFalse(self.session.submitted)

    async def test_idle_rejects_the_commands_of_a_reading(self) -> None:
        for command in (ContinueRequested(), StopRequested()):
            with self.subTest(command=type(command).__name__):
                await self.send(command)
                self.assertEqual(self.state, "IDLE")
                self.assertIsInstance(self.last(ErrorMessage).error, CommandNotAllowedError)

    async def test_a_new_submission_forgets_the_previous_book(self) -> None:
        await self.to_reading()
        await self.send(StopRequested())
        await self.to_ingesting()
        self.assertIsNone(self.session.book)
        self.assertEqual(self.session.last_sentence, 0)


class IngestingTests(FsmTestCase):
    async def test_the_converted_book_is_indexed_then_read_from_the_start(self) -> None:
        await self.to_ingesting()
        await self.send(MarkdownReady(book=BOOK, request_id=self.rid(ConvertDocCmd)))
        self.assertEqual(self.state, "INGESTING")
        self.assertIs(self.session.book, BOOK)
        self.assertIs(self.last(IngestCmd).book, BOOK)
        self.assertEqual(self.rid(IngestCmd), self.rid(ConvertDocCmd))  # one turn for both steps
        await self.send(ChunksIndexed(sentence_count=4, chunk_count=1, request_id=self.rid(IngestCmd)))
        self.assertEqual(self.state, "READING")
        speak = self.last(SpeakSentenceCmd)
        self.assertEqual((speak.index, speak.text, speak.next_text), (0, "One.", "Two."))
        live = self.last(ShowLiveSentenceCmd)
        self.assertEqual((live.index, live.total, live.heading), (0, 4, "Intro"))
        self.assertEqual((live.paragraph, live.position), (("One.", "Two."), 0))

    async def test_files_without_text_end_the_reading_as_failed(self) -> None:
        await self.to_ingesting()
        await self.send(MarkdownReady(book=make_book(), request_id=self.rid(ConvertDocCmd)))
        self.assert_reading_over(exit_code=EXIT_FAILED)
        self.assertIn("no text", self.last(NotifyErrorCmd).message)
        self.assertEqual(self.count(IngestCmd), 0)

    async def test_a_failed_conversion_ends_the_reading_as_failed(self) -> None:
        await self.to_ingesting()
        await self.send(
            ErrorMessage(source="DocumentWorker", error=OSError("unreadable"), request_id=self.rid(ConvertDocCmd))
        )
        self.assert_reading_over(exit_code=EXIT_FAILED)
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not prepare the files: unreadable")

    async def test_results_of_another_turn_are_ignored(self) -> None:
        await self.to_ingesting()
        await self.send(MarkdownReady(book=BOOK, request_id="another turn"))
        self.assertEqual(self.state, "INGESTING")
        self.assertIsNone(self.session.book)


class ReadingTests(FsmTestCase):
    async def test_each_played_sentence_orders_the_next_and_moves_the_cursor(self) -> None:
        await self.to_reading()
        turn = self.rid(SpeakSentenceCmd)
        await self.send(SentencePlayed(index=0, request_id=turn))
        speak = self.last(SpeakSentenceCmd)
        self.assertEqual((speak.index, speak.text, speak.next_text, speak.request_id), (1, "Two.", "Three.", turn))
        self.assertEqual(self.session.last_sentence, 1)
        self.assertEqual(self.last(ShowLiveSentenceCmd).position, 1)
        await self.send(SentencePlayed(index=1, request_id=turn))
        live = self.last(ShowLiveSentenceCmd)
        self.assertEqual((live.paragraph, live.position), (("Three.", "Four."), 0))  # a new paragraph

    async def test_the_last_sentence_ends_the_reading(self) -> None:
        await self.to_reading()
        turn = self.rid(SpeakSentenceCmd)
        for index in range(4):
            await self.send(SentencePlayed(index=index, request_id=turn))
        self.assert_reading_over()
        self.assertIsNone(self.last(SpeakSentenceCmd).next_text)
        self.assertEqual([m.index for m in self.of(SpeakSentenceCmd)], [0, 1, 2, 3])

    async def test_a_replay_of_another_sentence_is_ignored(self) -> None:
        await self.to_reading()
        turn = self.rid(SpeakSentenceCmd)
        await self.send(SentencePlayed(index=0, request_id=turn), SentencePlayed(index=0, request_id=turn))
        self.assertEqual([m.index for m in self.of(SpeakSentenceCmd)], [0, 1])

    async def test_a_barge_in_stops_this_narration_and_listens(self) -> None:
        await self.to_listening(at=1)
        self.assertEqual(self.state, "LISTENING_Q")
        reading_turn = self.rid(SpeakSentenceCmd)
        self.assertEqual(self.last(StopTTSCmd).cancels, reading_turn)
        self.assertEqual(self.count(ShowListeningUI), 1)
        self.assertNotEqual(self.rid(CaptureUtteranceCmd), reading_turn)
        self.assertEqual(self.session.last_sentence, 1)

    async def test_a_speaker_failure_ends_the_reading_as_failed(self) -> None:
        await self.to_reading()
        await self.send(
            ErrorMessage(source="SpeakerWorker", error=RuntimeError("no device"), request_id=self.rid(SpeakSentenceCmd))
        )
        self.assert_reading_over(exit_code=EXIT_FAILED)
        self.assertEqual(self.last(StopTTSCmd).cancels, self.rid(SpeakSentenceCmd))
        self.assertEqual(self.last(NotifyErrorCmd).message, "Reading stopped: no device")


class ReadingTimerTests(FsmTestCase):
    turn_timeout = 0.3

    async def test_every_sentence_restarts_the_timer(self) -> None:
        await self.to_reading(make_book(("A.", "B.", "C.", "D.", "E.")))
        turn = self.rid(SpeakSentenceCmd)
        for index in range(4):  # 0.8 s in all: longer than one turn timeout
            await asyncio.sleep(0.2)
            await self.send(SentencePlayed(index=index, request_id=turn))
        self.assertEqual(self.state, "READING")
        self.assertFalse(self.errors())

    async def test_a_silent_speaker_ends_the_reading(self) -> None:
        await self.to_reading()
        await asyncio.sleep(0.5)
        await self.settle()
        self.assert_reading_over(exit_code=EXIT_FAILED)
        self.assertIsInstance(self.last(ErrorMessage).error, TurnTimeoutError)


class ListeningTests(FsmTestCase):
    async def test_the_speaker_position_becomes_the_cursor(self) -> None:
        await self.to_listening(at=1, stopped=False)
        await self.send(Stopped(last_sentence=2, request_id=self.rid(StopTTSCmd)))
        self.assertEqual(self.session.last_sentence, 2)

    async def test_nothing_playing_leaves_the_cursor_where_it_was(self) -> None:
        await self.to_listening(at=1, stopped=False)
        await self.send(Stopped(last_sentence=None, request_id=self.rid(StopTTSCmd)))
        self.assertEqual(self.session.last_sentence, 1)

    async def test_what_is_heard_waits_for_the_speaker_to_report_the_cursor(self) -> None:
        await self.to_listening(at=1, stopped=False)
        await self.send(TranscriptReady(text=QUESTION, request_id=self.rid(CaptureUtteranceCmd)))
        self.assertEqual(self.state, "LISTENING_Q")
        self.assertEqual(self.last(ShowTranscriptCmd).text, QUESTION)  # shown at once
        await self.send(Stopped(last_sentence=2, request_id=self.rid(StopTTSCmd)))
        self.assertEqual(self.state, "THINKING")
        self.assertEqual(self.last(QueryRAGCmd).last_sentence, 2)

    async def test_the_utterance_is_transcribed(self) -> None:
        await self.to_listening()
        turn = self.rid(CaptureUtteranceCmd)
        await self.send(UtteranceCaptured(audio=b"\x01\x02", sample_rate=SAMPLE_RATE, request_id=turn))
        order = self.last(TranscribeCmd)
        self.assertEqual((order.audio, order.sample_rate, order.request_id), (b"\x01\x02", SAMPLE_RATE, turn))

    async def test_a_question_is_shown_and_looked_up(self) -> None:
        await self.to_thinking()
        self.assertEqual(self.state, "THINKING")
        shown = self.last(ShowTranscriptCmd)
        self.assertEqual((shown.text, shown.understood), (QUESTION, Understood.QUESTION))
        query = self.last(QueryRAGCmd)
        self.assertEqual((query.text, query.last_sentence), (QUESTION, 1))

    async def test_stop_said_as_the_question_ends_the_reading(self) -> None:
        await self.to_listening()
        await self.send(TranscriptReady(text="Stop.", request_id=self.rid(CaptureUtteranceCmd)))
        self.assert_reading_over()
        self.assertEqual(self.last(ShowTranscriptCmd).understood, Understood.STOP)

    async def test_silence_resumes_the_interrupted_sentence(self) -> None:
        await self.to_listening(at=1)
        await self.send(EmptyTranscript(request_id=self.rid(CaptureUtteranceCmd)))
        self.assertEqual(self.state, "RESUMING")
        resume = self.last(ResumeFromCmd)
        self.assertEqual((resume.index, resume.text, resume.next_text), (1, "Two.", "Three."))

    async def test_a_failed_capture_is_shown_and_the_reading_resumes(self) -> None:
        await self.to_listening()
        await self.send(
            ErrorMessage(
                source="UtteranceWorker", error=OSError("no microphone"), request_id=self.rid(CaptureUtteranceCmd)
            )
        )
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not hear the question: no microphone")

    async def test_silence_after_the_last_word_ends_the_reading(self) -> None:
        await self.to_listening(at=3, stopped=False)
        await self.send(Stopped(last_sentence=4, request_id=self.rid(StopTTSCmd)))  # between sentences, at the end
        await self.send(EmptyTranscript(request_id=self.rid(CaptureUtteranceCmd)))
        self.assert_reading_over()
        self.assertEqual(self.count(ResumeFromCmd), 0)

    async def test_a_question_after_the_last_word_is_answered_then_the_reading_ends(self) -> None:
        await self.to_listening(at=3, stopped=False)
        await self.send(Stopped(last_sentence=4, request_id=self.rid(StopTTSCmd)))
        await self.send(TranscriptReady(text=QUESTION, request_id=self.rid(CaptureUtteranceCmd)))
        self.assertEqual(self.last(QueryRAGCmd).last_sentence, 4)
        await self.send(ChunksRetrieved(top_k=PASSAGE, request_id=self.rid(QueryRAGCmd)))
        order = self.last(GenerateAnswerCmd)
        self.assertEqual(([s.text for s in order.reading], order.current), (["Two.", "Three.", "Four."], None))
        await self.send(AnswerReady(answer="Four.", request_id=self.rid(GenerateAnswerCmd)))
        await self.send(AnswerFinished(request_id=self.rid(SpeakAnswerCmd)))
        await self.send(ContinueRequested())
        self.assert_reading_over()
        self.assertEqual(self.count(ResumeFromCmd), 0)

    async def test_noise_is_not_a_question(self) -> None:
        await self.to_listening(at=1)
        await self.send(TranscriptReady(text=" ... ", request_id=self.rid(CaptureUtteranceCmd)))
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.count(ShowTranscriptCmd), 0)

    async def test_a_speaker_that_cannot_stop_is_reported_and_the_question_still_heard(self) -> None:
        await self.to_listening(at=1, stopped=False)
        turn = self.rid(CaptureUtteranceCmd)
        await self.send(
            ErrorMessage(source="SpeakerWorker", error=RuntimeError("closed"), trigger=StopTTSCmd, request_id=turn)
        )
        self.assertEqual(self.state, "LISTENING_Q")
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not stop the reading: closed")
        await self.send(TranscriptReady(text=QUESTION, request_id=turn))
        self.assertEqual(self.state, "THINKING")

    async def test_stop_while_listening_frees_the_microphone(self) -> None:
        await self.to_listening(at=1)
        await self.send(StopRequested())
        self.assert_reading_over()
        self.assertEqual(self.rid(StopCaptureCmd), self.rid(CaptureUtteranceCmd))

    async def test_a_finished_capture_is_not_stopped(self) -> None:
        await self.to_thinking()
        self.assertEqual(self.count(StopCaptureCmd), 0)

    async def test_late_results_of_the_narration_are_ignored(self) -> None:
        await self.to_listening(at=1)
        await self.send(SentencePlayed(index=1, request_id=self.rid(SpeakSentenceCmd)))
        self.assertEqual(self.state, "LISTENING_Q")
        self.assertEqual(self.session.last_sentence, 1)
        self.assertEqual(self.count(SpeakSentenceCmd), 2)


class ThinkingTests(FsmTestCase):
    async def test_the_model_gets_the_passages_and_the_text_being_read(self) -> None:
        await self.to_thinking()
        await self.send(ChunksRetrieved(top_k=PASSAGE, request_id=self.rid(QueryRAGCmd)))
        order = self.last(GenerateAnswerCmd)
        self.assertEqual((order.question, order.top_k), (QUESTION, PASSAGE))
        self.assertEqual(([s.text for s in order.reading], order.current), (["One.", "Two.", "Three."], 1))
        self.assertEqual(order.request_id, self.rid(QueryRAGCmd))

    async def test_the_answer_is_shown_and_spoken(self) -> None:
        await self.to_answering()
        self.assertEqual(self.state, "ANSWERING")
        box = self.last(ShowAnswerBoxCmd)
        self.assertEqual((box.question, box.answer), (QUESTION, "It is a number."))
        self.assertEqual(self.last(SpeakAnswerCmd).answer, "It is a number.")

    async def test_a_barge_in_abandons_the_question(self) -> None:
        await self.to_thinking()
        abandoned = self.rid(QueryRAGCmd)
        stops = self.count(StopTTSCmd)
        await self.send(BargeInDetected())
        self.assertEqual(self.state, "LISTENING_Q")
        self.assertEqual(self.count(StopTTSCmd), stops)  # nothing is playing
        await self.send(ChunksRetrieved(top_k=PASSAGE, request_id=abandoned))
        self.assertEqual(self.count(GenerateAnswerCmd), 0)
        self.assertEqual(self.state, "LISTENING_Q")

    async def test_a_failed_answer_is_shown_and_the_reading_resumes(self) -> None:
        await self.to_thinking()
        await self.send(
            ErrorMessage(source="ModelWorker", error=RuntimeError("rate limited"), request_id=self.rid(QueryRAGCmd))
        )
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not answer: rate limited")
        self.assertEqual(self.last(ResumeFromCmd).index, 1)


class AnsweringTests(FsmTestCase):
    async def test_a_finished_answer_asks_whether_to_continue(self) -> None:
        await self.to_confirming()
        self.assertEqual(self.last(ShowContinuePromptCmd).prompt, CONTINUE_PROMPT)
        self.assertEqual(self.last(SpeakPromptCmd).text, CONTINUE_PROMPT)
        self.assertEqual(self.count(CaptureUtteranceCmd), 1)  # only the question's: it waits for the prompt

    async def test_a_barge_in_stops_the_answer_and_listens_at_once(self) -> None:
        await self.to_answering()
        answer_turn = self.rid(SpeakAnswerCmd)
        await self.send(BargeInDetected())
        self.assertEqual(self.state, "CONFIRMING")
        self.assertEqual(self.last(StopTTSCmd).cancels, answer_turn)
        self.assertEqual(self.count(SpeakPromptCmd), 0)
        self.assertEqual(self.count(CaptureUtteranceCmd), 2)

    async def test_a_failure_to_speak_still_asks_on_screen(self) -> None:
        await self.to_answering()
        answer_turn = self.rid(SpeakAnswerCmd)
        await self.send(ErrorMessage(source="SpeakerWorker", error=RuntimeError("busy"), request_id=answer_turn))
        self.assertEqual(self.state, "CONFIRMING")
        self.assertEqual(self.last(StopTTSCmd).cancels, answer_turn)  # whatever is left of the answer
        self.assertEqual(self.count(SpeakPromptCmd), 0)
        self.assertEqual(self.count(CaptureUtteranceCmd), 2)
        self.assertEqual(self.count(ShowContinuePromptCmd), 1)

    async def test_an_answer_that_outlives_its_turn_is_stopped(self) -> None:
        """Still playing, or held paused, when the turn times out: nothing in CONFIRMING would stop
        it, and the speaker plays one order at a time, so the next resume would wait behind it."""
        await self.to_answering()
        answer_turn = self.rid(SpeakAnswerCmd)
        await self.send(ErrorMessage(source="StateMachine", error=TurnTimeoutError("300s"), request_id=answer_turn))
        self.assertEqual(self.state, "CONFIRMING")
        stop = self.last(StopTTSCmd)
        self.assertEqual((stop.cancels, stop.request_id), (answer_turn, answer_turn))
        self.assertLess(self.seen.index(stop), self.seen.index(self.last(CaptureUtteranceCmd)))
        await self.send(StopRequested())  # and q in CONFIRMING has nothing of the answer left to stop
        self.assertEqual(self.state, "IDLE")


class ConfirmingTests(FsmTestCase):
    async def reply(self, text: str) -> None:
        await self.send(TranscriptReady(text=text, request_id=self.rid(CaptureUtteranceCmd)))

    async def test_the_reply_is_captured_after_the_prompt(self) -> None:
        await self.to_confirming()
        turn = self.rid(SpeakPromptCmd)
        await self.send(PromptSpoken(request_id=turn))
        self.assertEqual(self.rid(CaptureUtteranceCmd), turn)
        await self.send(UtteranceCaptured(audio=b"\x00", sample_rate=SAMPLE_RATE, request_id=turn))
        self.assertEqual(self.rid(TranscribeCmd), turn)

    async def test_each_capture_of_the_reply_is_shown_as_listening(self) -> None:
        """So that the screen says READy listens, and Space reads "Done"; the answer stays shown."""
        await self.to_confirming()
        start = len(self.seen)
        turn = self.rid(SpeakPromptCmd)
        await self.send(PromptSpoken(request_id=turn))
        await self.send(EmptyTranscript(request_id=turn))
        shown = [type(m) for m in self.seen[start:] if isinstance(m, ShowListeningUI | CaptureUtteranceCmd)]
        self.assertEqual(shown, [ShowListeningUI, CaptureUtteranceCmd] * 2)
        self.assertEqual(self.count(HideAnswerBoxCmd), 0)

    async def test_silence_listens_again(self) -> None:
        await self.to_confirming()
        await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
        await self.send(EmptyTranscript(request_id=self.rid(CaptureUtteranceCmd)))
        self.assertEqual(self.state, "CONFIRMING")
        self.assertEqual(self.count(CaptureUtteranceCmd), 3)

    async def test_yes_resumes_the_reading(self) -> None:
        await self.to_confirming()
        await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
        await self.reply("Yes, please.")
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.last(ShowTranscriptCmd).understood, Understood.YES)
        self.assertEqual(self.count(HideAnswerBoxCmd), 1)
        self.assertEqual(self.last(ResumeFromCmd).index, 1)

    async def test_enter_resumes_the_reading(self) -> None:
        await self.to_confirming()
        await self.send(ContinueRequested())
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.count(HideAnswerBoxCmd), 1)

    async def test_no_or_stop_ends_the_reading(self) -> None:
        for reply, understood in (("No thanks.", Understood.NO), ("stop", Understood.STOP)):
            with self.subTest(reply=reply):
                await self.to_confirming()
                await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
                await self.reply(reply)
                self.assert_reading_over()
                self.assertEqual(self.last(ShowTranscriptCmd).understood, understood)

    async def test_anything_else_is_a_new_question(self) -> None:
        await self.to_confirming()
        await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
        await self.reply("And what is three?")
        self.assertEqual(self.state, "THINKING")
        self.assertEqual(self.count(HideAnswerBoxCmd), 1)
        self.assertEqual(self.last(QueryRAGCmd).text, "And what is three?")

    async def test_failed_captures_retry_a_few_times_then_wait_for_the_keys(self) -> None:
        await self.to_confirming()
        await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
        captures, listening = self.count(CaptureUtteranceCmd), self.count(ShowListeningUI)
        turn = self.rid(SpeakPromptCmd)
        for _ in range(MAX_VOICE_FAILURES + 2):
            await self.send(
                ErrorMessage(source="Utterance", error=OSError("mic"), trigger=CaptureUtteranceCmd, request_id=turn)
            )
        self.assertEqual(self.state, "CONFIRMING")
        self.assertEqual(self.count(CaptureUtteranceCmd), captures + MAX_VOICE_FAILURES)
        self.assertEqual(self.count(ShowListeningUI), listening + MAX_VOICE_FAILURES)
        self.assertIn("press Enter", self.last(NotifyErrorCmd).message)
        self.assertEqual(self.count(StopCaptureCmd), 0)  # every failed capture had ended
        await self.send(ContinueRequested())
        self.assertEqual(self.state, "RESUMING")

    async def test_a_stuck_capture_is_ended_before_listening_again(self) -> None:
        await self.to_confirming()
        turn = self.rid(SpeakPromptCmd)
        await self.send(PromptSpoken(request_id=turn))
        await self.send(ErrorMessage(source="StateMachine", error=TurnTimeoutError("stuck"), request_id=turn))
        self.assertEqual(self.rid(StopCaptureCmd), turn)
        self.assertEqual(self.count(CaptureUtteranceCmd), 3)

    async def test_noise_listens_again(self) -> None:
        await self.to_confirming()
        await self.send(PromptSpoken(request_id=self.rid(SpeakPromptCmd)))
        await self.reply("?!")
        self.assertEqual(self.state, "CONFIRMING")
        self.assertEqual(self.count(CaptureUtteranceCmd), 3)
        self.assertEqual(self.count(ShowTranscriptCmd), 1)  # only the question's

    async def test_enter_during_the_reply_frees_the_microphone(self) -> None:
        await self.to_confirming()
        turn = self.rid(SpeakPromptCmd)
        await self.send(PromptSpoken(request_id=turn))
        stops = self.count(StopTTSCmd)
        await self.send(ContinueRequested())
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.rid(StopCaptureCmd), turn)
        self.assertEqual(self.count(StopTTSCmd), stops)  # the prompt had ended

    async def test_enter_during_the_prompt_silences_it(self) -> None:
        await self.to_confirming()
        turn = self.rid(SpeakPromptCmd)
        await self.send(ContinueRequested())
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.last(StopTTSCmd).cancels, turn)
        self.assertEqual(self.count(StopCaptureCmd), 0)

    async def test_an_answer_that_cannot_be_stopped_is_reported(self) -> None:
        await self.to_answering()
        await self.send(BargeInDetected())
        turn = self.rid(CaptureUtteranceCmd)
        await self.send(
            ErrorMessage(source="SpeakerWorker", error=RuntimeError("stuck"), trigger=StopTTSCmd, request_id=turn)
        )
        self.assertEqual(self.state, "CONFIRMING")
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not stop the answer: stuck")
        self.assertEqual(self.count(CaptureUtteranceCmd), 2)  # the capture in flight goes on

    async def test_a_prompt_that_cannot_be_spoken_still_listens(self) -> None:
        await self.to_confirming()
        turn = self.rid(SpeakPromptCmd)
        await self.send(
            ErrorMessage(source="SpeakerWorker", error=RuntimeError("busy"), trigger=SpeakPromptCmd, request_id=turn)
        )
        self.assertEqual(self.rid(CaptureUtteranceCmd), turn)
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not ask aloud: busy")


class ResumingTests(FsmTestCase):
    async def test_the_reading_goes_on_from_the_resumed_sentence(self) -> None:
        await self.to_resuming()
        turn = self.rid(ResumeFromCmd)
        await self.send(PlaybackResumed(index=1, request_id=turn))
        self.assertEqual(self.state, "READING")
        self.assertEqual(self.last(ShowLiveSentenceCmd).index, 1)
        spoken = self.count(SpeakSentenceCmd)
        await self.send(SentencePlayed(index=1, request_id=turn))  # READING took over the turn
        self.assertEqual(self.count(SpeakSentenceCmd), spoken + 1)
        self.assertEqual(self.last(SpeakSentenceCmd).index, 2)
        self.assertEqual(self.session.last_sentence, 2)

    async def test_another_sentence_is_not_a_resume(self) -> None:
        await self.to_resuming()
        await self.send(PlaybackResumed(index=3, request_id=self.rid(ResumeFromCmd)))
        self.assertEqual(self.state, "RESUMING")

    async def test_a_barge_in_interrupts_the_resumed_sentence(self) -> None:
        await self.to_resuming()
        turn = self.rid(ResumeFromCmd)
        await self.send(BargeInDetected())
        self.assertEqual(self.state, "LISTENING_Q")
        self.assertEqual(self.last(StopTTSCmd).cancels, turn)

    async def test_a_failed_resume_ends_the_reading_as_failed(self) -> None:
        await self.to_resuming()
        await self.send(
            ErrorMessage(source="SpeakerWorker", error=RuntimeError("gone"), request_id=self.rid(ResumeFromCmd))
        )
        self.assert_reading_over(exit_code=EXIT_FAILED)
        self.assertEqual(self.last(NotifyErrorCmd).message, "Could not resume reading: gone")


class StopAndQuitTests(FsmTestCase):
    async def test_stop_ends_the_reading_from_every_active_state(self) -> None:
        for state in ACTIVE_STATES:
            with self.subTest(state=state):
                await self.to(state)
                stops = self.count(StopTTSCmd)
                await self.send(StopRequested())
                self.assert_reading_over()
                self.assertEqual(self.count(StopTTSCmd), stops + 1)
                silence = self.last(StopTTSCmd)
                self.assertEqual(silence.cancels, silence.request_id)  # the state's own playback

    async def test_quit_ends_the_run_from_every_state(self) -> None:
        for state in ("IDLE", *ACTIVE_STATES):
            with self.subTest(state=state):
                await self.restart()
                if state != "IDLE":
                    await self.to(state)
                await self.send(QuitRequested())
                self.assertEqual(self.state, "FINAL")
                self.assertEqual(self.fsm.exit_code, EXIT_OK)
                if state != "IDLE":
                    silence = self.last(StopTTSCmd)
                    self.assertEqual(silence.cancels, silence.request_id)

    async def test_an_interrupted_run_exits_with_130(self) -> None:
        await self.to_reading()
        await self.send(QuitRequested(interrupted=True))
        self.assertEqual(self.fsm.exit_code, EXIT_INTERRUPTED)

    async def test_quitting_twice_is_harmless(self) -> None:
        await self.send(QuitRequested(), QuitRequested(interrupted=True))
        self.assertEqual(self.fsm.exit_code, EXIT_OK)  # the first quit decides
        self.assertFalse(self.errors())
        self.assertEqual(self.transitions(), [(None, "IDLE"), ("IDLE", "FINAL")])


class PriorityRaceTests(FsmTestCase):
    """Orders the [PRIO] lane makes possible: a HIGH message overtakes NORMAL ones queued before it."""

    async def test_a_barge_in_over_the_last_sentence_ends_the_reading_after_silence(self) -> None:
        for stopped_first in (True, False):
            with self.subTest(stopped_first=stopped_first):
                await self.restart()
                await self.to_reading()
                turn = self.rid(SpeakSentenceCmd)
                for index in range(3):
                    await self.send(SentencePlayed(index=index, request_id=turn))
                await self.burst(SentencePlayed(index=3, request_id=turn), BargeInDetected())
                self.assertEqual(self.state, "LISTENING_Q")  # SentencePlayed(3) arrived too late
                self.assertEqual(self.session.last_sentence, 3)
                stopped = Stopped(last_sentence=4, request_id=self.rid(StopTTSCmd))
                silence = EmptyTranscript(request_id=self.rid(CaptureUtteranceCmd))
                await self.burst(*((stopped, silence) if stopped_first else (silence, stopped)))
                self.assert_reading_over()
                self.assertEqual(self.count(ResumeFromCmd), 0)

    async def test_a_failed_capture_overtaking_the_speaker_keeps_its_cursor(self) -> None:
        await self.to_listening(at=1, stopped=False)
        turn = self.rid(CaptureUtteranceCmd)
        failure = ErrorMessage(source="Utterance", error=OSError("mic"), trigger=CaptureUtteranceCmd, request_id=turn)
        await self.burst(Stopped(last_sentence=2, request_id=turn), failure)  # the HIGH failure comes first
        self.assertEqual(self.state, "RESUMING")
        self.assertEqual(self.last(ResumeFromCmd).index, 2)

    async def test_a_barge_in_overtaking_the_resume_interrupts_it(self) -> None:
        await self.to_resuming()
        turn = self.rid(ResumeFromCmd)
        await self.burst(PlaybackResumed(index=1, request_id=turn), BargeInDetected())
        self.assertEqual(self.state, "LISTENING_Q")
        self.assertEqual(self.last(StopTTSCmd).cancels, turn)


class ListeningTimeoutTests(FsmTestCase):
    turn_timeout = 0.2

    async def test_a_silent_speaker_does_not_hold_the_question_back(self) -> None:
        await self.to_listening(at=1, stopped=False)
        await self.send(TranscriptReady(text=QUESTION, request_id=self.rid(CaptureUtteranceCmd)))
        await asyncio.sleep(0.3)
        await self.settle()
        self.assertEqual(self.state, "THINKING")
        self.assertEqual(self.last(QueryRAGCmd).last_sentence, 1)


class CommandLineRunTests(FsmTestCase):
    run_mode = RunMode.CLI

    async def test_the_run_ends_when_the_reading_ends(self) -> None:
        await self.to_reading()
        self.assertIsNone(self.fsm.exit_code)
        await self.send(StopRequested())
        self.assertEqual(self.fsm.exit_code, EXIT_OK)

    async def test_a_failed_reading_fails_the_run(self) -> None:
        await self.to_ingesting()
        await self.send(ErrorMessage(source="DocumentWorker", error=OSError("x"), request_id=self.rid(ConvertDocCmd)))
        self.assertEqual(self.fsm.exit_code, EXIT_FAILED)


class WindowRunTests(FsmTestCase):
    async def test_the_window_waits_for_the_next_file(self) -> None:
        await self.to_reading()
        await self.send(StopRequested())
        self.assertIsNone(self.fsm.exit_code)
        await self.to_reading()
        self.assertEqual(self.state, "READING")


if __name__ == "__main__":
    unittest.main()
