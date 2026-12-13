"""Unit tests of the ModelWorker on a real bus: GenerateAnswerCmd in, Trajectory and AnswerReady (or
an ErrorMessage of the turn) out. First with a fake LLMService, then against the local server that
speaks the Chat Completions wire format."""

import asyncio
import unittest
from collections.abc import Sequence
from typing import ClassVar, Final

from base_agent.agent.messages import Trajectory
from base_agent.bus import ErrorMessage
from base_agent.runtime import attach
from ready_agent.llm.prompt import ReadingPassage, build_messages
from ready_agent.llm.service import (
    ChatMessage,
    Completion,
    EmptyAnswerError,
    ModelCallError,
    ModelTimeoutError,
    OpenAIService,
)
from ready_agent.messages import AnswerReady, GenerateAnswerCmd, RetrievedPassage
from ready_agent.settings import Settings
from ready_agent.text.book import Document
from ready_agent.text.speech import build_book
from ready_agent.workers.react.model import ModelWorker
from tests.fake_openai import FakeOpenAIServer
from tests.ready_agent.fakes import make_book
from tests.support import BusTestCase, until

ANSWER: Final = "It is the second sentence."
TOP_K: Final = (
    RetrievedPassage(chunk_id="c1", doc_id="d1", title="Guide", text="The bus routes every message."),
    RetrievedPassage(chunk_id="c2", doc_id="d1", title="Guide", text="Workers never hold the bus."),
)
READING: Final = make_book(("A worker reacts to orders.",))


def order(question: str = "What does the bus do?", request_id: str = "turn-1") -> GenerateAnswerCmd:
    return GenerateAnswerCmd(
        question=question, top_k=TOP_K, reading=READING.sentences, current=0, request_id=request_id
    )


def completion(text: str = ANSWER) -> Completion:
    return Completion(
        text=text,
        model="test-model",
        finish_reason="stop",
        prompt_tokens=120,
        cached_tokens=100,
        completion_tokens=12,
        latency_s=0.25,
        cost_usd=0.00002,
    )


class FakeService:
    """LLMService stand-in: replies with `reply` or raises `failure`, and records what it was sent.
    A question listed in `held` waits for `release` before its reply."""

    def __init__(self) -> None:
        self.reply = completion()
        self.failure: Exception | None = None
        self.sent: list[Sequence[ChatMessage]] = []
        self.held: set[str] = set()
        self.release = asyncio.Event()
        self.closed = False

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        self.sent.append(messages)
        if any(question in messages[-1].content for question in self.held):
            await self.release.wait()
        if self.failure is not None:
            raise self.failure
        return self.reply

    async def aclose(self) -> None:
        self.closed = True


class ModelWorkerTestCase(BusTestCase):
    MAX_QUESTION_CHARS: ClassVar[int] = 200

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.service = FakeService()
        self.worker = ModelWorker(self.service, max_question_chars=self.MAX_QUESTION_CHARS)
        attach(self.bus, self.worker)
        self.run_bus()

    async def ask(self, cmd: GenerateAnswerCmd | None = None) -> None:
        await self.bus.publish(cmd or order())
        await self.settle()

    def error(self) -> ErrorMessage:
        (error,) = self.of(ErrorMessage)
        return error


class AnswerTests(ModelWorkerTestCase):
    async def test_the_trajectory_then_the_answer_carry_the_orders_request_id(self) -> None:
        await self.ask(order(request_id="turn-7"))
        replies = [m for m in self.seen if isinstance(m, Trajectory | AnswerReady)]
        self.assertEqual([type(m) for m in replies], [Trajectory, AnswerReady])
        self.assertEqual({m.request_id for m in replies}, {"turn-7"})
        self.assertEqual(self.of(AnswerReady)[0].answer, ANSWER)
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_the_trajectory_traces_the_call(self) -> None:
        await self.ask()
        (step,) = self.of(Trajectory)
        self.assertEqual(step.step, 1)
        self.assertEqual(step.model, "test-model")
        self.assertEqual(step.sent_messages, 2)
        self.assertEqual(step.latency_s, 0.25)
        self.assertEqual(step.finish_reason, "stop")
        self.assertEqual((step.prompt_tokens, step.cached_tokens, step.completion_tokens), (120, 100, 12))
        self.assertEqual(step.cost_usd, 0.00002)

    async def test_the_model_gets_the_grounded_prompt_of_the_order(self) -> None:
        await self.ask()
        expected = build_messages(
            "What does the bus do?", TOP_K, ReadingPassage(READING.sentences, 0), max_question_chars=200
        )
        self.assertEqual(self.service.sent, [expected])

    async def test_a_large_table_next_to_the_cursor_leaves_the_retrieved_passages_in_the_prompt(self) -> None:
        rows = "\n".join(f"| item {i} | value {i} | note about row {i} |" for i in range(300))
        markdown = f"Intro.\n\n| a | b | c |\n|---|---|---|\n{rows}\n\nThe sentence being read says the yield doubled."
        reading, current = build_book([Document("d", "T", markdown)]).around(2, before=3, after=1)
        await self.ask(
            GenerateAnswerCmd(
                question="What does that mean?", top_k=TOP_K, reading=reading, current=current, request_id="t"
            )
        )
        ((_, user),) = self.service.sent
        self.assertIn("The sentence being read says the yield doubled.", user.content)
        for retrieved in TOP_K:
            self.assertIn(retrieved.text, user.content)

    async def test_the_answer_is_cleaned_for_speech(self) -> None:
        self.service.reply = completion("## Answer\n* It is **the second**\n  sentence, see `docs`.")
        await self.ask()
        self.assertEqual(self.of(AnswerReady)[0].answer, "Answer. It is the second sentence, see docs.")

    async def test_orders_are_answered_concurrently(self) -> None:
        self.service.held.add("slow question")
        await self.bus.publish(order("slow question", request_id="slow"))
        await self.bus.publish(order("quick question", request_id="quick"))
        await until(lambda: self.of(AnswerReady))
        self.assertEqual([m.request_id for m in self.of(AnswerReady)], ["quick"])  # not queued behind "slow"
        self.service.release.set()
        await self.settle()
        self.assertEqual([m.request_id for m in self.of(AnswerReady)], ["quick", "slow"])


class ShortQuestionTests(ModelWorkerTestCase):
    MAX_QUESTION_CHARS: ClassVar[int] = 12

    async def test_the_question_is_cut_to_the_configured_length(self) -> None:
        await self.ask(order("What does the bus do?"))
        (sent,) = self.service.sent
        self.assertEqual(sent[-1].content.splitlines()[-1], "The listener's question: What does…")
        self.assertEqual(len(self.of(AnswerReady)), 1)


class FailureTests(ModelWorkerTestCase):
    async def test_a_failed_call_ends_the_turn_without_an_answer(self) -> None:
        for failure in (ModelTimeoutError("the model did not reply"), ModelCallError("HTTP 500", status=500)):
            with self.subTest(failure=type(failure).__name__):
                self.seen.clear()
                self.service.failure = failure
                await self.ask(order(request_id="turn-3"))
                error = self.error()
                self.assertIs(error.error, failure)
                self.assertEqual(error.request_id, "turn-3")
                self.assertIs(error.trigger, GenerateAnswerCmd)
                self.assertEqual(self.of(AnswerReady), [])
                self.assertEqual(self.of(Trajectory), [])

    async def test_an_empty_answer_is_still_traced_then_ends_the_turn(self) -> None:
        self.service.failure = EmptyAnswerError("the model gave an empty answer", completion=completion(""))
        await self.ask()
        self.assertEqual(len(self.of(Trajectory)), 1)
        self.assertIsInstance(self.error().error, EmptyAnswerError)
        self.assertEqual(self.error().request_id, "turn-1")
        self.assertEqual(self.of(AnswerReady), [])

    async def test_an_answer_with_nothing_to_say_aloud_ends_the_turn(self) -> None:
        self.service.reply = completion("```\n```")
        await self.ask()
        self.assertEqual(len(self.of(Trajectory)), 1)
        self.assertIsInstance(self.error().error, EmptyAnswerError)
        self.assertEqual(self.of(AnswerReady), [])

    async def test_an_empty_question_ends_the_turn_before_any_call(self) -> None:
        await self.ask(order(" \n "))
        self.assertIsInstance(self.error().error, ValueError)
        self.assertEqual(self.error().request_id, "turn-1")
        self.assertEqual(self.service.sent, [])


class LifecycleTests(ModelWorkerTestCase):
    async def test_stop_closes_the_service(self) -> None:
        await self.worker.stop()
        self.assertTrue(self.service.closed)

    def test_it_publishes_only_its_trace_and_its_answer(self) -> None:
        self.assertEqual(ModelWorker.publishes, (Trajectory, AnswerReady))

    def test_limits_must_be_positive(self) -> None:
        for limits in ({"max_question_chars": 0}, {"max_question_chars": 10, "max_passage_chars": 0}):
            with self.subTest(**limits), self.assertRaises(ValueError):
                ModelWorker(FakeService(), **limits)


class ChatCompletionsServerTests(BusTestCase):
    """The worker with the real OpenAIService, against the local Chat Completions server."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.server = FakeOpenAIServer()
        self.addCleanup(self.server.close)
        self.client = self.server.client()
        self.addAsyncCleanup(self.client.close)
        self.run_bus()

    def attach_worker(self, *, call_timeout_s: float = 5.0) -> None:
        settings = Settings()
        service = OpenAIService(
            model=settings.model,
            max_completion_tokens=settings.max_completion_tokens,
            call_timeout_s=call_timeout_s,
            max_retries=0,
            client=self.client,
        )
        attach(self.bus, ModelWorker(service, max_question_chars=settings.max_question_chars))

    async def ask(self) -> None:
        await self.bus.publish(order())
        await self.settle()

    async def test_a_question_is_answered_from_the_server(self) -> None:
        self.attach_worker()
        self.server.content = "**Yes.** The bus routes every message."
        await self.ask()
        self.assertEqual(self.of(AnswerReady)[0].answer, "Yes. The bus routes every message.")
        (body,) = self.server.requests
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertIn("The bus routes every message.", body["messages"][1]["content"])
        (step,) = self.of(Trajectory)
        self.assertEqual((step.model, step.request_id), (Settings().model, "turn-1"))
        self.assertIsNotNone(step.cost_usd)

    async def test_a_server_error_ends_the_turn_with_a_short_error(self) -> None:
        self.attach_worker()
        self.server.status = 500
        await self.ask()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ModelCallError)
        self.assertEqual(error.request_id, "turn-1")
        self.assertNotIn("Bearer", str(error.error))
        self.assertEqual(self.of(AnswerReady), [])

    async def test_a_model_that_never_replies_ends_the_turn(self) -> None:
        self.attach_worker(call_timeout_s=0.2)
        self.server.gate.clear()  # the server holds the reply
        await self.ask()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ModelTimeoutError)
        self.assertEqual(error.request_id, "turn-1")


if __name__ == "__main__":
    unittest.main()
