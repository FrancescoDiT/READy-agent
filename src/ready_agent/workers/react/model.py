"""The model worker: turns the THINKING state's order into a grounded answer of the language model."""

import logging
from typing import ClassVar

from base_agent.agent.messages import Trajectory
from base_agent.bus.bus_message import BusMessage
from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker
from ready_agent.llm.prompt import DEFAULT_MAX_PASSAGE_CHARS, ReadingPassage, build_messages, clean_answer
from ready_agent.llm.service import Completion, EmptyAnswerError, LLMService
from ready_agent.messages import AnswerReady, GenerateAnswerCmd

_log = logging.getLogger(__name__)


class ModelWorker(ReactiveWorker):
    """Answers a GenerateAnswerCmd with one stateless model call: a Trajectory that traces the call,
    then AnswerReady with the answer cleaned for speech.

    A failure raises (ModelTimeoutError, EmptyAnswerError, ModelCallError): the bus turns it into an
    ErrorMessage of the turn, and THINKING tells the listener and resumes the reading. The worker
    owns `service`, the composition root builds it for this worker alone: stop() closes it."""

    publishes: ClassVar[tuple[type[BusMessage], ...]] = (Trajectory, AnswerReady)

    def __init__(
        self,
        service: LLMService,
        *,
        max_question_chars: int,
        max_passage_chars: int = DEFAULT_MAX_PASSAGE_CHARS,
    ) -> None:
        if max_question_chars < 1 or max_passage_chars < 1:
            raise ValueError("max_question_chars and max_passage_chars must be positive")
        self._service = service
        self._max_question_chars = max_question_chars
        self._max_passage_chars = max_passage_chars

    async def stop(self) -> None:
        await self._service.aclose()

    @on(GenerateAnswerCmd)
    async def _answer(self, msg: GenerateAnswerCmd, out: Outbox) -> None:
        messages = build_messages(
            msg.question,
            msg.top_k,
            ReadingPassage(msg.reading, msg.current),
            max_question_chars=self._max_question_chars,
            max_passage_chars=self._max_passage_chars,
        )
        try:
            completion = await self._service.complete(messages)
        except EmptyAnswerError as exc:
            if exc.completion is not None:  # billed all the same: the call is still traced
                await _trace(msg, len(messages), exc.completion, out)
            raise
        await _trace(msg, len(messages), completion, out)
        if completion.finish_reason == "length":
            _log.warning("the answer was cut at the completion token limit (max_completion_tokens)")
        answer = clean_answer(completion.text)
        if not answer:  # e.g. only a code fence: nothing to say aloud
            raise EmptyAnswerError("the model gave no answer that can be spoken; try asking another way")
        await out.publish(AnswerReady(answer=answer, request_id=msg.request_id))


async def _trace(msg: GenerateAnswerCmd, sent_messages: int, completion: Completion, out: Outbox) -> None:
    """Publish the Trajectory of one model call, and log its cost (never the text)."""
    _log.info(
        "model %s answered in %.2fs: %s prompt (%s cached) + %s completion tokens, cost %s USD",
        completion.model,
        completion.latency_s,
        completion.prompt_tokens,
        completion.cached_tokens,
        completion.completion_tokens,
        completion.cost_usd,
    )
    trajectory = Trajectory(
        request_id=msg.request_id,
        step=1,  # one model call per question
        model=completion.model,
        sent_messages=sent_messages,
        latency_s=completion.latency_s,
        finish_reason=completion.finish_reason,
        prompt_tokens=completion.prompt_tokens,
        cached_tokens=completion.cached_tokens,
        completion_tokens=completion.completion_tokens,
        cost_usd=completion.cost_usd,
    )
    await out.publish(trajectory)
