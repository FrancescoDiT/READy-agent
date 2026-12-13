from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import answering, listening, resuming
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.messages import (
    AnswerReady,
    BargeInDetected,
    ChunksRetrieved,
    GenerateAnswerCmd,
    NotifyErrorCmd,
    QueryRAGCmd,
)
from ready_agent.session import ReadingSession

PASSAGE_BEFORE = 3  # sentences before the cursor that go with the question
PASSAGE_AFTER = 1


class ThinkingState(ActiveState):
    """Retrieves passages for the question, then asks the model with the passage being read.

    A barge-in abandons the question (its late results carry an old request_id and are dropped);
    a failure resumes the reading."""

    name = "THINKING"

    def __init__(self, machine: ReadyMachine, *, question: str) -> None:
        super().__init__(machine)
        self._question = question

    async def on_enter(self) -> None:
        await self.send(
            QueryRAGCmd(text=self._question, last_sentence=self.context.last_sentence, request_id=self.request_id)
        )

    @on(ChunksRetrieved)
    async def _retrieved(self, msg: ChunksRetrieved) -> None:
        self.machine.rearm()  # the model call gets a whole turn budget of its own
        reading, current = self.book.around(self.context.last_sentence, before=PASSAGE_BEFORE, after=PASSAGE_AFTER)
        await self.send(
            GenerateAnswerCmd(
                question=self._question, top_k=msg.top_k, reading=reading, current=current, request_id=self.request_id
            )
        )

    @on(AnswerReady)
    async def _answered(self, msg: AnswerReady) -> MachineState[ReadingSession]:
        return answering.AnsweringState(self.machine, question=self._question, answer=msg.answer)

    @on(BargeInDetected)
    async def _barge_in(self, msg: BargeInDetected) -> MachineState[ReadingSession]:
        return listening.ListeningState(self.machine, interrupts=None)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession]:
        await self.send(NotifyErrorCmd(message=f"Could not answer: {msg.error}"))  # AnswerFailed
        return await resuming.resume(self)
