from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import confirming
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.messages import AnswerFinished, BargeInDetected, NotifyErrorCmd, ShowAnswerBoxCmd, SpeakAnswerCmd
from ready_agent.session import ReadingSession


class AnsweringState(ActiveState):
    """Shows and speaks the answer. Finished or interrupted, the next step is CONFIRMING."""

    name = "ANSWERING"
    timeout = 300.0  # a whole spoken answer, not one model call

    def __init__(self, machine: ReadyMachine, *, question: str, answer: str) -> None:
        super().__init__(machine)
        self._question = question
        self._answer = answer

    async def on_enter(self) -> None:
        await self.send(
            ShowAnswerBoxCmd(question=self._question, answer=self._answer),
            SpeakAnswerCmd(answer=self._answer, request_id=self.request_id),
        )

    @on(AnswerFinished)
    async def _finished(self, msg: AnswerFinished) -> MachineState[ReadingSession]:
        return confirming.ConfirmingState(self.machine, interrupts=None)

    @on(BargeInDetected)
    async def _barge_in(self, msg: BargeInDetected) -> MachineState[ReadingSession]:
        return confirming.ConfirmingState(self.machine, interrupts=self.request_id)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession]:
        # The answer may still be playing, or held paused (e.g. a turn that timed out): stop it, as
        # nothing in CONFIRMING would, so it can neither go on nor hold the speaker's queue. The
        # answer is still on screen: ask about continuing without speaking.
        await self.silence()
        await self.send(NotifyErrorCmd(message=f"Could not speak the answer: {msg.error}"))
        return confirming.ConfirmingState(self.machine, interrupts=None, speak_prompt=False)
