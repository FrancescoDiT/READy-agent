from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import resuming, thinking
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.fsm.replies import understand_question
from ready_agent.messages import (
    CaptureUtteranceCmd,
    EmptyTranscript,
    NotifyErrorCmd,
    ShowListeningUI,
    ShowTranscriptCmd,
    Stopped,
    StopTTSCmd,
    TranscribeCmd,
    TranscriptReady,
    Understood,
    UtteranceCaptured,
)
from ready_agent.session import ReadingSession


class ListeningState(ActiveState):
    """LISTENING_Q: captures and transcribes the user's question after a barge-in.

    When it interrupts READING (`interrupts` = the narration's turn), it stops that playback and
    saves the cursor the speaker reports. From THINKING there is nothing to stop, and the cursor
    stays where it was. Silence, noise or a failed capture resume the reading."""

    name = "LISTENING_Q"

    def __init__(self, machine: ReadyMachine, *, interrupts: str | None) -> None:
        super().__init__(machine)
        self._interrupts = interrupts

    async def on_enter(self) -> None:
        await self.send(ShowListeningUI())
        if self._interrupts is not None:
            await self.send(StopTTSCmd(cancels=self._interrupts, request_id=self.request_id))
        await self.send(CaptureUtteranceCmd(request_id=self.request_id))

    @on(Stopped)
    async def _stopped(self, msg: Stopped) -> None:
        if self._interrupts is not None and msg.last_sentence is not None:
            self.context.last_sentence = msg.last_sentence  # PersistCursor

    @on(UtteranceCaptured)
    async def _captured(self, msg: UtteranceCaptured) -> None:
        await self.send(TranscribeCmd(audio=msg.audio, sample_rate=msg.sample_rate, request_id=self.request_id))

    @on(TranscriptReady)
    async def _transcribed(self, msg: TranscriptReady) -> MachineState[ReadingSession]:
        understood = understand_question(msg.text)
        await self.send(ShowTranscriptCmd(text=msg.text, understood=understood))
        if understood is Understood.STOP:
            return await self.end_reading()
        return thinking.ThinkingState(self.machine, question=msg.text)

    @on(EmptyTranscript)
    async def _nothing_heard(self, msg: EmptyTranscript) -> MachineState[ReadingSession]:
        return await resuming.resume(self)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession]:
        await self.send(NotifyErrorCmd(message=f"Could not hear the question: {msg.error}"))
        return await resuming.resume(self)
