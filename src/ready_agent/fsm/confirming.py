from typing import Final

from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import resuming, thinking
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.fsm.replies import understand_reply
from ready_agent.messages import (
    CaptureUtteranceCmd,
    ContinueRequested,
    EmptyTranscript,
    HideAnswerBoxCmd,
    NotifyErrorCmd,
    PromptSpoken,
    ShowContinuePromptCmd,
    ShowTranscriptCmd,
    SpeakPromptCmd,
    StopTTSCmd,
    TranscribeCmd,
    TranscriptReady,
    Understood,
    UtteranceCaptured,
)
from ready_agent.session import ReadingSession

CONTINUE_PROMPT: Final = "Shall I continue?"
MAX_VOICE_FAILURES: Final = 3  # then only the keys answer, so a broken microphone cannot loop


class ConfirmingState(ActiveState):
    """Asks "Shall I continue?" after every answer and waits as long as the user needs.

    Yes (or Enter) resumes the reading, no or stop ends it, anything else is a new question. After
    an interrupted answer (`interrupts` = the answer's turn) it stops that playback and listens at
    once, without the spoken prompt. Silence just listens again."""

    name = "CONFIRMING"

    def __init__(self, machine: ReadyMachine, *, interrupts: str | None, speak_prompt: bool = True) -> None:
        super().__init__(machine)
        self._interrupts = interrupts
        self._speak_prompt = speak_prompt and interrupts is None
        self._failures = 0

    async def on_enter(self) -> None:
        await self.send(ShowContinuePromptCmd(prompt=CONTINUE_PROMPT))
        if self._interrupts is not None:
            await self.send(StopTTSCmd(cancels=self._interrupts, request_id=self.request_id))
        if self._speak_prompt:
            await self.send(SpeakPromptCmd(text=CONTINUE_PROMPT, request_id=self.request_id))
        else:
            await self._listen()

    async def _listen(self) -> None:
        self.machine.rearm()  # waiting for the user is not a stuck turn
        await self.send(CaptureUtteranceCmd(request_id=self.request_id))

    @on(PromptSpoken)
    async def _prompted(self, msg: PromptSpoken) -> None:
        await self._listen()

    @on(UtteranceCaptured)
    async def _captured(self, msg: UtteranceCaptured) -> None:
        await self.send(TranscribeCmd(audio=msg.audio, sample_rate=msg.sample_rate, request_id=self.request_id))

    @on(EmptyTranscript)
    async def _nothing_heard(self, msg: EmptyTranscript) -> None:
        self._failures = 0
        await self._listen()

    @on(TranscriptReady)
    async def _transcribed(self, msg: TranscriptReady) -> MachineState[ReadingSession]:
        understood = understand_reply(msg.text)
        await self.send(ShowTranscriptCmd(text=msg.text, understood=understood), HideAnswerBoxCmd())
        match understood:
            case Understood.YES:
                return await resuming.resume(self)
            case Understood.NO | Understood.STOP:
                return await self.end_reading()
            case Understood.QUESTION:
                return thinking.ThinkingState(self.machine, question=msg.text)

    @on(ContinueRequested)
    async def _continue(self, msg: ContinueRequested) -> MachineState[ReadingSession]:
        await self.send(HideAnswerBoxCmd())
        return await resuming.resume(self)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> None:
        self._failures += 1
        if self._failures <= MAX_VOICE_FAILURES:
            await self.send(NotifyErrorCmd(message=f"Could not hear the reply: {msg.error}"))
            await self._listen()
            return
        if self._failures == MAX_VOICE_FAILURES + 1:
            await self.send(NotifyErrorCmd(message="Voice replies are off: press Enter to continue or q to stop."))
        self.machine.rearm()  # keep waiting for a key
