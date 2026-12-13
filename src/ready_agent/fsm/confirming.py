from typing import Final

from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import resuming, thinking
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.fsm.replies import has_words, understand_reply
from ready_agent.messages import (
    CaptureUtteranceCmd,
    ContinueRequested,
    EmptyTranscript,
    HideAnswerBoxCmd,
    NotifyErrorCmd,
    PromptSpoken,
    ShowContinuePromptCmd,
    ShowListeningUI,
    ShowTranscriptCmd,
    SpeakPromptCmd,
    StopCaptureCmd,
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
    once, without the spoken prompt. Silence just listens again. At most one capture is in flight,
    and leaving (by voice or by a key) ends whatever this state still has going: the capture and
    the spoken prompt."""

    name = "CONFIRMING"

    def __init__(self, machine: ReadyMachine, *, interrupts: str | None, speak_prompt: bool = True) -> None:
        super().__init__(machine)
        self._interrupts = interrupts
        self._speak_prompt = speak_prompt and interrupts is None
        self._prompting = False
        self._capturing = False
        self._failures = 0

    async def on_enter(self) -> None:
        await self.send(ShowContinuePromptCmd(prompt=CONTINUE_PROMPT))
        if self._interrupts is not None:
            await self.send(StopTTSCmd(cancels=self._interrupts, request_id=self.request_id))
        if self._speak_prompt:
            self._prompting = True
            await self.send(SpeakPromptCmd(text=CONTINUE_PROMPT, request_id=self.request_id))
        else:
            await self._listen()

    async def on_exit(self) -> None:
        if self._capturing:
            await self.send(StopCaptureCmd(request_id=self.request_id))
        if self._prompting:
            await self.silence()

    async def _listen(self) -> None:
        self.machine.rearm()  # waiting for the user is not a stuck turn
        if self._capturing:  # a stuck capture: end it before the next one
            await self.send(StopCaptureCmd(request_id=self.request_id))
        self._capturing = True
        # the screen says READy listens (Space then ends the reply), the answer and prompt still shown
        await self.send(ShowListeningUI(), CaptureUtteranceCmd(request_id=self.request_id))

    @on(PromptSpoken)
    async def _prompted(self, msg: PromptSpoken) -> None:
        self._prompting = False
        await self._listen()

    @on(UtteranceCaptured)
    async def _captured(self, msg: UtteranceCaptured) -> None:
        self._capturing = False
        await self.send(TranscribeCmd(audio=msg.audio, sample_rate=msg.sample_rate, request_id=self.request_id))

    @on(EmptyTranscript)
    async def _nothing_heard(self, msg: EmptyTranscript) -> None:
        self._capturing = False
        self._failures = 0
        await self._listen()

    @on(TranscriptReady)
    async def _transcribed(self, msg: TranscriptReady) -> MachineState[ReadingSession] | None:
        self._capturing = False  # a transcript means the capture is over
        if not has_words(msg.text):
            self._failures = 0
            await self._listen()  # noise: as if nothing was said
            return None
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
        if msg.trigger is StopTTSCmd:  # the interrupted answer may still be playing: the keys work
            await self.send(NotifyErrorCmd(message=f"Could not stop the answer: {msg.error}"))
            return
        if msg.trigger is SpeakPromptCmd:  # the question is on screen: listen for the reply anyway
            self._prompting = False
            await self.send(NotifyErrorCmd(message=f"Could not ask aloud: {msg.error}"))
            await self._listen()
            return
        # a capture or a transcription failed, or one of them is stuck (the turn timed out)
        if msg.trigger is CaptureUtteranceCmd:
            self._capturing = False
        self._failures += 1
        if self._failures <= MAX_VOICE_FAILURES:
            await self.send(NotifyErrorCmd(message=f"Could not hear the reply: {msg.error}"))
            await self._listen()
            return
        if self._failures == MAX_VOICE_FAILURES + 1:
            await self.send(NotifyErrorCmd(message="Voice replies are off: press Enter to continue or q to stop."))
        self.machine.rearm()  # keep waiting for a key
