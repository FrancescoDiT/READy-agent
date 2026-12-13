from collections.abc import Awaitable, Callable
from functools import partial

from base_agent.agent import TurnTimeoutError
from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import resuming, thinking
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.fsm.replies import has_words, understand_question
from ready_agent.messages import (
    CaptureUtteranceCmd,
    EmptyTranscript,
    NotifyErrorCmd,
    ShowListeningUI,
    ShowTranscriptCmd,
    StopCaptureCmd,
    Stopped,
    StopTTSCmd,
    TranscribeCmd,
    TranscriptReady,
    Understood,
    UtteranceCaptured,
)
from ready_agent.session import ReadingSession

type Step = Callable[[], Awaitable[MachineState[ReadingSession]]]


class ListeningState(ActiveState):
    """LISTENING_Q: captures and transcribes the user's question after a barge-in.

    When it interrupts the narration (`interrupts` = READING's or RESUMING's turn), it stops that
    playback and saves the cursor the speaker reports (PersistCursor). The next state needs that
    cursor, so it leaves only once the speaker has answered: what it heard meanwhile waits. From
    THINKING there is nothing to stop, and the cursor stays where it was. Silence, noise or a
    failed capture resume the reading."""

    name = "LISTENING_Q"

    def __init__(self, machine: ReadyMachine, *, interrupts: str | None) -> None:
        super().__init__(machine)
        self._interrupts = interrupts
        self._awaiting_stop = interrupts is not None
        self._capturing = False
        self._next: Step | None = None  # what was heard before the speaker answered

    async def on_enter(self) -> None:
        await self.send(ShowListeningUI())
        if self._interrupts is not None:
            await self.send(StopTTSCmd(cancels=self._interrupts, request_id=self.request_id))
        self._capturing = True
        await self.send(CaptureUtteranceCmd(request_id=self.request_id))

    async def on_exit(self) -> None:
        if self._capturing:  # left by a key: free the microphone
            await self.send(StopCaptureCmd(request_id=self.request_id))

    async def _then(self, step: Step) -> MachineState[ReadingSession] | None:
        """Take `step` now, or once the interrupted narration has said where it stopped."""
        if self._awaiting_stop:
            self._next = step
            return None
        return await step()

    async def _speaker_settled(self) -> MachineState[ReadingSession] | None:
        self._awaiting_stop = False
        step, self._next = self._next, None
        return None if step is None else await step()

    async def _resume(self) -> MachineState[ReadingSession]:
        return await resuming.resume(self)

    async def _think(self, question: str) -> MachineState[ReadingSession]:
        return thinking.ThinkingState(self.machine, question=question)

    @on(Stopped)
    async def _stopped(self, msg: Stopped) -> MachineState[ReadingSession] | None:
        if self._interrupts is not None and msg.last_sentence is not None:
            self.context.last_sentence = msg.last_sentence  # PersistCursor
        return await self._speaker_settled()

    @on(UtteranceCaptured)
    async def _captured(self, msg: UtteranceCaptured) -> None:
        self._capturing = False
        await self.send(TranscribeCmd(audio=msg.audio, sample_rate=msg.sample_rate, request_id=self.request_id))

    @on(TranscriptReady)
    async def _transcribed(self, msg: TranscriptReady) -> MachineState[ReadingSession] | None:
        self._capturing = False  # a transcript means the capture is over
        if not has_words(msg.text):
            return await self._then(self._resume)  # noise: as if nothing was said
        understood = understand_question(msg.text)
        await self.send(ShowTranscriptCmd(text=msg.text, understood=understood))
        if understood is Understood.STOP:
            return await self.end_reading()
        return await self._then(partial(self._think, msg.text))

    @on(EmptyTranscript)
    async def _nothing_heard(self, msg: EmptyTranscript) -> MachineState[ReadingSession] | None:
        self._capturing = False
        return await self._then(self._resume)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession] | None:
        if msg.trigger is StopTTSCmd:  # the cursor stays where READING left it
            await self.send(NotifyErrorCmd(message=f"Could not stop the reading: {msg.error}"))
            return await self._speaker_settled()
        if isinstance(msg.error, TurnTimeoutError):
            self._awaiting_stop = False  # the speaker never answered: wait no longer
            if self._next is not None:
                return await self._speaker_settled()
        if msg.trigger is CaptureUtteranceCmd:
            self._capturing = False
        await self.send(NotifyErrorCmd(message=f"Could not hear the question: {msg.error}"))
        return await self._then(self._resume)
