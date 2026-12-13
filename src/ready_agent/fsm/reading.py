from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import listening
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.messages import BargeInDetected, SentencePlayed, SpeakSentenceCmd
from ready_agent.session import ReadingSession


class ReadingState(ActiveState):
    """Speaks the book one sentence at a time and keeps the cursor on the sentence being spoken.

    From INGESTING it orders the first sentence itself. From RESUMING it inherits the turn whose
    ResumeFromCmd is already playing sentence `start`, so it only waits for that SentencePlayed.
    Its timer is re-armed on every sentence: the whole book is never one deadline."""

    name = "READING"

    def __init__(
        self, machine: ReadyMachine, *, start: int, request_id: str | None = None, already_playing: bool = False
    ) -> None:
        super().__init__(machine, request_id=request_id)
        self._current = start
        self._already_playing = already_playing

    async def on_enter(self) -> None:
        self.context.last_sentence = self._current
        if not self._already_playing:
            await self._speak(self._current)

    async def _speak(self, index: int) -> None:
        self._current = index
        self.context.last_sentence = index  # the cursor follows the speaker, never the synthesis
        await self.live_sentence(index)
        sentence = self.book[index]
        await self.send(
            SpeakSentenceCmd(
                index=index, text=sentence.text, next_text=self.book.next_text(index), request_id=self.request_id
            )
        )

    @on(SentencePlayed)
    async def _played(self, msg: SentencePlayed) -> MachineState[ReadingSession] | None:
        if msg.index != self._current:
            return None  # not the sentence this state is waiting for
        if msg.index + 1 < len(self.book):
            self.machine.rearm()
            await self._speak(msg.index + 1)
            return None
        return await self.end_reading()  # DocumentFinished

    @on(BargeInDetected)
    async def _barge_in(self, msg: BargeInDetected) -> MachineState[ReadingSession]:
        return listening.ListeningState(self.machine, interrupts=self.request_id)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession]:
        await self.silence()
        return await self.end_reading(failed=True, error=f"Reading stopped: {msg.error}")
