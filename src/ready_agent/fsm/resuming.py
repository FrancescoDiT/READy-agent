from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import listening, reading
from ready_agent.fsm.base import ActiveState
from ready_agent.messages import BargeInDetected, PlaybackResumed, ResumeFromCmd
from ready_agent.session import ReadingSession


async def resume(state: ActiveState) -> MachineState[ReadingSession]:
    """Where an interruption goes back to: RESUMING at the cursor, or IDLE when the cursor is past
    the last sentence (the user spoke right after the book's last word, so the reading is over)."""
    if state.context.last_sentence >= len(state.book):
        return await state.end_reading()
    return ResumingState(state.machine)


class ResumingState(ActiveState):
    """Restarts the narration at the cursor: the start of the interrupted sentence, right after
    the last full stop. READING takes over this turn once the sentence is playing; a barge-in
    before that interrupts the resumed sentence as it would in READING. Enter it through
    resume()."""

    name = "RESUMING"

    async def on_enter(self) -> None:
        index = self.context.last_sentence
        await self.send(
            ResumeFromCmd(
                index=index,
                text=self.book[index].text,
                next_text=self.book.next_text(index),
                request_id=self.request_id,
            )
        )

    @on(PlaybackResumed)
    async def _resumed(self, msg: PlaybackResumed) -> MachineState[ReadingSession] | None:
        if msg.index != self.context.last_sentence:
            return None  # not the sentence this state asked for
        await self.live_sentence(msg.index)
        return reading.ReadingState(self.machine, start=msg.index, request_id=self.request_id, already_playing=True)

    @on(BargeInDetected)
    async def _barge_in(self, msg: BargeInDetected) -> MachineState[ReadingSession]:
        # as in READING: the resumed sentence may already be audible (BargeInDetected is HIGH
        # priority, so it can overtake PlaybackResumed)
        return listening.ListeningState(self.machine, interrupts=self.request_id)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession]:
        await self.silence()
        return await self.end_reading(failed=True, error=f"Could not resume reading: {msg.error}")
