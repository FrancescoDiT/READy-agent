"""What every READy state shares: quitting from anywhere, stopping from any active state, and the
Final pseudostate."""

from typing import Final
from uuid import uuid4

from base_agent.agent.state.machine_state import MachineState
from base_agent.agent.state_machine import StateMachine
from base_agent.bus.bus_message import BusMessage
from base_agent.bus.handlers import on
from ready_agent.messages import (
    HideAnswerBoxCmd,
    HideLiveUI,
    NotifyErrorCmd,
    QuitRequested,
    ShowLiveSentenceCmd,
    StopRequested,
    StopTTSCmd,
)
from ready_agent.session import ReadingSession
from ready_agent.text.book import Book

type ReadyMachine = StateMachine[ReadingSession]

HEADING_SEPARATOR: Final = " \N{SINGLE RIGHT-POINTING ANGLE QUOTATION MARK} "  # between the levels of a heading path


class ReadyState(MachineState[ReadingSession]):
    """Base of every READy state. QuitRequested is accepted in every state."""

    async def send(self, *messages: BusMessage) -> None:
        for msg in messages:
            await self.machine.publish(msg)

    @property
    def book(self) -> Book:
        """The book being read: set by INGESTING before any state that reads it is entered."""
        book = self.context.book
        if book is None:
            raise RuntimeError(f"{self.name} needs a book, and none is loaded")
        return book

    async def live_sentence(self, index: int) -> None:
        """Show the paragraph of sentence `index` with that sentence highlighted."""
        sentence = self.book[index]
        paragraph = self.book.paragraph(index)
        await self.send(
            ShowLiveSentenceCmd(
                index=index,
                total=len(self.book),
                heading=HEADING_SEPARATOR.join(sentence.heading_path),
                paragraph=tuple(s.display for s in paragraph),
                position=index - paragraph[0].index,
            )
        )

    @on(QuitRequested)
    async def _quit(self, msg: QuitRequested) -> MachineState[ReadingSession] | None:
        self.context.quit(interrupted=msg.interrupted)
        return FinalState(self.machine)


class ActiveState(ReadyState):
    """A state that owns a turn: every state but IDLE and Final. StopRequested ends the reading
    from any of them; QuitRequested also silences the speaker first."""

    def __init__(self, machine: ReadyMachine, *, request_id: str | None = None) -> None:
        super().__init__(machine)
        self._request_id = request_id if request_id is not None else str(uuid4())
        self._silenced = False

    @property
    def request_id(self) -> str:
        return self._request_id

    async def silence(self) -> None:
        """Stop this turn's playback, including what it ordered that has not started yet. A
        playback of an earlier turn was already stopped by name when this turn interrupted it."""
        if not self._silenced:
            self._silenced = True
            await self.send(StopTTSCmd(cancels=self._request_id, request_id=self._request_id))

    async def end_reading(self, *, failed: bool = False, error: str | None = None) -> MachineState[ReadingSession]:
        """Back to IDLE: the reading is over (finished, stopped or failed)."""
        if error is not None:
            await self.send(NotifyErrorCmd(message=error))
        await self.send(HideAnswerBoxCmd(), HideLiveUI())
        self.context.end(failed=failed)
        return self.machine.initial_state()

    @on(StopRequested)
    async def _stop(self, msg: StopRequested) -> MachineState[ReadingSession]:
        await self.silence()
        return await self.end_reading()

    @on(QuitRequested)
    async def _quit(self, msg: QuitRequested) -> MachineState[ReadingSession] | None:
        await self.silence()
        return await super()._quit(msg)


class FinalState(ReadyState):
    """The Final pseudostate: the run ends with the session's exit code."""

    name = "FINAL"

    async def on_enter(self) -> None:
        self.machine.finish(self.context.exit_code)

    @on(QuitRequested)
    async def _quit(self, msg: QuitRequested) -> None:
        return None  # already quitting
