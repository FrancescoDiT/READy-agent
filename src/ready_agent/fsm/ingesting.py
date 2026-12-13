from pathlib import Path

from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import ErrorMessage
from base_agent.bus.handlers import on
from ready_agent.fsm import reading
from ready_agent.fsm.base import ActiveState, ReadyMachine
from ready_agent.messages import ChunksIndexed, ConvertDocCmd, IngestCmd, MarkdownReady
from ready_agent.session import ReadingSession


class IngestingState(ActiveState):
    """Converts the files to markdown and sentences (DocumentWorker), then indexes them for
    retrieval (RagToolWorker). One turn for both steps; a failure of either is IngestionFailed."""

    name = "INGESTING"
    timeout = 1800.0  # converting every file, then embedding a long book on the CPU (models are fetched before)

    def __init__(self, machine: ReadyMachine, *, files: tuple[Path, ...]) -> None:
        super().__init__(machine)
        self._files = files

    async def on_enter(self) -> None:
        await self.send(ConvertDocCmd(files=self._files, request_id=self.request_id))

    @on(MarkdownReady)
    async def _converted(self, msg: MarkdownReady) -> MachineState[ReadingSession] | None:
        if not msg.book.sentences:
            return await self.end_reading(failed=True, error="There is no text to read in these files.")
        self.context.book = msg.book
        await self.send(IngestCmd(book=msg.book, request_id=self.request_id))
        return None

    @on(ChunksIndexed)
    async def _indexed(self, msg: ChunksIndexed) -> MachineState[ReadingSession]:
        return reading.ReadingState(self.machine, start=0)

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[ReadingSession]:
        return await self.end_reading(failed=True, error=f"Could not prepare the files: {msg.error}")
