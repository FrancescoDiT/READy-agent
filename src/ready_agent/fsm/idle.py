from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.handlers import on
from ready_agent.fsm import ingesting
from ready_agent.fsm.base import ReadyState
from ready_agent.messages import DocumentSubmitted
from ready_agent.session import ReadingSession


class IdleState(ReadyState):
    """Standby, waiting for files: the initial state, and where every reading ends.

    A CLI run has one reading only: once it is over, entering IDLE ends the run (IDLE -> Final)."""

    name = "IDLE"

    async def on_enter(self) -> None:
        if self.context.over:
            self.machine.finish(self.context.exit_code)

    @on(DocumentSubmitted)
    async def _submitted(self, msg: DocumentSubmitted) -> MachineState[ReadingSession]:
        if not msg.files:
            raise ValueError("no file to read")  # rejected: the agent stays IDLE
        self.context.begin()
        return ingesting.IngestingState(self.machine, files=msg.files)
