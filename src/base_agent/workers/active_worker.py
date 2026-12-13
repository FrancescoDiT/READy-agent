from abc import ABC, abstractmethod
from typing import ClassVar

from base_agent.bus.bus_message import AgentCommand, BusMessage, Event
from base_agent.bus.outbox import Outbox


class ActiveWorker(ABC):
    """A worker with its own lifecycle that interacts with the bus on its own initiative, for
    example by reading the keyboard.

    The AgentRuntime calls start() before the agent starts, run(out) once it has started, and
    cancels run() at shutdown (put cleanup in a finally, or in stop()). `out` publishes Events and
    AgentCommands: an active worker may ask the agent (whose current state decides) but never give
    orders to other workers. If run() raises, the runtime reports the failure as an ErrorMessage
    and stops the agent.
    """

    publishes: ClassVar[tuple[type[BusMessage], ...]] = (AgentCommand, Event)

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        for kind in cls.publishes:
            if not issubclass(kind, AgentCommand | Event):
                raise TypeError(
                    f"{cls.__qualname__}.publishes may list only AgentCommands and Events, not {kind.__name__}"
                )

    async def start(self) -> None:  # noqa: B027 - an optional hook: most workers need no setup
        """Called once by the runtime before the agent starts (load models, open devices).
        Raising aborts the run before any message flows."""

    @abstractmethod
    async def run(self, out: Outbox) -> None:
        """The worker's lifecycle: return when there is nothing left to produce."""

    async def stop(self) -> None:  # noqa: B027 - an optional hook: most workers hold nothing
        """Called once by the runtime after the bus has drained, if start() succeeded, also when
        the run failed: release what start() acquired."""
