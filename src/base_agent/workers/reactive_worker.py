from collections.abc import Awaitable, Callable
from typing import Any, ClassVar

from base_agent.bus.bus_message import AgentCommand, BusMessage, Event
from base_agent.bus.handlers import handlers_of
from base_agent.bus.outbox import Outbox

type Reaction = Callable[[Any, Outbox], Awaitable[None]]


class ReactiveWorker:
    """A worker that acts only when a bus message summons it.

    Declare each reaction as an async method marked `@on(MessageType)` taking `(msg, out)`. The
    AgentRuntime subscribes the reactions; the worker never holds the bus. `out` publishes Events
    only (results, facts) and only until the reaction returns, so a reactive worker can neither
    act on its own nor give orders that bypass the state machine. Failures travel by raising: the
    bus turns them into an ErrorMessage (which ends the turn when the trigger was a TurnCommand).
    The runtime calls start() before the agent starts and stop() after the bus has drained.
    """

    # what a reactive worker may publish: facts, never orders
    publishes: ClassVar[tuple[type[BusMessage], ...]] = (Event,)
    _reactions: ClassVar[dict[type[BusMessage], str]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._reactions = handlers_of(cls)
        for topic in cls._reactions:
            if issubclass(topic, AgentCommand):
                raise TypeError(
                    f"{cls.__qualname__} reacts to {topic.__name__}: requests to the agent are executed "
                    "only by the state machine, which decides whether the current state allows them"
                )
        for kind in cls.publishes:
            if not issubclass(kind, Event):
                raise TypeError(f"{cls.__qualname__}.publishes may list only Events, not {kind.__name__}")

    async def start(self) -> None:
        """Called once by the runtime before the agent starts (load models, open devices).
        Raising aborts the run before any message flows."""

    async def stop(self) -> None:
        """Called once by the runtime after the bus has drained, if start() succeeded, also when
        the run failed: release what start() acquired."""

    def reactions(self) -> list[tuple[type[BusMessage], Reaction]]:
        """(message type, bound reaction) pairs, as the runtime subscribes them."""
        if not self._reactions:
            raise TypeError(f"{type(self).__qualname__} has no @on reaction: it would never run")
        return [(topic, getattr(self, name)) for topic, name in self._reactions.items()]
