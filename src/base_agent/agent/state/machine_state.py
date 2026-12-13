import math
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, ClassVar

from base_agent.bus.bus_message import BusMessage
from base_agent.bus.handlers import handlers_of, resolve

if TYPE_CHECKING:
    from base_agent.agent.state_machine import StateMachine

type StateHandler = Callable[[BusMessage], Awaitable[MachineState | None]]


class MachineState[C]:
    """One state of the agent; `C` is the type of the agent's session context.

    A state reacts to messages with methods marked `@on(MessageType)`. A handler returns the next
    state, or None to stay; the machine performs the transition. This is also the gate of the
    agent: a state allows exactly the AgentCommands it has a handler for, and the machine rejects
    every other one visibly. Events without a handler are ignored.

    `on_enter`/`on_exit` are plain hooks: the machine publishes the StateTransition itself. A
    state that owns a turn exposes its `request_id`; the machine then delivers it only the
    TurnEvents and ErrorMessages of that turn, and ends the turn if it outlives `timeout` seconds
    (None: the machine's default turn timeout). A state that waits for long work re-arms its timer
    with `self.machine.rearm()` each time the work makes progress.
    """

    name: ClassVar[str]
    timeout: ClassVar[float | None] = None
    _handlers: ClassVar[dict[type[BusMessage], str]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._handlers = handlers_of(cls)
        if cls.timeout is not None and not (math.isfinite(cls.timeout) and cls.timeout > 0):
            raise TypeError(f"{cls.__qualname__}.timeout must be a positive number of seconds or None")

    def __init__(self, machine: StateMachine[C]) -> None:
        self.machine = machine

    @property
    def context(self) -> C:
        """The agent's session context: one object for the whole run, shared by every state."""
        return self.machine.context

    @property
    def request_id(self) -> str | None:
        """The turn this state owns, or None for a state that owns no turn."""
        return None

    async def on_enter(self) -> None:
        """Runs once the state is current and its StateTransition has been published."""

    async def on_exit(self) -> None:
        """Runs before the machine leaves the state, also when it leaves because of a failure."""

    def handler_for(self, msg: BusMessage) -> StateHandler | None:
        name = resolve(self._handlers, type(msg))
        return None if name is None else getattr(self, name)
