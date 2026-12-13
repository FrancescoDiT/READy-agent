"""The bus vocabulary every agent shares: the message kinds and ErrorMessage.

An agent defines its own messages by subclassing these kinds.
All messages are frozen, slotted dataclasses: once published, nobody can change them.
"""

import time
from dataclasses import dataclass, field
from enum import IntEnum


class Priority(IntEnum):
    """Dequeue order of the bus: lower values leave the queue first."""

    HIGH = 0
    NORMAL = 10


@dataclass(frozen=True, slots=True)
class BusMessage:
    # time.monotonic() at creation: good for latencies inside one process, it is not a wall clock
    timestamp: float = field(default_factory=time.monotonic, kw_only=True)
    priority: int = field(default=Priority.NORMAL, kw_only=True)


@dataclass(frozen=True, slots=True)
class Event(BusMessage):
    """Something that happened. Any number of subscribers may observe it."""


@dataclass(frozen=True, slots=True)
class Command(BusMessage):
    """An order. Its executor is a handler subscribed to a Command subclass; a handler subscribed
    to Command itself, or to BusMessage, only observes it. A Command that nobody executes is
    reported on the bus as an UnroutedCommandError."""


@dataclass(frozen=True, slots=True)
class AgentCommand(Command):
    """A request addressed to the agent itself (for example a typed query). Only the state machine
    executes it, and the current state decides whether it is allowed."""


@dataclass(frozen=True, slots=True)
class TurnEvent(Event):
    """An event that belongs to one turn of the agent. The state machine delivers it only to the
    state that owns that turn, so a late reply of an old turn can never close the current one."""

    request_id: str = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class TurnCommand(Command):
    """An order issued for one turn. When its executor fails, the failure ends that turn."""

    request_id: str = field(kw_only=True)


@dataclass(frozen=True, slots=True)
class UiCommand(BusMessage):
    """A fire-and-forget update for whatever shows the agent to the user (a panel, a status line).

    States publish it; any number of views observe it. It is neither a Command nor an Event: a
    UiCommand nobody shows is not an error, a view that fails never ends a turn, and workers cannot
    publish it (their outboxes allow only Events and AgentCommands)."""


@dataclass(frozen=True, slots=True)
class ErrorMessage(BusMessage):
    """The only way failures travel on the bus. Neither an Event nor a Command, and published with
    HIGH priority so that it overtakes the traffic still queued."""

    source: str  # the component that failed (handler qualname, state name, ...)
    error: Exception
    trigger: type[BusMessage] | None = None  # type of the message being handled when it failed
    request_id: str | None = None  # set only when the failure ends a specific turn
    priority: int = field(default=Priority.HIGH, kw_only=True)
