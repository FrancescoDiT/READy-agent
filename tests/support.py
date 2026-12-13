"""Shared test scaffolding: a bus harness and a tiny probe agent that exercises the framework.

The probe agent has two states: REST (the initial state, accepts Ask) and BUSY (owns one turn: it
orders Work and waits for Done). EchoWorker executes the Work."""

import asyncio
import unittest
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Final
from uuid import uuid4

from base_agent.agent.messages import StateTransition
from base_agent.agent.state.machine_state import MachineState
from base_agent.agent.state_machine import StateMachine
from base_agent.bus.bus_message import AgentCommand, BusMessage, ErrorMessage, TurnCommand, TurnEvent
from base_agent.bus.event_bus import EventBus
from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker

TIMEOUT: Final = 5.0


async def until(predicate: Callable[[], object]) -> None:
    """Wait for a condition instead of sleeping a fixed time. It polls: the condition is the state of
    another component, with no event to await."""
    async with asyncio.timeout(TIMEOUT):
        while not predicate():  # noqa: ASYNC110
            await asyncio.sleep(0.005)


@dataclass(frozen=True, slots=True)
class Ask(AgentCommand):
    query: str


@dataclass(frozen=True, slots=True)
class Started(TurnEvent):
    query: str


@dataclass(frozen=True, slots=True)
class Work(TurnCommand):
    query: str


@dataclass(frozen=True, slots=True)
class Done(TurnEvent):
    answer: str


@dataclass
class Journal:
    """The probe agent's session context: the answers of the finished turns."""

    answers: list[str] = field(default_factory=list)

    def record(self, answer: str) -> None:
        self.answers.append(answer)


class RestState(MachineState[Journal]):
    """Waiting for a query: the only state that accepts Ask."""

    name = "REST"

    @on(Ask)
    async def _ask(self, msg: Ask) -> MachineState[Journal]:
        if not msg.query.strip():
            raise ValueError("the question is empty")  # rejects the query, the agent stays at REST
        return BusyState(self.machine, query=msg.query)


class BusyState(MachineState[Journal]):
    """One turn: orders Work and waits for Done, or for a failure of the turn."""

    name = "BUSY"

    def __init__(self, machine: StateMachine[Journal], *, query: str) -> None:
        super().__init__(machine)
        self.query = query
        self._request_id = str(uuid4())

    @property
    def request_id(self) -> str:
        return self._request_id

    async def on_enter(self) -> None:
        await self.machine.publish(Started(query=self.query, request_id=self._request_id))
        await self.machine.publish(Work(query=self.query, request_id=self._request_id))

    @on(Done)
    async def _done(self, msg: Done) -> MachineState[Journal]:
        self.context.record(msg.answer)
        return self.machine.initial_state()

    @on(ErrorMessage)
    async def _failed(self, msg: ErrorMessage) -> MachineState[Journal]:
        return self.machine.initial_state()


class EchoWorker(ReactiveWorker):
    """Executes Work: answers "Echo: <query>", fails on the query "fail", and holds every reply
    while `gate` is cleared."""

    def __init__(self) -> None:
        self.calls: list[Work] = []
        self.gate = asyncio.Event()
        self.gate.set()

    @on(Work)
    async def _reply(self, msg: Work, out: Outbox) -> None:
        self.calls.append(msg)
        await self.gate.wait()
        if msg.query == "fail":
            raise RuntimeError("worker down")
        await out.publish(Done(answer=f"Echo: {msg.query}", request_id=msg.request_id))


class BusTestCase(unittest.IsolatedAsyncioTestCase):
    """A bus whose every message is recorded in `seen`. Call run_bus() to start dispatching."""

    async def asyncSetUp(self) -> None:
        self.bus = EventBus()
        self.seen: list[BusMessage] = []
        self.bus.subscribe(BusMessage, self._record)
        self._bus_task: asyncio.Task[None] | None = None

    async def asyncTearDown(self) -> None:
        if self._bus_task is not None:
            self._bus_task.cancel()
            await asyncio.gather(self._bus_task, return_exceptions=True)

    async def _record(self, msg: BusMessage) -> None:
        self.seen.append(msg)

    def run_bus(self) -> None:
        self._bus_task = asyncio.create_task(self.bus.run())

    async def settle(self) -> None:
        await asyncio.wait_for(self.bus.join(), TIMEOUT)

    def of[M: BusMessage](self, kind: type[M]) -> list[M]:
        return [m for m in self.seen if isinstance(m, kind)]

    def transitions(self) -> list[tuple[str | None, str]]:
        return [(m.from_state, m.to_state) for m in self.of(StateTransition)]

    def machine(self, journal: Journal | None = None, *, turn_timeout: float | None = None) -> StateMachine[Journal]:
        return StateMachine(
            self.bus,
            journal if journal is not None else Journal(),
            initial=RestState,
            turn_timeout=turn_timeout,
        )
