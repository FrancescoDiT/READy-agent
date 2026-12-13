import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass

from base_agent.agent.messages import StateTransition
from base_agent.agent.state.machine_state import MachineState
from base_agent.bus.bus_message import AgentCommand, BusMessage, ErrorMessage, Event, TurnEvent
from base_agent.bus.event_bus import EventBus

type StateFactory[C] = Callable[[StateMachine[C]], MachineState[C]]


class CommandNotAllowedError(RuntimeError):
    """An AgentCommand arrived in a state that does not accept it."""


class TurnTimeoutError(TimeoutError):
    """A turn did not finish within its state's timeout."""


@dataclass(frozen=True, slots=True)
class _TurnDeadline(ErrorMessage):
    """The machine's own timeout report. Its type tells it apart from a worker failure that
    happens to be a TurnTimeoutError, which ends the turn like any other failure."""


class StateMachine[C]:
    """The agent: it owns the session context and the current state, and gates every request.

    It executes every AgentCommand and observes every Event and ErrorMessage; the current state
    decides what to do with each (see MachineState). Messages are handled one at a time under a
    lock (Run-to-Completion): the bus dispatches each message in its own task, so without the lock
    two handlers could interleave in the middle of a transition.

    The context is one agent-defined object for the whole run: it survives every transition and
    every fall-back, so a failure never loses what the agent knows.

    Any failure inside a state that owns a turn ends the turn: a worker's failure, a handler or
    on_enter of the state raising, or the turn outliving its state's timeout (`turn_timeout` by
    default). The machine reports it as an ErrorMessage of that turn and the state's
    @on(ErrorMessage) handler decides where to go. A state without one, or whose @on(ErrorMessage)
    handler raises too, falls back to a fresh initial state, so the machine is never stuck.

    A state ends the whole run with `finish(exit_code)` (the Final pseudostate); the runtime then
    stops the active workers, drains the bus and returns that code. The runtime finishes the machine
    itself when the run ends otherwise (an active worker failed, or every one returned). Once
    finished, the machine handles no further message: no handler runs, no AgentCommand is
    rejected and no failed turn falls back, so the work already in flight completes and nothing
    new is ordered."""

    def __init__(
        self,
        bus: EventBus,
        context: C,
        *,
        initial: StateFactory[C],
        turn_timeout: float | None = None,
    ) -> None:
        if turn_timeout is not None and not (math.isfinite(turn_timeout) and turn_timeout > 0):
            raise ValueError("turn_timeout must be a positive number of seconds")
        self._bus = bus
        self._context = context
        self._initial = initial
        self._turn_timeout = turn_timeout
        self._deadline: asyncio.TimerHandle | None = None
        # the timeout ErrorMessage of the current arming, still to be handled; any other
        # TurnTimeoutError is stale (the state re-armed or left meanwhile) and is dropped
        self._live_timeout: ErrorMessage | None = None
        self._lock = asyncio.Lock()
        self._started = False
        self._exit_code: int | None = None
        self._finished = asyncio.Event()
        self._state = initial(self)
        for topic in (AgentCommand, Event, ErrorMessage):
            bus.subscribe(topic, self._on_bus_message)

    @property
    def state_name(self) -> str:
        return self._state.name

    @property
    def context(self) -> C:
        return self._context

    @property
    def exit_code(self) -> int | None:
        """The code passed to finish(), or None while the run goes on."""
        return self._exit_code

    def initial_state(self) -> MachineState[C]:
        """A fresh instance of the resting state, the target of a finished or failed turn."""
        return self._initial(self)

    async def start(self) -> None:
        """Enter the initial state. Safe to call more than once."""
        async with self._lock:
            await self._ensure_started()

    async def publish(self, msg: BusMessage) -> None:
        """How states talk to the bus."""
        await self._bus.publish(msg)

    def rearm(self) -> None:
        """Restart the current turn's timer: for a state whose work goes on as long as it makes
        progress (e.g. one reply per sentence). Call it from a handler or on_enter."""
        self._disarm()
        self._arm(self._state)

    def finish(self, exit_code: int = 0) -> None:
        """End the run with `exit_code`: from now on no message is handled. Only the first call
        counts. A handler or on_enter that calls it still completes."""
        if self._exit_code is None:
            self._exit_code = exit_code
            self._disarm()
            self._finished.set()

    async def wait_finished(self) -> int:
        """Wait until finish() is called; returns its exit code."""
        await self._finished.wait()
        assert self._exit_code is not None  # set before the event
        return self._exit_code

    # Lock held by the caller. A message can reach the machine before start() ran: without this,
    # start() would later "enter" a state it is no longer in.
    async def _ensure_started(self) -> None:
        if not self._started:
            self._started = True
            await self._enter(self._state, previous=None)

    async def _on_bus_message(self, msg: BusMessage) -> None:
        async with self._lock:
            if self._exit_code is not None:
                return  # the Final pseudostate: the run is over
            if not self._started and isinstance(msg, ErrorMessage):
                return  # e.g. a worker's start() failed: the run is aborted before the agent starts
            await self._ensure_started()
            state = self._state
            if isinstance(msg, TurnEvent | ErrorMessage) and msg.request_id != state.request_id:
                return  # it belongs to another turn (late, or foreign): never to this state
            if isinstance(msg, _TurnDeadline):
                if msg is not self._live_timeout:
                    return  # a deadline the state has re-armed or left since
                self._live_timeout = None
            handler = state.handler_for(msg)
            if handler is None:
                if isinstance(msg, AgentCommand):
                    await self.publish(
                        ErrorMessage(
                            source=f"StateMachine {state.name}",
                            error=CommandNotAllowedError(f"{type(msg).__name__} is not allowed in state {state.name}"),
                            trigger=type(msg),
                        )
                    )
                elif isinstance(msg, ErrorMessage) and msg.request_id is not None:
                    # the turn failed and the state does not say what to do: it must not hang
                    await self._fall_back(None, run_exit=True)
                return
            try:
                next_state = await handler(msg)
            except Exception as exc:
                if state.request_id is None:
                    raise  # no turn to end: the bus reports the failure
                report = ErrorMessage(
                    source=f"StateMachine {state.name}", error=exc, trigger=type(msg), request_id=state.request_id
                )
                if isinstance(msg, ErrorMessage):
                    await self._fall_back(report, run_exit=True)  # the state failed at handling a failure
                else:
                    await self._report_turn_failure(state, report)
                return
            if next_state is not None:
                await self._transition(next_state)

    # Lock held by the caller.
    async def _transition(self, new_state: MachineState[C]) -> None:
        previous = self._state
        try:
            self._disarm()
            await previous.on_exit()
        except Exception as exc:  # noqa: BLE001 - reported by _fall_back, the machine recovers
            report = ErrorMessage(
                source=f"StateMachine {previous.name} -> {new_state.name}", error=exc, request_id=previous.request_id
            )
            await self._fall_back(report, run_exit=False)
            return
        self._state = new_state
        try:
            await self._enter(new_state, previous=previous.name)
        except Exception as exc:  # noqa: BLE001 - reported to the state, the machine recovers
            report = ErrorMessage(
                source=f"StateMachine {previous.name} -> {new_state.name}", error=exc, request_id=new_state.request_id
            )
            await self._report_turn_failure(new_state, report)

    # Lock held by the caller. A turn state that fails decides where to go, like for a worker's
    # failure: the report reaches its @on(ErrorMessage) handler through the bus (its timer is still
    # armed). A state that cannot handle it is left at once: never stay half-transitioned, e.g. in
    # a turn state whose order was never published.
    async def _report_turn_failure(self, state: MachineState[C], report: ErrorMessage) -> None:
        if state.request_id is not None and state.handler_for(report) is not None:
            self._bus.publish_nowait(report)
        else:
            await self._fall_back(report, run_exit=True)

    async def _enter(self, state: MachineState[C], *, previous: str | None) -> None:
        await self.publish(StateTransition(from_state=previous, to_state=state.name))
        self._arm(state)
        await state.on_enter()

    # Report the failure (unless it is already on the bus), leave the failed state, enter a fresh
    # initial state. publish_nowait: recovery must not suspend.
    async def _fall_back(self, report: ErrorMessage | None, *, run_exit: bool) -> None:
        if report is not None:
            self._bus.publish_nowait(report)
        failed = self._state
        self._disarm()
        if run_exit:
            try:
                await failed.on_exit()
            except Exception as exit_exc:  # noqa: BLE001 - reported, recovery goes on
                self._bus.publish_nowait(ErrorMessage(source=f"StateMachine {failed.name} on_exit", error=exit_exc))
        self._state = self.initial_state()
        await self._enter(self._state, previous=failed.name)

    def _arm(self, state: MachineState[C]) -> None:
        request_id = state.request_id
        timeout = state.timeout if state.timeout is not None else self._turn_timeout
        if timeout is not None and request_id is not None and self._exit_code is None:
            loop = asyncio.get_running_loop()
            self._deadline = loop.call_later(timeout, self._expire, state.name, request_id, timeout)

    def _disarm(self) -> None:
        self._live_timeout = None
        if self._deadline is not None:
            self._deadline.cancel()
            self._deadline = None

    def _expire(self, state_name: str, request_id: str, timeout: float) -> None:
        self._deadline = None
        self._live_timeout = _TurnDeadline(
            source=f"StateMachine {state_name}",
            error=TurnTimeoutError(f"the turn did not finish within {timeout}s"),
            request_id=request_id,
        )
        self._bus.publish_nowait(self._live_timeout)
