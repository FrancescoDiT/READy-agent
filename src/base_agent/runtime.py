"""AgentRuntime: wires the workers to the bus and owns the lifecycle of one agent."""

import asyncio
import logging
from collections.abc import Iterable
from typing import Any, Final

from base_agent.agent.state_machine import StateMachine
from base_agent.bus.bus_message import BusMessage, ErrorMessage
from base_agent.bus.event_bus import EventBus
from base_agent.bus.outbox import Outbox
from base_agent.workers.active_worker import ActiveWorker
from base_agent.workers.reactive_worker import Reaction, ReactiveWorker

EXIT_OK: Final = 0
EXIT_FAILED: Final = 1  # a worker failed to start, or an active worker failed

_log = logging.getLogger(__name__)

type Worker = ActiveWorker | ReactiveWorker


class _Subscription:
    """Adapts a reactive worker's reaction to a bus handler. It hands the reaction a fresh Outbox
    and closes it when the reaction returns. Equal for the same worker and reaction, so attaching
    a worker twice cannot duplicate deliveries (the bus deduplicates equal handlers)."""

    def __init__(self, bus: EventBus, reaction: Reaction, publishes: tuple[type[BusMessage], ...]) -> None:
        self._bus = bus
        self._reaction = reaction
        self._publishes = publishes
        self.__qualname__: str = getattr(reaction, "__qualname__", repr(reaction))  # the bus names failures after it

    async def __call__(self, msg: BusMessage) -> None:
        out = Outbox(self._bus, allowed=self._publishes, owner=self.__qualname__)
        try:
            await self._reaction(msg, out)
        finally:
            out.close()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Subscription) and other._reaction == self._reaction and other._bus is self._bus

    def __hash__(self) -> int:
        return hash(self._reaction)


def attach(bus: EventBus, worker: ReactiveWorker) -> None:
    """Subscribe every reaction of a reactive worker. Attaching the same worker twice is a no-op."""
    for topic, reaction in worker.reactions():
        bus.subscribe(topic, _Subscription(bus, reaction, worker.publishes))


class AgentRuntime:
    """Runs one agent: the bus, the state machine, its reactive and its active workers.

    run() starts the bus, calls every worker's start() (reactive workers first, so they are ready
    before any input arrives), starts the machine and runs every active worker until one of these
    happens: a state calls machine.finish(code), every active worker has returned, or one has
    failed (its failure is reported as an ErrorMessage). The other active workers are then
    cancelled and the machine is finished, if no state did it, with EXIT_OK or EXIT_FAILED: from
    then on it handles no message, so nothing new is ordered. The work already in flight may
    finish for at most `shutdown_timeout` seconds (what is left is cancelled), and every started
    worker's stop() runs, in reverse order."""

    def __init__(
        self,
        bus: EventBus,
        machine: StateMachine[Any],
        *,
        reactive: Iterable[ReactiveWorker] = (),
        active: Iterable[ActiveWorker] = (),
        shutdown_timeout: float = 30.0,
    ) -> None:
        if not shutdown_timeout > 0:
            raise ValueError("shutdown_timeout must be positive")
        self._bus = bus
        self._machine = machine
        self._reactive = tuple(reactive)
        self._active = tuple(active)
        self._shutdown_timeout = shutdown_timeout
        for worker in self._reactive:
            attach(bus, worker)

    @property
    def machine(self) -> StateMachine[Any]:
        return self._machine

    async def run(self) -> int:
        """The exit code: the one a state gave to machine.finish(), else EXIT_OK when the active
        workers returned and EXIT_FAILED when a worker failed (the failure is already on the bus).
        Cancelling run() skips the drain, the way out of a shutdown that hangs: the active workers
        and the work in flight are cancelled at once, then every started worker's stop() runs, and
        the cancellation goes on."""
        bus_task = asyncio.create_task(self._bus.run(), name="event-bus")
        started: list[Worker] = []
        try:
            if not await self._start_workers(started):
                self._machine.finish(EXIT_FAILED)
                await self._drain()  # deliver the start failure to the observers
                return EXIT_FAILED
            await self._machine.start()
            # The first finish() counts: a state's own code, when one ended the run. Otherwise the
            # machine must not go on ordering work (e.g. the next sentence) while the bus drains.
            self._machine.finish(await self._run_until_done())
            await self._drain()
            return await self._machine.wait_finished()
        finally:
            try:
                # cancel what the drain abandoned before stop() releases what it may still use
                bus_task.cancel()
                await asyncio.gather(bus_task, return_exceptions=True)
            finally:
                await self._stop_workers(started)

    async def _start_workers(self, started: list[Worker]) -> bool:
        for worker in (*self._reactive, *self._active):
            try:
                await worker.start()
            except Exception as exc:  # noqa: BLE001 - reported on the bus, the run is aborted
                self._bus.publish_nowait(ErrorMessage(source=f"{type(worker).__qualname__}.start", error=exc))
                return False
            started.append(worker)
        return True

    async def _stop_workers(self, started: list[Worker]) -> None:
        # the bus is down: stop failures are logged, and never prevent the other stops. A
        # cancellation does not either (they release devices): it is raised again at the end.
        cancelled = False
        for worker in reversed(started):
            try:
                await worker.stop()
            except asyncio.CancelledError:
                cancelled = True
            except Exception as exc:  # noqa: BLE001 - logged, the other workers still stop
                _log.error("%s.stop failed: %r", type(worker).__qualname__, exc)
        if cancelled:
            raise asyncio.CancelledError

    async def _run_until_done(self) -> int:
        finished = asyncio.create_task(self._machine.wait_finished(), name="machine-finished")
        workers = asyncio.create_task(self._run_active_workers(), name="active-workers")
        try:
            await asyncio.wait({finished, workers}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            # also when run() is cancelled: no active worker outlives this call
            for task in (finished, workers):
                task.cancel()
            await asyncio.gather(finished, workers, return_exceptions=True)
        if not finished.cancelled():
            return finished.result()
        return EXIT_OK if workers.result() else EXIT_FAILED

    async def _run_active_workers(self) -> bool:
        failed = False
        try:
            async with asyncio.TaskGroup() as group:
                for worker in self._active:
                    group.create_task(self._supervise(worker), name=f"active:{type(worker).__qualname__}")
        except* Exception:  # noqa: BLE001 - each failure was already reported by _supervise
            failed = True
        return not failed

    async def _supervise(self, worker: ActiveWorker) -> None:
        name = type(worker).__qualname__
        out = Outbox(self._bus, allowed=worker.publishes, owner=name)
        try:
            await worker.run(out)
        except Exception as exc:
            self._bus.publish_nowait(ErrorMessage(source=f"{name}.run", error=exc))
            raise  # the TaskGroup cancels the other active workers
        finally:
            out.close()

    async def _drain(self) -> None:
        try:
            async with asyncio.timeout(self._shutdown_timeout):
                await self._bus.join()
        except TimeoutError:
            _log.warning("shutdown: work still in flight after %ss was abandoned", self._shutdown_timeout)
