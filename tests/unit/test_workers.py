"""Unit tests of the worker contracts (reactive and active) and of the AgentRuntime."""

import asyncio
import unittest
from dataclasses import dataclass

from base_agent.agent import MachineState, StateMachine
from base_agent.bus import (
    BusMessage,
    Command,
    ErrorMessage,
    Event,
    Outbox,
    OutboxClosedError,
    PublishNotAllowedError,
    UiCommand,
    on,
)
from base_agent.runtime import EXIT_FAILED, EXIT_OK, AgentRuntime, attach
from base_agent.workers import ActiveWorker, ReactiveWorker
from tests.support import TIMEOUT, Ask, BusTestCase, BusyState, Done, EchoWorker, Journal, RestState, Work, until


@dataclass(frozen=True, slots=True)
class Ping(Event):
    pass


@dataclass(frozen=True, slots=True)
class Pong(Event):
    pass


@dataclass(frozen=True, slots=True)
class Banner(UiCommand):
    text: str


class PingPong(ReactiveWorker):
    def __init__(self) -> None:
        self.kept: Outbox | None = None

    @on(Ping)
    async def _pong(self, msg: Ping, out: Outbox) -> None:
        self.kept = out
        await out.publish(Pong())


class ReactiveWorkerContractTests(BusTestCase):
    async def test_reactions_are_subscribed_by_attach_and_publish_through_their_outbox(self) -> None:
        attach(self.bus, PingPong())
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(self.of(Pong)), 1)

    async def test_attaching_the_same_worker_twice_does_not_duplicate_deliveries(self) -> None:
        worker = PingPong()
        attach(self.bus, worker)
        attach(self.bus, worker)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(self.of(Pong)), 1)

    async def test_the_outbox_is_closed_once_the_reaction_returns(self) -> None:
        worker = PingPong()
        attach(self.bus, worker)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        assert worker.kept is not None
        with self.assertRaises(OutboxClosedError):
            await worker.kept.publish(Pong())  # acting on its own, outside a summons

    async def test_a_reactive_worker_cannot_give_orders(self) -> None:
        class Rogue(ReactiveWorker):
            @on(Ping)
            async def _order(self, msg: Ping, out: Outbox) -> None:
                await out.publish(Work(query="q", request_id="r"))

        await self._assert_refused(Rogue(), Work)

    async def test_a_reactive_worker_cannot_drive_the_screen(self) -> None:
        class Rogue(ReactiveWorker):
            @on(Ping)
            async def _show(self, msg: Ping, out: Outbox) -> None:
                await out.publish(Banner(text="hi"))

        await self._assert_refused(Rogue(), Banner)

    async def _assert_refused(self, worker: ReactiveWorker, kind: type[BusMessage]) -> None:
        attach(self.bus, worker)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, PublishNotAllowedError)
        self.assertEqual(self.of(kind), [])

    async def test_a_reactive_worker_may_observe_ui_commands(self) -> None:
        shown: list[str] = []

        class View(ReactiveWorker):
            @on(Banner)
            async def _show(self, msg: Banner, out: Outbox) -> None:
                shown.append(msg.text)

        attach(self.bus, View())
        self.run_bus()
        await self.bus.publish(Banner(text="hello"))
        await self.settle()
        self.assertEqual(shown, ["hello"])

    def test_the_contract_is_checked_when_the_class_is_created(self) -> None:
        with self.assertRaisesRegex(TypeError, "state machine"):

            class Bypass(ReactiveWorker):  # executing a request to the agent bypasses the gate
                @on(Ask)
                async def _ask(self, msg: Ask, out: Outbox) -> None: ...

        with self.assertRaises(TypeError):

            class Orders(ReactiveWorker):
                publishes = (Command,)

        with self.assertRaises(TypeError):

            class Screen(ReactiveWorker):
                publishes = (Banner,)

    def test_a_worker_without_reactions_is_refused(self) -> None:
        class Idle(ReactiveWorker):
            pass

        with self.assertRaises(TypeError):
            Idle().reactions()

    async def test_a_reactive_worker_may_observe_every_message(self) -> None:
        seen: list[BusMessage] = []

        class Observer(ReactiveWorker):
            @on(BusMessage)
            async def _see(self, msg: BusMessage, out: Outbox) -> None:
                seen.append(msg)

        attach(self.bus, Observer())
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual([type(m) for m in seen], [Ping])


class ActiveWorkerContractTests(unittest.TestCase):
    def test_a_subclass_without_run_cannot_be_instantiated(self) -> None:
        class NoRun(ActiveWorker):
            pass

        with self.assertRaises(TypeError):
            NoRun()  # ty: ignore[abstract-class-instantiation]

    def test_an_active_worker_may_not_declare_orders_or_screen_updates(self) -> None:
        for kind in (Work, Banner):
            with self.subTest(kind.__name__), self.assertRaises(TypeError):

                class Orders(ActiveWorker):
                    publishes = (kind,)

                    async def run(self, out: Outbox) -> None: ...


class Producer(ActiveWorker):
    def __init__(self, *messages: BusMessage) -> None:
        self.messages = messages

    async def run(self, out: Outbox) -> None:
        for msg in self.messages:
            await out.publish(msg)


class Forever(ActiveWorker):
    def __init__(self) -> None:
        self.cancelled = False

    async def run(self, out: Outbox) -> None:
        try:
            await asyncio.sleep(TIMEOUT * 10)
        finally:
            self.cancelled = True


class Crashing(ActiveWorker):
    async def run(self, out: Outbox) -> None:
        raise RuntimeError("tty is gone")


class HeldUntilFinished(EchoWorker):
    """An EchoWorker whose replies wait until `machine` has finished: they are then the work in
    flight while the bus drains."""

    def __init__(self, machine: StateMachine[Journal]) -> None:
        super().__init__()
        self.machine = machine

    @on(Work)
    async def _reply(self, msg: Work, out: Outbox) -> None:
        self.calls.append(msg)
        await self.machine.wait_finished()
        await out.publish(Done(answer=f"Echo: {msg.query}", request_id=msg.request_id))


class Asking(ActiveWorker):
    """Asks `query`, waits until `worker` holds the turn's Work, then returns, or fails with `error`."""

    def __init__(self, worker: EchoWorker, query: str, *, error: Exception | None = None) -> None:
        self.worker, self.query, self.error = worker, query, error

    async def run(self, out: Outbox) -> None:
        await out.publish(Ask(query=self.query))
        await until(lambda: self.worker.calls)
        if self.error is not None:
            raise self.error


class Lifecycle:
    """Records start/stop calls of the workers that share it, in order."""

    def __init__(self) -> None:
        self.calls: list[str] = []


class HookedReactive(ReactiveWorker):
    def __init__(self, name: str, log: Lifecycle, *, fail_start: bool = False, fail_stop: bool = False) -> None:
        self.name, self.log, self.fail_start, self.fail_stop = name, log, fail_start, fail_stop

    async def start(self) -> None:
        self.log.calls.append(f"start {self.name}")
        if self.fail_start:
            raise RuntimeError(f"{self.name} cannot start")

    async def stop(self) -> None:
        self.log.calls.append(f"stop {self.name}")
        if self.fail_stop:
            raise RuntimeError(f"{self.name} cannot stop")

    @on(Ping)
    async def _ping(self, msg: Ping, out: Outbox) -> None:
        self.log.calls.append(f"ping {self.name}")


class HookedActive(Producer):
    def __init__(self, name: str, log: Lifecycle, *messages: BusMessage) -> None:
        super().__init__(*messages)
        self.name, self.log = name, log

    async def start(self) -> None:
        self.log.calls.append(f"start {self.name}")

    async def run(self, out: Outbox) -> None:
        self.log.calls.append(f"run {self.name}")
        await super().run(out)

    async def stop(self) -> None:
        self.log.calls.append(f"stop {self.name}")


class FinalState(MachineState[Journal]):
    name = "FINAL"

    async def on_enter(self) -> None:
        self.machine.finish(42)


class QuittingRest(RestState):
    """REST that ends the run when it receives Ask("quit")."""

    @on(Ask)
    async def _ask(self, msg: Ask) -> MachineState[Journal]:
        if msg.query == "quit":
            return FinalState(self.machine)
        return await super()._ask(msg)


class AgentRuntimeTests(BusTestCase):
    async def test_once_every_active_worker_returns_only_the_work_in_flight_drains(self) -> None:
        journal = Journal()
        machine = self.machine(journal)
        worker = HeldUntilFinished(machine)
        runtime = AgentRuntime(self.bus, machine, reactive=[worker], active=[Asking(worker, "a")])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_OK)
        self.assertEqual(machine.exit_code, EXIT_OK)  # the runtime finished the machine
        self.assertEqual([d.answer for d in self.of(Done)], ["Echo: a"])  # drained before return
        self.assertEqual(journal.answers, [])  # handled by no state: the run was over
        self.assertEqual(self.transitions(), [(None, "REST"), ("REST", "BUSY")])  # started before the input

    async def test_an_active_worker_failure_is_reported_and_stops_the_others(self) -> None:
        forever = Forever()
        runtime = AgentRuntime(self.bus, self.machine(), active=[forever, Crashing()])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_FAILED)
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "Crashing.run")
        self.assertEqual(str(error.error), "tty is gone")
        self.assertTrue(forever.cancelled)

    async def test_an_active_worker_cannot_give_orders_to_workers(self) -> None:
        rogue = Producer(Work(query="q", request_id="r"))
        runtime = AgentRuntime(self.bus, self.machine(), reactive=[EchoWorker()], active=[rogue])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_FAILED)
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, PublishNotAllowedError)
        self.assertEqual(self.of(Work), [])

    async def test_drain_gives_up_after_the_shutdown_timeout(self) -> None:
        worker = EchoWorker()
        worker.gate.clear()  # the turn never finishes
        runtime = AgentRuntime(
            self.bus,
            self.machine(),
            reactive=[worker],
            active=[Asking(worker, "a")],
            shutdown_timeout=0.05,
        )
        with self.assertLogs("base_agent.runtime", "WARNING"):
            self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_OK)
        self.assertEqual(runtime.machine.state_name, "BUSY")

    def test_shutdown_timeout_must_be_positive(self) -> None:
        for bad in (0, -1, float("nan")):
            with self.subTest(bad), self.assertRaises(ValueError):
                AgentRuntime(self.bus, self.machine(), shutdown_timeout=bad)


class LifecycleHookTests(BusTestCase):
    async def test_workers_start_before_the_agent_and_stop_after_the_drain_in_reverse_order(self) -> None:
        log = Lifecycle()
        reactive = HookedReactive("model", log)
        active = HookedActive("mic", log, Ping())
        runtime = AgentRuntime(self.bus, self.machine(), reactive=[reactive], active=[active])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_OK)
        self.assertEqual(log.calls, ["start model", "start mic", "run mic", "ping model", "stop mic", "stop model"])
        self.assertEqual(self.transitions()[0], (None, "REST"))

    async def test_a_failing_start_aborts_the_run_and_stops_only_the_started_workers(self) -> None:
        log = Lifecycle()
        first = HookedReactive("first", log)
        broken = HookedReactive("broken", log, fail_start=True)
        never = HookedActive("never", log, Ping())
        runtime = AgentRuntime(self.bus, self.machine(), reactive=[first, broken], active=[never])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_FAILED)
        self.assertEqual(log.calls, ["start first", "start broken", "stop first"])
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "HookedReactive.start")
        self.assertEqual(str(error.error), "broken cannot start")
        self.assertEqual(self.transitions(), [])  # the agent never started

    async def test_a_failing_stop_is_logged_and_the_other_workers_still_stop(self) -> None:
        log = Lifecycle()
        workers = [HookedReactive("a", log), HookedReactive("b", log, fail_stop=True)]
        runtime = AgentRuntime(self.bus, self.machine(), reactive=workers)
        with self.assertLogs("base_agent.runtime", "ERROR") as logged:
            self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_OK)
        self.assertEqual(log.calls, ["start a", "start b", "stop b", "stop a"])
        self.assertIn("b cannot stop", logged.output[0])

    async def test_workers_stop_even_when_an_active_worker_fails(self) -> None:
        log = Lifecycle()
        runtime = AgentRuntime(self.bus, self.machine(), reactive=[HookedReactive("model", log)], active=[Crashing()])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_FAILED)
        self.assertEqual(log.calls, ["start model", "stop model"])


class Hanging(ReactiveWorker):
    """A reaction that never ends on its own; it records its cancellation and its stop()."""

    def __init__(self, log: Lifecycle) -> None:
        self.log = log

    @on(Ping)
    async def _hang(self, msg: Ping, out: Outbox) -> None:
        try:
            await asyncio.sleep(TIMEOUT * 10)
        finally:
            self.log.calls.append("reaction cancelled")

    async def stop(self) -> None:
        self.log.calls.append("stop")


class Listening(ActiveWorker):
    """An active worker that runs until cancelled, like a microphone loop."""

    def __init__(self, log: Lifecycle) -> None:
        self.log = log
        self.running = asyncio.Event()

    async def run(self, out: Outbox) -> None:
        self.running.set()
        try:
            await asyncio.sleep(TIMEOUT * 10)
        finally:
            self.log.calls.append("run cancelled")

    async def stop(self) -> None:
        self.log.calls.append("stop")


class SlowStop(HookedReactive):
    """stop() waits until released, so the test can cancel the run in the middle of it."""

    def __init__(self, name: str, log: Lifecycle) -> None:
        super().__init__(name, log)
        self.stopping = asyncio.Event()

    async def stop(self) -> None:
        self.log.calls.append(f"stopping {self.name}")
        self.stopping.set()
        await asyncio.sleep(TIMEOUT * 10)


class ShutdownTests(BusTestCase):
    async def test_the_work_abandoned_by_the_drain_is_cancelled_before_stop(self) -> None:
        log = Lifecycle()
        runtime = AgentRuntime(
            self.bus, self.machine(), reactive=[Hanging(log)], active=[Producer(Ping())], shutdown_timeout=0.05
        )
        with self.assertLogs("base_agent.runtime", "WARNING"):
            self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_OK)
        self.assertEqual(log.calls, ["reaction cancelled", "stop"])

    async def test_cancelling_the_run_stops_the_active_workers_before_their_stop(self) -> None:
        log = Lifecycle()
        listening = Listening(log)
        task = asyncio.create_task(AgentRuntime(self.bus, self.machine(), active=[listening]).run())
        await asyncio.wait_for(listening.running.wait(), TIMEOUT)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, TIMEOUT)
        self.assertEqual(log.calls, ["run cancelled", "stop"])
        leftovers = {t.get_name() for t in asyncio.all_tasks()} & {"event-bus", "machine-finished", "active-workers"}
        self.assertEqual(leftovers, set())

    async def test_a_cancellation_during_stop_still_stops_the_other_workers(self) -> None:
        log = Lifecycle()
        slow = SlowStop("slow", log)
        task = asyncio.create_task(
            AgentRuntime(self.bus, self.machine(), reactive=[HookedReactive("other", log), slow]).run()
        )
        await asyncio.wait_for(slow.stopping.wait(), TIMEOUT)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await asyncio.wait_for(task, TIMEOUT)
        self.assertEqual(log.calls[-2:], ["stopping slow", "stop other"])


class FinishingBusy(BusyState):
    """A turn whose end also ends the run, with code 42."""

    @on(Done)
    async def _done(self, msg: Done) -> MachineState[Journal]:
        return FinalState(self.machine)


class FinishingRest(RestState):
    @on(Ask)
    async def _ask(self, msg: Ask) -> MachineState[Journal]:
        return FinishingBusy(self.machine, query=msg.query)


class EndlessBusy(BusyState):
    """A turn that orders the next part as soon as one is done, as a reading orders the next
    sentence: it ends only when the run does."""

    def __init__(self, machine: StateMachine[Journal], *, query: str) -> None:
        super().__init__(machine, query=query)
        self.parts = 0

    async def on_enter(self) -> None:
        await self._order_next()

    @on(Done)
    async def _part_done(self, msg: Done) -> None:
        await self._order_next()

    async def _order_next(self) -> None:
        await self.machine.publish(Work(query=f"{self.query} {self.parts}", request_id=self.request_id))
        self.parts += 1


class EndlessRest(RestState):
    @on(Ask)
    async def _ask(self, msg: Ask) -> MachineState[Journal]:
        return EndlessBusy(self.machine, query=msg.query)


class FinishTests(BusTestCase):
    async def test_a_state_ends_the_run_with_its_exit_code(self) -> None:
        forever = Forever()
        machine = StateMachine(self.bus, Journal(), initial=QuittingRest)
        runtime = AgentRuntime(self.bus, machine, active=[forever, Producer(Ask(query="quit"))])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), 42)
        self.assertTrue(forever.cancelled)  # the active workers were stopped
        self.assertEqual(self.transitions()[-1], ("REST", "FINAL"))

    async def test_the_work_in_flight_drains_before_the_run_returns(self) -> None:
        journal = Journal()
        machine = StateMachine(self.bus, journal, initial=QuittingRest)
        worker = EchoWorker()
        runtime = AgentRuntime(self.bus, machine, reactive=[worker], active=[Producer(Ask(query="a")), Forever()])
        task = asyncio.create_task(runtime.run())
        await asyncio.sleep(0.05)
        await self.bus.publish(Ask(query="quit"))
        self.assertEqual(await asyncio.wait_for(task, TIMEOUT), 42)
        self.assertEqual([d.answer for d in self.of(Done)], ["Echo: a"])

    async def test_a_state_that_would_finish_after_the_run_ended_does_not_change_the_exit_code(self) -> None:
        machine = StateMachine(self.bus, Journal(), initial=FinishingRest)
        worker = HeldUntilFinished(machine)  # the turn is still running when the only active worker returns
        runtime = AgentRuntime(self.bus, machine, reactive=[worker], active=[Asking(worker, "a")])
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_OK)
        self.assertEqual(self.transitions()[-1], ("REST", "BUSY"))  # its Done reached no state

    async def test_an_active_worker_failure_ends_the_run_and_the_state_orders_nothing_more(self) -> None:
        machine = StateMachine(self.bus, Journal(), initial=EndlessRest)
        worker = HeldUntilFinished(machine)
        crash = Asking(worker, "chapter", error=RuntimeError("tty is gone"))
        runtime = AgentRuntime(self.bus, machine, reactive=[worker], active=[crash, Forever()], shutdown_timeout=1.0)
        self.assertEqual(await asyncio.wait_for(runtime.run(), TIMEOUT), EXIT_FAILED)
        self.assertEqual(machine.exit_code, EXIT_FAILED)
        self.assertEqual([w.query for w in self.of(Work)], ["chapter 0"])  # no new order after the failure
        self.assertEqual([d.answer for d in self.of(Done)], ["Echo: chapter 0"])  # the work in flight completed
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "Asking.run")


if __name__ == "__main__":
    unittest.main()
