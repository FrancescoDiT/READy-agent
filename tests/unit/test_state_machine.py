"""Unit tests of the StateMachine, with the probe agent of tests.support (REST <-> BUSY)."""

import asyncio
import unittest
from dataclasses import dataclass
from uuid import uuid4

from base_agent.agent import CommandNotAllowedError, MachineState, StateMachine, TurnTimeoutError
from base_agent.agent.state_machine import _TurnDeadline  # the machine's own deadline report
from base_agent.bus import AgentCommand, ErrorMessage, Outbox, on
from base_agent.runtime import attach
from base_agent.workers import ReactiveWorker
from tests.support import (
    Ask,
    BusTestCase,
    BusyState,
    Done,
    EchoWorker,
    Journal,
    RestState,
    Started,
    Work,
    until,
)


@dataclass(frozen=True, slots=True)
class Shutdown(AgentCommand):
    """An AgentCommand that no state of the probe agent accepts."""


@dataclass(frozen=True, slots=True)
class Tick(AgentCommand):
    pass


class FullJournal(Journal):
    def record(self, answer: str) -> None:
        raise RuntimeError("journal is full")


class AgentTestCase(BusTestCase):
    """A running bus with an EchoWorker attached; agents are created by each test."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.worker = EchoWorker()
        attach(self.bus, self.worker)
        self.run_bus()

    async def ask(self, query: str) -> None:
        await self.bus.publish(Ask(query=query))
        await self.settle()

    async def ask_and_hold(self, query: str) -> str:
        """Start a turn and hold the worker's reply: returns the turn's request_id."""
        self.worker.gate.clear()
        await self.bus.publish(Ask(query=query))
        await until(lambda: self.worker.calls)
        return self.worker.calls[-1].request_id

    async def release(self) -> None:
        self.worker.gate.set()
        await self.settle()

    async def quiet(self) -> None:
        """Let the bus process what is queued while a reply is held (join() would wait for it)."""
        await asyncio.sleep(0.05)


class ProbeAgentTestCase(AgentTestCase):
    """The probe agent, started."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.journal = Journal()
        self.agent = self.machine(self.journal)
        await self.agent.start()


class TurnTests(ProbeAgentTestCase):
    async def test_a_turn_goes_rest_busy_rest(self) -> None:
        await self.ask("q")
        self.assertEqual(self.transitions(), [(None, "REST"), ("REST", "BUSY"), ("BUSY", "REST")])
        self.assertEqual(self.agent.state_name, "REST")
        self.assertEqual(self.of(ErrorMessage), [])
        self.assertEqual(self.journal.answers, ["Echo: q"])

    async def test_the_transition_precedes_what_the_new_state_publishes(self) -> None:
        await self.ask("q")
        order = [type(m).__name__ for m in self.seen]
        into_busy = order.index("StateTransition", 1)
        self.assertLess(into_busy, order.index("Started"))
        self.assertLess(order.index("Started"), order.index("Work"))

    async def test_every_message_of_a_turn_shares_one_request_id(self) -> None:
        await self.ask("q")
        (started,) = self.of(Started)
        (work,) = self.of(Work)
        (done,) = self.of(Done)
        self.assertEqual(work.request_id, started.request_id)
        self.assertEqual(done.request_id, started.request_id)

    async def test_sequential_turns_get_fresh_request_ids(self) -> None:
        for q in ("a", "b", "c"):
            await self.ask(q)
        done = self.of(Done)
        self.assertEqual([d.answer for d in done], ["Echo: a", "Echo: b", "Echo: c"])
        self.assertEqual(len({d.request_id for d in done}), 3)

    async def test_start_is_idempotent(self) -> None:
        await self.agent.start()
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "REST")])


class StartTests(AgentTestCase):
    async def test_a_failure_report_before_start_does_not_start_the_agent(self) -> None:
        agent = self.machine()
        await self.bus.publish(ErrorMessage(source="Worker.start", error=RuntimeError("no device")))
        await self.settle()
        self.assertEqual(self.transitions(), [])
        await agent.start()
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "REST")])

    async def test_a_message_before_start_enters_the_initial_state_once(self) -> None:
        agent = self.machine()
        await self.ask("early")  # reaches the machine before start()
        await agent.start()
        await self.settle()
        self.assertEqual(self.transitions(), [(None, "REST"), ("REST", "BUSY"), ("BUSY", "REST")])
        self.assertEqual([d.answer for d in self.of(Done)], ["Echo: early"])


class GatingTests(ProbeAgentTestCase):
    async def test_a_query_while_busy_is_rejected_without_ending_the_turn(self) -> None:
        await self.ask_and_hold("first")
        await self.bus.publish(Ask(query="second"))
        await until(lambda: self.of(ErrorMessage))
        self.assertEqual(self.agent.state_name, "BUSY")
        await self.release()
        (rejected,) = self.of(ErrorMessage)
        self.assertIsInstance(rejected.error, CommandNotAllowedError)
        self.assertEqual(str(rejected.error), "Ask is not allowed in state BUSY")
        self.assertIs(rejected.trigger, Ask)
        self.assertIsNone(rejected.request_id)  # it does not belong to the running turn
        self.assertEqual(self.journal.answers, ["Echo: first"])
        self.assertEqual(self.agent.state_name, "REST")

    async def test_an_agent_command_without_a_handler_is_rejected(self) -> None:
        await self.bus.publish(Shutdown())
        await self.settle()
        (rejected,) = self.of(ErrorMessage)
        self.assertIsInstance(rejected.error, CommandNotAllowedError)
        self.assertIs(rejected.trigger, Shutdown)
        self.assertEqual(self.agent.state_name, "REST")

    async def test_a_stale_reply_does_not_close_the_current_turn(self) -> None:
        request_id = await self.ask_and_hold("q")
        await self.bus.publish(Done(answer="late", request_id="stale"))
        await self.quiet()
        self.assertEqual(self.agent.state_name, "BUSY")
        await self.release()
        self.assertEqual(self.agent.state_name, "REST")
        self.assertEqual(self.journal.answers, ["Echo: q"])
        self.assertEqual(self.of(Done)[-1].request_id, request_id)

    async def test_errors_of_other_turns_do_not_close_the_turn(self) -> None:
        await self.ask_and_hold("q")
        await self.bus.publish(ErrorMessage(source="x", error=RuntimeError("other turn"), request_id="not-ours"))
        await self.bus.publish(ErrorMessage(source="y", error=RuntimeError("no turn")))
        await self.quiet()
        self.assertEqual(self.agent.state_name, "BUSY")
        await self.release()
        self.assertEqual(self.journal.answers, ["Echo: q"])

    async def test_an_observer_failure_does_not_end_the_turn(self) -> None:
        async def broken_observer(msg: Started) -> None:
            raise RuntimeError("observer down")

        self.bus.subscribe(Started, broken_observer)
        await self.ask_and_hold("q")
        await until(lambda: self.of(ErrorMessage))
        self.assertIsNone(self.of(ErrorMessage)[0].request_id)
        self.assertEqual(self.agent.state_name, "BUSY")
        await self.release()
        self.assertEqual(self.journal.answers, ["Echo: q"])

    async def test_a_handler_that_raises_outside_a_turn_rejects_the_request(self) -> None:
        await self.ask("   ")
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ValueError)
        self.assertIsNone(error.request_id)
        self.assertEqual(self.agent.state_name, "REST")
        self.assertEqual(self.worker.calls, [])


class FailureTests(ProbeAgentTestCase):
    async def test_a_worker_failure_ends_the_turn_and_the_agent_stays_usable(self) -> None:
        await self.ask("fail")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "worker down")
        self.assertEqual(error.request_id, self.worker.calls[0].request_id)
        self.assertEqual(self.agent.state_name, "REST")
        self.assertEqual(self.journal.answers, [])
        await self.ask("next")
        self.assertEqual(self.journal.answers, ["Echo: next"])


class StateFailureTests(AgentTestCase):
    async def test_a_failure_inside_a_turn_state_is_reported_once_by_the_machine(self) -> None:
        agent = self.machine(FullJournal())
        await agent.start()
        await self.ask("q")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "journal is full")
        self.assertEqual(error.source, "StateMachine BUSY")
        self.assertIs(error.trigger, Done)
        self.assertEqual(error.request_id, self.worker.calls[0].request_id)
        self.assertEqual(agent.state_name, "REST")
        self.assertEqual(self.transitions()[-1], ("BUSY", "REST"))

    async def test_a_failing_handler_of_a_turn_state_lets_the_state_decide(self) -> None:
        class Recovered(MachineState[Journal]):
            name = "RECOVERED"

        class Faulty(BusyState):
            @on(Done)
            async def _done(self, msg: Done) -> MachineState[Journal]:
                raise RuntimeError("bug in the handler")

            @on(ErrorMessage)
            async def _failed(self, msg: ErrorMessage) -> MachineState[Journal]:
                self.context.record(f"recovered from {msg.error}")
                return Recovered(self.machine)

        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return Faulty(self.machine, query=msg.query)

        journal = Journal()
        agent = StateMachine(self.bus, journal, initial=Entry)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "RECOVERED")
        self.assertEqual(journal.answers, ["recovered from bug in the handler"])
        (error,) = self.of(ErrorMessage)
        self.assertEqual((error.source, error.trigger), ("StateMachine BUSY", Done))

    async def test_a_failing_error_handler_falls_back_to_the_initial_state(self) -> None:
        class Hopeless(BusyState):
            @on(Done)
            async def _done(self, msg: Done) -> MachineState[Journal]:
                raise RuntimeError("first")

            @on(ErrorMessage)
            async def _failed(self, msg: ErrorMessage) -> MachineState[Journal]:
                raise RuntimeError("second")

        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return Hopeless(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "REST")
        self.assertEqual([str(m.error) for m in self.of(ErrorMessage)], ["first", "second"])
        self.assertEqual(self.transitions()[-1], ("BUSY", "REST"))

    async def test_a_failing_on_enter_of_a_turn_state_reaches_its_error_handler(self) -> None:
        class Recovered(MachineState[Journal]):
            name = "RECOVERED"

        class Unready(BusyState):
            async def on_enter(self) -> None:
                raise RuntimeError("cannot enter")

            @on(ErrorMessage)
            async def _failed(self, msg: ErrorMessage) -> MachineState[Journal]:
                return Recovered(self.machine)

        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return Unready(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "RECOVERED")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "StateMachine REST -> BUSY")
        self.assertEqual(self.worker.calls, [])

    async def test_a_failing_on_enter_falls_back_to_the_initial_state(self) -> None:
        class Broken(MachineState[Journal]):
            name = "BROKEN"

            async def on_enter(self) -> None:
                raise RuntimeError("cannot enter")

        class Door(MachineState[Journal]):
            name = "DOOR"

            @on(Ask)
            async def _open(self, msg: Ask) -> MachineState[Journal]:
                return Broken(self.machine)

        agent = StateMachine(self.bus, Journal(), initial=Door)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "DOOR")
        self.assertEqual(self.transitions(), [(None, "DOOR"), ("DOOR", "BROKEN"), ("BROKEN", "DOOR")])
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "StateMachine DOOR -> BROKEN")
        self.assertEqual(str(error.error), "cannot enter")

    async def test_a_failing_on_exit_falls_back_without_getting_stuck(self) -> None:
        class Sticky(BusyState):
            async def on_exit(self) -> None:
                raise RuntimeError("cannot leave")

        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return Sticky(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.ask("q")
        self.assertEqual(agent.state_name, "REST")
        self.assertEqual(self.transitions()[-1], ("BUSY", "REST"))
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.source, "StateMachine BUSY -> REST")
        self.assertEqual(error.request_id, self.worker.calls[0].request_id)
        await self.ask("again")  # the fresh initial state accepts new queries
        self.assertEqual(len(self.worker.calls), 2)

    async def test_a_failure_in_a_state_without_a_turn_is_reported_by_the_bus(self) -> None:
        class Fragile(MachineState[Journal]):
            name = "FRAGILE"

            @on(Ask)
            async def _ask(self, msg: Ask) -> None:
                raise RuntimeError("idle failure")

        agent = StateMachine(self.bus, Journal(), initial=Fragile)
        await agent.start()
        await self.ask("q")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "idle failure")
        self.assertIs(error.trigger, Ask)
        self.assertIsNone(error.request_id)
        self.assertEqual(agent.state_name, "FRAGILE")

    async def test_a_turn_state_without_an_error_handler_falls_back_on_a_failure(self) -> None:
        class Careless(MachineState[Journal]):
            """Owns a turn but says nothing about failures."""

            name = "CARELESS"

            def __init__(self, machine: StateMachine[Journal], *, query: str) -> None:
                super().__init__(machine)
                self._request_id = str(uuid4())
                self._query = query

            @property
            def request_id(self) -> str:
                return self._request_id

            async def on_enter(self) -> None:
                await self.machine.publish(Work(query=self._query, request_id=self._request_id))

        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return Careless(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.ask("fail")
        self.assertEqual(agent.state_name, "REST")
        self.assertEqual(self.transitions()[-1], ("CARELESS", "REST"))
        self.assertEqual(len(self.of(ErrorMessage)), 1)  # the worker's failure, not reported twice


class ContextTests(AgentTestCase):
    async def test_every_state_reads_the_one_context_of_the_machine(self) -> None:
        journal = Journal()
        agent = self.machine(journal)
        self.assertIs(agent.context, journal)
        self.assertIs(RestState(agent).context, journal)
        self.assertIs(BusyState(agent, query="q").context, journal)

    async def test_the_context_survives_a_fall_back(self) -> None:
        journal = Journal()
        agent = self.machine(journal)
        await agent.start()
        await self.ask("first")
        await self.ask("fail")  # the turn fails: the machine goes back to a fresh REST
        await self.ask("second")
        self.assertIs(agent.context, journal)
        self.assertEqual(journal.answers, ["Echo: first", "Echo: second"])


class SlowState(BusyState):
    """A turn with its own, shorter timeout than the machine's default."""

    timeout = 0.05


class PatientState(BusyState):
    """A turn that keeps itself alive: every Tick re-arms its timer."""

    timeout = 0.1

    @on(Tick)
    async def _tick(self, msg: Tick) -> None:
        self.machine.rearm()


class TurnTimeoutTests(AgentTestCase):
    async def test_a_turn_that_outlives_the_timeout_is_ended(self) -> None:
        journal = Journal()
        agent = self.machine(journal, turn_timeout=0.05)
        await agent.start()
        await self.ask_and_hold("q")
        await until(lambda: agent.state_name == "REST")
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, TurnTimeoutError)
        self.assertEqual(str(error.error), "the turn did not finish within 0.05s")
        self.assertEqual(error.request_id, self.worker.calls[0].request_id)
        await self.release()  # the late reply is ignored
        self.assertEqual(journal.answers, [])
        self.assertEqual(agent.state_name, "REST")

    async def test_the_deadline_is_cancelled_when_the_turn_ends_in_time(self) -> None:
        agent = self.machine(turn_timeout=0.1)
        await agent.start()
        await self.ask("q")
        await asyncio.sleep(0.2)
        await self.settle()
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_a_state_timeout_overrides_the_machine_default(self) -> None:
        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return SlowState(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry, turn_timeout=60)
        await agent.start()
        await self.ask_and_hold("q")
        await until(lambda: agent.state_name == "REST")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "the turn did not finish within 0.05s")

    async def test_a_state_timeout_applies_without_a_machine_default(self) -> None:
        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return SlowState(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.ask_and_hold("q")
        await until(lambda: agent.state_name == "REST")
        self.assertIsInstance(self.of(ErrorMessage)[0].error, TurnTimeoutError)

    async def test_rearm_keeps_a_turn_alive_while_it_makes_progress(self) -> None:
        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return PatientState(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.ask_and_hold("q")
        for _ in range(5):  # 0.25 s in all, more than twice the timeout
            await asyncio.sleep(0.05)
            await self.bus.publish(Tick())
        await self.quiet()
        self.assertEqual(agent.state_name, "BUSY")
        self.assertEqual(self.of(ErrorMessage), [])
        await until(lambda: agent.state_name == "REST")  # no more ticks: it times out
        self.assertIsInstance(self.of(ErrorMessage)[0].error, TurnTimeoutError)
        await self.release()

    async def test_a_timeout_error_that_is_not_the_live_deadline_is_dropped(self) -> None:
        class LongState(PatientState):
            timeout = 60.0  # the live deadline must not fire while the test runs, however slow

        class Entry(RestState):
            @on(Ask)
            async def _ask(self, msg: Ask) -> MachineState[Journal]:
                return LongState(self.machine, query=msg.query)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        request_id = await self.ask_and_hold("q")
        # e.g. a deadline that fired, then was superseded by a re-arm before it was handled
        stale = _TurnDeadline(source="StateMachine BUSY", error=TurnTimeoutError("stale"), request_id=request_id)
        await self.bus.publish(stale)
        await self.quiet()
        self.assertEqual(agent.state_name, "BUSY")
        await self.release()
        self.assertEqual(agent.state_name, "REST")

    def test_the_turn_timeout_must_be_positive_and_finite(self) -> None:
        for bad in (0, -1, float("nan"), float("inf")):
            with self.subTest(bad), self.assertRaises(ValueError):
                self.machine(turn_timeout=bad)


class TimingOutWorker(ReactiveWorker):
    """Fails every Work with the machine's own exception type."""

    @on(Work)
    async def _reply(self, msg: Work, out: Outbox) -> None:
        raise TurnTimeoutError("the worker's own deadline")


class WorkerTimeoutTests(BusTestCase):
    async def test_a_worker_failing_with_a_turn_timeout_error_ends_the_turn(self) -> None:
        attach(self.bus, TimingOutWorker())
        self.run_bus()
        agent = self.machine()
        await agent.start()
        await self.bus.publish(Ask(query="q"))
        await self.settle()
        self.assertEqual(agent.state_name, "REST")
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "the worker's own deadline")


class FinishTests(AgentTestCase):
    async def test_finish_records_the_first_exit_code_only(self) -> None:
        agent = self.machine()
        self.assertIsNone(agent.exit_code)
        agent.finish(3)
        agent.finish(0)
        self.assertEqual(agent.exit_code, 3)
        self.assertEqual(await asyncio.wait_for(agent.wait_finished(), 1), 3)

    async def test_a_state_can_finish_the_run(self) -> None:
        class Final(MachineState[Journal]):
            name = "FINAL"

            async def on_enter(self) -> None:
                self.machine.finish(7)

        class Entry(RestState):
            @on(Shutdown)
            async def _quit(self, msg: Shutdown) -> MachineState[Journal]:
                return Final(self.machine)

        agent = StateMachine(self.bus, Journal(), initial=Entry)
        await agent.start()
        await self.bus.publish(Shutdown())
        self.assertEqual(await asyncio.wait_for(agent.wait_finished(), 1), 7)
        self.assertEqual(agent.state_name, "FINAL")

    async def test_a_finished_machine_handles_no_message_and_its_turn_has_no_deadline(self) -> None:
        agent = self.machine(turn_timeout=0.05)
        await agent.start()
        request_id = await self.ask_and_hold("q")
        agent.finish(0)
        await self.bus.publish(Ask(query="again"))  # not allowed in BUSY, yet not rejected either
        await self.release()  # the Done of the work in flight reaches no handler
        failure = ErrorMessage(source="EchoWorker._reply", error=RuntimeError("late"), request_id=request_id)
        await self.bus.publish(failure)  # the turn's own failure: no handler, and no fall-back
        await asyncio.sleep(0.1)  # past the turn's timeout
        await self.settle()
        self.assertEqual(agent.state_name, "BUSY")
        self.assertEqual(self.transitions(), [(None, "REST"), ("REST", "BUSY")])
        self.assertEqual(len(self.worker.calls), 1)
        self.assertEqual(self.of(ErrorMessage), [failure])  # no rejection, no timeout


class StateDeclarationTests(unittest.TestCase):
    def test_the_handlers_of_the_probe_states(self) -> None:
        self.assertEqual(set(RestState._handlers), {Ask})
        self.assertEqual(set(BusyState._handlers), {Done, ErrorMessage})

    def test_a_subclass_inherits_handlers_and_can_add_some(self) -> None:
        class Polite(RestState):
            @on(Shutdown)
            async def _bye(self, msg: Shutdown) -> None:
                return None

        self.assertEqual(set(Polite._handlers), {Ask, Shutdown})
        self.assertEqual(set(RestState._handlers), {Ask})  # the base is untouched

    def test_two_handlers_for_one_type_in_one_state_are_refused(self) -> None:
        with self.assertRaisesRegex(TypeError, "handles Ask twice"):

            class Confused(MachineState[Journal]):
                name = "CONFUSED"

                @on(Ask)
                async def _a(self, msg: Ask) -> None:
                    return None

                @on(Ask)
                async def _b(self, msg: Ask) -> None:
                    return None

    def test_a_state_timeout_must_be_positive_and_finite(self) -> None:
        for bad in (0, -1.0, float("nan"), float("inf")):
            with self.subTest(bad), self.assertRaisesRegex(TypeError, "timeout"):

                class Bad(BusyState):
                    timeout = bad


if __name__ == "__main__":
    unittest.main()
