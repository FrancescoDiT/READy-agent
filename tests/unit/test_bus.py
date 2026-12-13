"""Unit tests of the bus layer: messages, EventBus, @on and Outbox."""

import asyncio
import dataclasses
import unittest
from dataclasses import dataclass

from base_agent.bus import (
    AgentCommand,
    BusMessage,
    Command,
    ErrorMessage,
    Event,
    HandlerCancelledError,
    Outbox,
    OutboxClosedError,
    Priority,
    PublishNotAllowedError,
    TurnCommand,
    TurnEvent,
    UiCommand,
    UnroutedCommandError,
    on,
)
from base_agent.bus.handlers import handlers_of, resolve
from tests.support import TIMEOUT, BusTestCase


@dataclass(frozen=True, slots=True)
class Ping(Event):
    n: int = 0


@dataclass(frozen=True, slots=True)
class Order(TurnCommand):
    pass


@dataclass(frozen=True, slots=True)
class Plain(BusMessage):
    pass


@dataclass(frozen=True, slots=True)
class Show(UiCommand):
    text: str = ""


@dataclass(frozen=True, slots=True)
class Request(AgentCommand):
    pass


class MessageTests(unittest.TestCase):
    def test_messages_are_frozen_and_slotted(self) -> None:
        msg = Ping(n=1)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            msg.n = 2  # ty: ignore[invalid-assignment]
        self.assertFalse(hasattr(msg, "__dict__"))

    def test_priorities(self) -> None:
        self.assertEqual(Ping().priority, Priority.NORMAL)
        self.assertEqual(ErrorMessage(source="s", error=RuntimeError()).priority, Priority.HIGH)
        self.assertLess(Priority.HIGH, Priority.NORMAL)

    def test_a_ui_command_is_neither_an_event_nor_a_command(self) -> None:
        self.assertFalse(issubclass(UiCommand, Event | Command))
        self.assertEqual(Show().priority, Priority.NORMAL)

    def test_error_message_is_neither_an_event_nor_a_command(self) -> None:
        err = ErrorMessage(source="s", error=RuntimeError())
        self.assertNotIsInstance(err, Event)
        self.assertNotIsInstance(err, Command)

    def test_turn_messages_require_a_request_id_by_keyword(self) -> None:
        self.assertEqual(Order(request_id="r").request_id, "r")
        with self.assertRaises(TypeError):
            Order()  # ty: ignore[missing-argument]

    def test_timestamps_are_monotonic(self) -> None:
        first, second = Ping(), Ping()
        self.assertLessEqual(first.timestamp, second.timestamp)


class SubscriptionTests(BusTestCase):
    async def test_the_same_handler_twice_is_delivered_once(self) -> None:
        got: list[BusMessage] = []

        async def handler(msg: BusMessage) -> None:
            got.append(msg)

        self.bus.subscribe(Ping, handler)
        self.bus.subscribe(Ping, handler)
        self.bus.subscribe(Event, handler)  # parent of Ping: still one delivery
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(got), 1)

    async def test_subscribe_validates_its_arguments(self) -> None:
        def sync_handler(msg: BusMessage) -> None:
            pass

        with self.assertRaises(TypeError):
            self.bus.subscribe(Ping, sync_handler)  # ty: ignore[invalid-argument-type]
        with self.assertRaises(TypeError):
            self.bus.subscribe(int, self._record)  # ty: ignore[invalid-argument-type]

    async def test_unsubscribe_stops_deliveries(self) -> None:
        got: list[BusMessage] = []

        async def handler(msg: BusMessage) -> None:
            got.append(msg)

        self.bus.subscribe(Ping, handler)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.bus.unsubscribe(Ping, handler)
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(got), 1)

    async def test_routes_are_recomputed_after_a_late_subscribe(self) -> None:
        late: list[BusMessage] = []

        async def handler(msg: BusMessage) -> None:
            late.append(msg)

        self.run_bus()
        await self.bus.publish(Ping())  # caches the route of Ping
        await self.settle()
        self.bus.subscribe(Event, handler)
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(late), 1)

    async def test_route_cache_is_bounded_by_message_types_not_traffic(self) -> None:
        self.run_bus()
        for n in range(50):
            await self.bus.publish(Ping(n=n))
        await self.settle()
        self.assertEqual(set(self.bus._routes), {Ping})  # white-box: memory stays bounded


class RoutingTests(BusTestCase):
    async def test_a_subscriber_of_a_base_receives_its_subclasses(self) -> None:
        got: dict[str, list[str]] = {"bus": [], "event": [], "command": [], "exact": []}

        def make(key: str):
            async def handler(msg: BusMessage) -> None:
                got[key].append(type(msg).__name__)

            return handler

        self.bus.subscribe(BusMessage, make("bus"))
        self.bus.subscribe(Event, make("event"))
        self.bus.subscribe(Command, make("command"))
        self.bus.subscribe(Ping, make("exact"))
        self.bus.subscribe(Order, make("exact"))
        self.run_bus()
        await self.bus.publish(Ping())
        await self.bus.publish(Order(request_id="r"))
        await self.settle()
        self.assertEqual(got["bus"], ["Ping", "Order"])
        self.assertEqual(got["event"], ["Ping"])
        self.assertEqual(got["command"], ["Order"])
        self.assertEqual(got["exact"], ["Ping", "Order"])

    async def test_higher_priority_leaves_the_queue_first_fifo_inside_a_priority(self) -> None:
        # queued before the dispatcher starts, so the order is decided by the queue alone
        self.bus.publish_nowait(Ping(n=1))
        await self.bus.publish(Ping(n=2))
        self.bus.publish_nowait(ErrorMessage(source="t", error=RuntimeError("x")))
        self.bus.publish_nowait(Ping(n=3, priority=5))
        self.run_bus()
        await self.settle()
        order = [m.n if isinstance(m, Ping) else "error" for m in self.seen]
        self.assertEqual(order, ["error", 3, 1, 2])

    async def test_join_waits_for_what_handlers_publish(self) -> None:
        async def relay(msg: Ping) -> None:
            if msg.n < 3:
                await asyncio.sleep(0.01)
                await self.bus.publish(Ping(n=msg.n + 1))

        self.bus.subscribe(Ping, relay)
        self.run_bus()
        await self.bus.publish(Ping(n=0))
        await self.settle()
        self.assertEqual([m.n for m in self.of(Ping)], [0, 1, 2, 3])

    async def test_run_twice_is_refused(self) -> None:
        self.run_bus()
        await asyncio.sleep(0)
        with self.assertRaises(RuntimeError):
            await self.bus.run()


class FailureTests(BusTestCase):
    async def test_a_failing_observer_becomes_an_error_message_without_turn(self) -> None:
        async def boom(msg: BusMessage) -> None:
            raise ValueError("boom")

        self.bus.subscribe(Ping, boom)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()  # join also waits for the ErrorMessage
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, ValueError)
        self.assertIs(error.trigger, Ping)
        self.assertIn("boom", error.source)
        self.assertIsNone(error.request_id)

    async def test_a_failing_executor_of_a_turn_command_ends_that_turn(self) -> None:
        async def boom(msg: Order) -> None:
            raise ValueError("boom")

        self.bus.subscribe(Order, boom)
        self.run_bus()
        await self.bus.publish(Order(request_id="r1"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertEqual(error.request_id, "r1")

    async def test_a_failing_observer_of_a_turn_command_does_not_end_the_turn(self) -> None:
        # the logger observes every message: its failure on a command must not abort the turn
        async def executor(msg: Order) -> None:
            pass

        async def broken_observer(msg: BusMessage) -> None:
            if isinstance(msg, Order):
                raise UnicodeEncodeError("ascii", "x", 0, 1, "terminal")

        self.bus.subscribe(Order, executor)
        self.bus.subscribe(BusMessage, broken_observer)
        self.run_bus()
        await self.bus.publish(Order(request_id="r1"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsNone(error.request_id)

    async def test_a_command_nobody_executes_is_reported(self) -> None:
        self.run_bus()
        await self.bus.publish(Order(request_id="r1"))  # only the recorder observes it
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, UnroutedCommandError)
        self.assertEqual(error.request_id, "r1")  # the turn waiting for it ends instead of hanging

    async def test_an_agent_command_nobody_executes_is_reported_without_turn(self) -> None:
        self.run_bus()
        await self.bus.publish(Request())
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, UnroutedCommandError)
        self.assertIsNone(error.request_id)

    async def test_other_handlers_still_run_when_one_fails(self) -> None:
        got: list[BusMessage] = []

        async def boom(msg: BusMessage) -> None:
            raise ValueError("boom")

        async def fine(msg: BusMessage) -> None:
            got.append(msg)

        self.bus.subscribe(Ping, boom)
        self.bus.subscribe(Ping, fine)
        self.run_bus()
        await self.bus.publish(Ping())
        await self.settle()
        self.assertEqual(len(got), 1)

    async def test_a_failing_error_handler_is_logged_not_republished(self) -> None:
        calls = 0

        async def bad_error_handler(msg: ErrorMessage) -> None:
            nonlocal calls
            calls += 1
            raise RuntimeError("logger is broken")

        self.bus.subscribe(ErrorMessage, bad_error_handler)
        self.run_bus()
        with self.assertLogs("base_agent.bus.event_bus", "ERROR") as logs:
            self.bus.publish_nowait(ErrorMessage(source="t", error=RuntimeError("x")))
            await self.settle()
        self.assertEqual(calls, 1)
        self.assertIn("logger is broken", logs.output[0])
        self.assertEqual(len(self.of(ErrorMessage)), 1)  # no loop

    async def test_a_handler_cancelled_on_its_own_is_reported(self) -> None:
        async def gives_up(msg: Order) -> None:
            raise asyncio.CancelledError

        self.bus.subscribe(Order, gives_up)
        self.run_bus()
        await self.bus.publish(Order(request_id="r1"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertIsInstance(error.error, HandlerCancelledError)
        self.assertEqual(error.request_id, "r1")

    async def test_stopping_the_bus_cancels_handlers_in_flight_without_errors(self) -> None:
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def slow(msg: Ping) -> None:
            started.set()
            try:
                await asyncio.sleep(TIMEOUT)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        self.bus.subscribe(Ping, slow)
        self.run_bus()
        await self.bus.publish(Ping())
        await asyncio.wait_for(started.wait(), TIMEOUT)
        assert self._bus_task is not None
        self._bus_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await self._bus_task
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.of(ErrorMessage), [])
        await asyncio.wait_for(self.bus.join(), TIMEOUT)  # the cancelled dispatch was marked done


class UiCommandTests(BusTestCase):
    async def test_a_ui_command_nobody_shows_is_not_an_error(self) -> None:
        self.run_bus()
        await self.bus.publish(Show(text="hi"))
        await self.settle()
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_every_view_receives_it_and_a_failing_view_ends_no_turn(self) -> None:
        shown: list[str] = []

        async def view(msg: Show) -> None:
            shown.append(msg.text)

        async def broken_view(msg: UiCommand) -> None:
            raise RuntimeError("panel gone")

        self.bus.subscribe(Show, view)
        self.bus.subscribe(UiCommand, broken_view)
        self.run_bus()
        await self.bus.publish(Show(text="hi"))
        await self.settle()
        self.assertEqual(shown, ["hi"])
        (error,) = self.of(ErrorMessage)
        self.assertEqual(str(error.error), "panel gone")
        self.assertIsNone(error.request_id)


class HandlersTests(unittest.TestCase):
    def test_on_marks_async_methods_and_handlers_of_collects_them_along_the_mro(self) -> None:
        class Base:
            @on(Ping)
            async def ping(self, msg: Ping) -> None: ...

            @on(Order, Request)
            async def order(self, msg: Command) -> None: ...

        class Child(Base):
            @on(Ping)  # replaces the base handler of Ping
            async def ping_again(self, msg: Ping) -> None: ...

        self.assertEqual(handlers_of(Base), {Ping: "ping", Order: "order", Request: "order"})
        self.assertEqual(handlers_of(Child), {Ping: "ping_again", Order: "order", Request: "order"})

    def test_on_rejects_sync_functions_and_non_messages(self) -> None:
        with self.assertRaises(TypeError):
            on(Ping)(lambda self, msg: None)
        with self.assertRaises(TypeError):
            on(int)  # ty: ignore[invalid-argument-type]
        with self.assertRaises(TypeError):
            on()

    def test_two_handlers_for_one_type_in_one_class_are_refused(self) -> None:
        class Twice:
            @on(Ping)
            async def a(self, msg: Ping) -> None: ...

            @on(Ping)
            async def b(self, msg: Ping) -> None: ...

        with self.assertRaises(TypeError):
            handlers_of(Twice)

    def test_resolve_picks_the_closest_class(self) -> None:
        table: dict[type[BusMessage], str] = {BusMessage: "any", Event: "event", Ping: "ping"}
        self.assertEqual(resolve(table, Ping), "ping")
        self.assertEqual(resolve(table, TurnEvent), "event")
        self.assertEqual(resolve(table, Plain), "any")
        self.assertIsNone(resolve({Ping: "ping"}, Plain))


class OutboxTests(BusTestCase):
    async def test_publishes_allowed_kinds_until_closed(self) -> None:
        out = Outbox(self.bus, allowed=(Event,), owner="tester")
        self.run_bus()
        await out.publish(Ping())
        with self.assertRaises(PublishNotAllowedError):
            await out.publish(Order(request_id="r"))
        out.close()
        self.assertTrue(out.closed)
        with self.assertRaisesRegex(OutboxClosedError, "tester"):
            await out.publish(Ping())
        await self.settle()
        self.assertEqual(len(self.of(Ping)), 1)
        self.assertEqual(self.of(Order), [])


if __name__ == "__main__":
    unittest.main()
