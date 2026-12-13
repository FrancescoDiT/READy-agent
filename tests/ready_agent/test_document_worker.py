"""DocumentWorker on a real bus: ConvertDocCmd in, IngestProgress and MarkdownReady (or an ErrorMessage) out."""

import asyncio
import tempfile
import threading
from collections.abc import Iterable
from pathlib import Path
from unittest import mock

from base_agent.agent.messages import StateTransition
from base_agent.bus.bus_message import ErrorMessage
from base_agent.runtime import attach
from ready_agent.fsm.ingesting import IngestingState
from ready_agent.messages import ConvertDocCmd, IngestProgress, MarkdownReady
from ready_agent.text.book import Book, Document, SentenceKind
from ready_agent.text.convert import ConversionError, DocumentConverter
from ready_agent.text.speech import BookAbandoned, build_book
from ready_agent.workers.react.documents import INGESTING, DocumentWorker
from tests.support import TIMEOUT, BusTestCase, until


class ThreadRecordingConverter(DocumentConverter):
    """The real converter, noting the thread of every conversion. A file named "slow..." converts
    only when its conversion is stopped, and then fails as a stopped conversion does."""

    def __init__(self) -> None:
        super().__init__(max_file_mb=1)
        self.threads: list[int] = []
        self.cancels: list[threading.Event | None] = []  # of every conversion
        self.stops: list[threading.Event] = []  # of the slow conversions
        self.slow_ended = threading.Event()
        self.held = threading.Event()  # a file named "held..." converts once this is set
        self.holding = threading.Event()
        self.closed = False

    def convert(self, path: Path, *, doc_id: str, cancelled: threading.Event | None = None) -> Document:
        self.threads.append(threading.get_ident())
        self.cancels.append(cancelled)
        if path.name.startswith("held"):  # like a .md file: it does not watch `cancelled`
            self.holding.set()
            self.held.wait(TIMEOUT)
        if path.name.startswith("slow") and cancelled is not None:
            self.stops.append(cancelled)
            stopped = cancelled.wait(TIMEOUT)
            self.slow_ended.set()
            if stopped:
                raise ConversionError(f"The conversion of {path.name} was stopped.")
        return super().convert(path, doc_id=doc_id, cancelled=cancelled)

    def close(self) -> None:
        self.closed = True
        super().close()


class HeldBuilder:
    """build_book, but a book whose first document reads "Old." is built only once its order is
    stopped, and is then abandoned as the real one is at its next block."""

    def __init__(self) -> None:
        self.building = threading.Event()
        self.stops: list[threading.Event] = []

    def __call__(self, documents: Iterable[Document], *, cancelled: threading.Event | None = None) -> Book:
        documents = list(documents)
        if cancelled is not None and documents[0].markdown == "Old.":
            self.stops.append(cancelled)
            self.building.set()
            if cancelled.wait(TIMEOUT):
                raise BookAbandoned("the book is no longer wanted")
        return build_book(documents, cancelled=cancelled)


class DocumentWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.converter = ThreadRecordingConverter()
        self.worker = DocumentWorker(self.converter)
        attach(self.bus, self.worker)
        self.run_bus()

    def write(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    async def test_the_files_become_one_book_in_submission_order(self) -> None:
        files = (self.write("notes.md", "# Notes\n\nFirst. Second."), self.write("todo.txt", "- Buy milk."))
        await self.bus.publish(ConvertDocCmd(files=files, request_id="r1"))
        await self.settle()
        self.assertEqual(
            [m.message for m in self.of(IngestProgress)], ["Converting notes.md (1/2)", "Converting todo.txt (2/2)"]
        )
        (ready,) = self.of(MarkdownReady)
        self.assertEqual(ready.request_id, "r1")
        self.assertEqual([(d.doc_id, d.title) for d in ready.book.documents], [("doc1", "Notes"), ("doc2", "todo")])
        self.assertEqual(
            [(s.text, s.doc_id, s.kind) for s in ready.book.sentences],
            [
                ("Notes", "doc1", SentenceKind.HEADING),
                ("First.", "doc1", SentenceKind.PROSE),
                ("Second.", "doc1", SentenceKind.PROSE),
                ("Buy milk.", "doc2", SentenceKind.LIST_ITEM),
            ],
        )
        self.assertNotIn(threading.get_ident(), self.converter.threads)  # never on the event loop
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_the_worker_leaves_the_story_of_the_run_to_the_run_log(self) -> None:
        with self.assertNoLogs("ready_agent.workers.react.documents", level="INFO"):  # RunLogWorker logs the book
            await self.bus.publish(ConvertDocCmd(files=(self.write("notes.md", "One."),), request_id="r1"))
            await self.settle()
        self.assertEqual(len(self.of(MarkdownReady)), 1)

    async def test_a_file_that_fails_ends_the_turn_with_its_request_id(self) -> None:
        files = (self.write("ok.md", "Fine."), self.dir / "gone.pdf")
        await self.bus.publish(ConvertDocCmd(files=files, request_id="r2"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertEqual((error.request_id, error.trigger), ("r2", ConvertDocCmd))
        self.assertIsInstance(error.error, ConversionError)
        self.assertEqual(str(error.error), "gone.pdf was not found: check the path.")
        self.assertEqual(self.of(MarkdownReady), [])

    async def test_a_newer_order_stops_the_conversion_in_flight(self) -> None:
        # the machine sends a new order only after leaving the turn of the previous one (a Stop)
        await self.bus.publish(ConvertDocCmd(files=(self.write("slow.md", "Old."),), request_id="r1"))
        await until(lambda: self.converter.stops)
        await self.bus.publish(ConvertDocCmd(files=(self.write("new.md", "New."),), request_id="r2"))
        await self.settle()
        self.assertTrue(self.converter.slow_ended.is_set())
        self.assertEqual(self.of(ErrorMessage), [])  # nobody waits for the stopped conversion's failure
        (ready,) = self.of(MarkdownReady)
        self.assertEqual((ready.request_id, ready.book.sentences[0].text), ("r2", "New."))

    def test_the_state_whose_turn_the_orders_belong_to_is_the_machines(self) -> None:
        self.assertEqual(INGESTING, IngestingState.name)

    async def leave(self, from_state: str = INGESTING, to_state: str = "IDLE") -> None:
        """The machine moves (a Stop in INGESTING, by default)."""
        await self.bus.publish(StateTransition(from_state=from_state, to_state=to_state))

    def stopped(self, conversion: int) -> bool:
        """Whether the conversion of that number (from 0) was told to stop."""
        cancelled = self.converter.cancels[conversion]
        return cancelled is not None and cancelled.is_set()

    async def test_leaving_ingesting_stops_the_conversion_in_flight(self) -> None:
        await self.bus.publish(ConvertDocCmd(files=(self.write("slow.md", "Old."),), request_id="r1"))
        await until(lambda: self.converter.stops)
        await self.leave()
        self.assertTrue(await asyncio.to_thread(self.converter.slow_ended.wait, TIMEOUT))
        await self.settle()
        self.assertEqual((self.of(MarkdownReady), self.of(ErrorMessage)), ([], []))

    async def test_leaving_ingesting_stops_an_order_between_two_files(self) -> None:
        old = (self.write("held.md", "Old."), self.write("next.md", "Next."))
        await self.bus.publish(ConvertDocCmd(files=old, request_id="r1"))
        await asyncio.to_thread(self.converter.holding.wait, TIMEOUT)
        await self.leave(INGESTING, "FINAL")  # a Quit
        await until(lambda: self.stopped(0))
        self.converter.held.set()
        await self.settle()
        self.assertEqual([m.message for m in self.of(IngestProgress)], ["Converting held.md (1/2)"])
        self.assertEqual((self.of(MarkdownReady), self.of(ErrorMessage)), ([], []))

    async def test_leaving_ingesting_leaves_the_book_being_built_unfinished(self) -> None:
        builder = HeldBuilder()
        with mock.patch("ready_agent.workers.react.documents.build_book", builder):
            await self.bus.publish(ConvertDocCmd(files=(self.write("old.md", "Old."),), request_id="r1"))
            await asyncio.to_thread(builder.building.wait, TIMEOUT)
            await self.leave()
            await self.settle()
        self.assertTrue(builder.stops[0].is_set())
        self.assertEqual((self.of(MarkdownReady), self.of(ErrorMessage)), ([], []))

    async def test_other_moves_stop_nothing(self) -> None:
        await self.bus.publish(ConvertDocCmd(files=(self.write("held.md", "Old."),), request_id="r1"))
        await asyncio.to_thread(self.converter.holding.wait, TIMEOUT)
        await self.leave("IDLE", INGESTING)  # the move that sent the order
        await self.leave("READING", "IDLE")
        await until(lambda: len(self.of(StateTransition)) == 2)
        self.assertFalse(self.stopped(0))
        self.converter.held.set()
        await until(lambda: self.of(MarkdownReady))
        self.assertEqual(self.of(MarkdownReady)[0].request_id, "r1")

    async def test_an_order_already_finished_is_not_touched_when_ingesting_is_left(self) -> None:
        await self.bus.publish(ConvertDocCmd(files=(self.write("one.md", "One."),), request_id="r1"))
        await until(lambda: self.of(MarkdownReady))
        await self.leave(INGESTING, "READING")  # the book is indexed: it is read
        await self.bus.publish(ConvertDocCmd(files=(self.write("two.md", "Two."),), request_id="r2"))
        await self.settle()
        self.assertEqual([m.request_id for m in self.of(MarkdownReady)], ["r1", "r2"])

    async def test_an_order_taken_over_between_two_files_says_nothing_more(self) -> None:
        old = (self.write("held.md", "Old."), self.write("next.md", "Next."))
        await self.bus.publish(ConvertDocCmd(files=old, request_id="r1"))
        await asyncio.to_thread(self.converter.holding.wait, TIMEOUT)
        await self.bus.publish(ConvertDocCmd(files=(self.write("new.md", "New."),), request_id="r2"))
        await until(lambda: self.of(MarkdownReady))
        self.converter.held.set()
        await self.settle()
        self.assertEqual([m.request_id for m in self.of(MarkdownReady)], ["r2"])
        self.assertEqual(self.of(ErrorMessage), [])
        self.assertFalse(any("next.md" in m.message for m in self.of(IngestProgress)))

    async def test_a_conversion_ends_when_the_bus_cancels_its_reaction(self) -> None:
        await self.bus.publish(ConvertDocCmd(files=(self.write("slow.md", "Old."),), request_id="r1"))
        await until(lambda: self.converter.stops)
        assert self._bus_task is not None
        self._bus_task.cancel()  # the program is stopping
        await asyncio.gather(self._bus_task, return_exceptions=True)
        self.assertTrue(self.converter.stops[0].is_set())
        self.assertTrue(await asyncio.to_thread(self.converter.slow_ended.wait, TIMEOUT))  # the thread does not hang on

    async def test_an_order_taken_over_while_its_book_is_built_says_nothing_more(self) -> None:
        builder = HeldBuilder()
        with mock.patch("ready_agent.workers.react.documents.build_book", builder):
            await self.bus.publish(ConvertDocCmd(files=(self.write("old.md", "Old."),), request_id="r1"))
            await asyncio.to_thread(builder.building.wait, TIMEOUT)
            await self.bus.publish(ConvertDocCmd(files=(self.write("new.md", "New."),), request_id="r2"))
            await self.settle()
        self.assertTrue(builder.stops[0].is_set())
        self.assertEqual([m.request_id for m in self.of(MarkdownReady)], ["r2"])
        self.assertEqual(self.of(ErrorMessage), [])

    async def test_stop_closes_the_converter_and_leaves_a_book_being_built_unfinished(self) -> None:
        builder = HeldBuilder()
        with mock.patch("ready_agent.workers.react.documents.build_book", builder):
            await self.worker.stop()  # nothing at work yet: only the converter is closed
            self.assertTrue(self.converter.closed)
            await self.bus.publish(ConvertDocCmd(files=(self.write("old.md", "Old."),), request_id="r1"))
            await asyncio.to_thread(builder.building.wait, TIMEOUT)
            await self.worker.stop()
            await self.settle()
        self.assertTrue(builder.stops[0].is_set())
        self.assertEqual(self.of(MarkdownReady), [])
