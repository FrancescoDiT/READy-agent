"""DocumentWorker on a real bus: ConvertDocCmd in, IngestProgress and MarkdownReady (or an ErrorMessage) out."""

import tempfile
import threading
from pathlib import Path

from base_agent.bus.bus_message import ErrorMessage
from base_agent.runtime import attach
from ready_agent.messages import ConvertDocCmd, IngestProgress, MarkdownReady
from ready_agent.text.book import Document, SentenceKind
from ready_agent.text.convert import ConversionError, DocumentConverter
from ready_agent.workers.react.documents import DocumentWorker
from tests.support import BusTestCase


class ThreadRecordingConverter(DocumentConverter):
    """The real converter, noting the thread of every conversion."""

    def __init__(self) -> None:
        super().__init__(max_file_mb=1)
        self.threads: list[int] = []

    def convert(self, path: Path, *, doc_id: str) -> Document:
        self.threads.append(threading.get_ident())
        return super().convert(path, doc_id=doc_id)


class DocumentWorkerTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.converter = ThreadRecordingConverter()
        attach(self.bus, DocumentWorker(self.converter))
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

    async def test_a_file_that_fails_ends_the_turn_with_its_request_id(self) -> None:
        files = (self.write("ok.md", "Fine."), self.dir / "gone.pdf")
        await self.bus.publish(ConvertDocCmd(files=files, request_id="r2"))
        await self.settle()
        (error,) = self.of(ErrorMessage)
        self.assertEqual((error.request_id, error.trigger), ("r2", ConvertDocCmd))
        self.assertIsInstance(error.error, ConversionError)
        self.assertEqual(str(error.error), "gone.pdf was not found: check the path.")
        self.assertEqual(self.of(MarkdownReady), [])
