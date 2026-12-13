"""DocumentWorker: the adapter between the bus and the document converter."""

import asyncio
import logging
import threading

from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker
from ready_agent.messages import ConvertDocCmd, IngestProgress, MarkdownReady
from ready_agent.text.book import Document
from ready_agent.text.convert import DocumentConverter, display_name
from ready_agent.text.speech import build_book

_log = logging.getLogger(__name__)


class DocumentWorker(ReactiveWorker):
    """Executes ConvertDocCmd: converts the files in order, each in a thread (PDF extraction takes
    seconds), and replies with the book they make. A file that cannot be converted fails the whole
    order, and the ConversionError's message tells the user which file and why.

    A conversion is stopped (its child process killed, its thread ended) when a newer order
    arrives, as the state machine sends one only after leaving the turn of the previous one (a
    Stop, say); when the bus cancels this reaction at shutdown; and by stop()."""

    def __init__(self, converter: DocumentConverter) -> None:
        self._converter = converter
        self._abandon: threading.Event | None = None  # set to stop the order in progress

    @on(ConvertDocCmd)
    async def _convert(self, msg: ConvertDocCmd, out: Outbox) -> None:
        if self._abandon is not None:
            self._abandon.set()  # the previous order belongs to a turn that is over
        abandon = self._abandon = threading.Event()
        documents: list[Document] = []
        total = len(msg.files)
        try:
            for number, path in enumerate(msg.files, start=1):
                if abandon.is_set():
                    return  # a newer order took over between two files: this turn is over
                await out.publish(IngestProgress(message=f"Converting {display_name(path)} ({number}/{total})"))
                document = await asyncio.to_thread(
                    self._converter.convert, path, doc_id=f"doc{number}", cancelled=abandon
                )
                documents.append(document)
            if abandon.is_set():
                return
            book = await asyncio.to_thread(build_book, documents)
        finally:
            # also when the bus cancels this reaction: the thread, which a cancellation does not
            # stop, kills its child process and ends instead of keeping the program from exiting
            abandon.set()
            if self._abandon is abandon:
                self._abandon = None
        _log.info("converted %d files into %d sentences", total, len(book))
        await out.publish(MarkdownReady(book=book, request_id=msg.request_id))

    async def stop(self) -> None:
        """Kill the child process of a conversion still at work: it must not outlive READy."""
        self._converter.close()
