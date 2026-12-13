"""DocumentWorker: the adapter between the bus and the document converter."""

import asyncio
import threading
from typing import Final

from base_agent.agent.messages import StateTransition
from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker
from ready_agent.messages import ConvertDocCmd, IngestProgress, MarkdownReady
from ready_agent.text.book import Document
from ready_agent.text.convert import ConversionError, DocumentConverter, display_name
from ready_agent.text.speech import BookAbandoned, build_book

# The state whose turn the orders belong to: once the machine leaves it (a Stop, a Quit, the turn's
# timeout), nobody waits for their book. StateTransition comes before the next state's on_enter, and
# the move into INGESTING comes from another state, so no order is stopped by its own turn's start.
INGESTING: Final = "INGESTING"


class DocumentWorker(ReactiveWorker):
    """Executes ConvertDocCmd: converts the files in order, each in a thread (PDF extraction takes
    seconds), and replies with the book they make. A file that cannot be converted fails the whole
    order, and the ConversionError's message tells the user which file and why.

    A conversion is stopped (its child process killed, its thread ended, between two files at the
    latest) when the machine leaves INGESTING, whose turn the order belongs to; when a newer order
    arrives; when the bus cancels this reaction at shutdown; and by stop(). A stopped order
    publishes nothing, not even the failure of the conversion it stopped."""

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
                    return  # stopped between two files: this turn is over
                await out.publish(IngestProgress(message=f"Converting {display_name(path)} ({number}/{total})"))
                document = await asyncio.to_thread(
                    self._converter.convert, path, doc_id=f"doc{number}", cancelled=abandon
                )
                documents.append(document)
            book = await asyncio.to_thread(build_book, documents, cancelled=abandon)
            if abandon.is_set():
                return  # stopped as the book was finished
        except BookAbandoned:
            return  # stopped while the book was being built
        except ConversionError:
            if abandon.is_set():
                return  # stopped (its child process killed): nobody waits for this failure either
            raise
        finally:
            # also when the bus cancels this reaction: the thread, which a cancellation does not
            # stop, kills its child process (or leaves the book unfinished) and ends instead of
            # keeping the program from exiting
            abandon.set()
            if self._abandon is abandon:
                self._abandon = None
        await out.publish(MarkdownReady(book=book, request_id=msg.request_id))

    @on(StateTransition)
    async def _moved(self, msg: StateTransition, out: Outbox) -> None:
        if msg.from_state == INGESTING and self._abandon is not None:
            self._abandon.set()  # an order already finished has no event left to set

    async def start(self) -> None:
        """Prepare the child processes of the conversions while the terminal is still READy's own:
        the runtime starts every worker before the front-end runs."""
        await asyncio.to_thread(self._converter.start)

    async def stop(self) -> None:
        """Kill the child process of a conversion still at work, and leave a book being built
        unfinished: neither must outlive READy."""
        if self._abandon is not None:
            self._abandon.set()
        self._converter.close()
