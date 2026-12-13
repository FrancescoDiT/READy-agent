"""DocumentWorker: the adapter between the bus and the document converter."""

import asyncio
import logging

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
    order, and the ConversionError's message tells the user which file and why."""

    def __init__(self, converter: DocumentConverter) -> None:
        self._converter = converter

    @on(ConvertDocCmd)
    async def _convert(self, msg: ConvertDocCmd, out: Outbox) -> None:
        documents: list[Document] = []
        total = len(msg.files)
        for number, path in enumerate(msg.files, start=1):
            await out.publish(IngestProgress(message=f"Converting {display_name(path)} ({number}/{total})"))
            document = await asyncio.to_thread(self._converter.convert, path, doc_id=f"doc{number}")
            documents.append(document)
        book = await asyncio.to_thread(build_book, documents)
        _log.info("converted %d files into %d sentences", total, len(book))
        await out.publish(MarkdownReady(book=book, request_id=msg.request_id))
