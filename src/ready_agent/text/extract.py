"""The text of one PDF, Word or HTML file, from its bytes: the work done in the child process.

DocumentConverter runs extract_text in a child process of its own for every file (see isolation.py),
so the parsers are imported inside these functions: only the child loads them, after it has read its
input. Nothing here opens a path or a URL: the bytes come from the parent, which opened the file."""

import io
from dataclasses import dataclass

from ready_agent.text.cleanup import PAGE_BREAK
from ready_agent.text.isolation import OutputTooLong


@dataclass(frozen=True, slots=True)
class ExtractLimits:
    """Bounds derived from READY_MAX_FILE_MB, so that they grow with the setting the user controls
    instead of being fixed inside a library: the most characters of text a file may give, and the
    most bytes one part of a Word file (a zip archive) may inflate to, and all its parts together."""

    max_text_chars: int
    max_member_bytes: int
    max_total_bytes: int


def extract_text(data: bytes, *, suffix: str, limits: ExtractLimits) -> bytes:
    """The text of the file `data` of type `suffix` (".pdf", ".docx", ".html" or ".htm"), UTF-8
    encoded: a PDF's pages separated by PAGE_BREAK, a Word or HTML file as markdown. Raises
    OutputTooLong when the text passes the limits, anything else when the file cannot be parsed."""
    text = (
        pdf_pages(data, max_chars=limits.max_text_chars) if suffix == ".pdf" else markitdown_text(data, suffix, limits)
    )
    return text.encode("utf-8", errors="replace")  # a lone surrogate from a broken font map becomes "?"


def pdf_pages(data: bytes, *, max_chars: int) -> str:
    """The text of a PDF page by page, with PAGE_BREAK between pages and nowhere else, so that the
    cleanup always finds the pages and their running headers and page numbers. pdfminer's layout
    analysis puts columns and text boxes in reading order."""
    from pdfminer.converter import TextConverter
    from pdfminer.layout import LAParams
    from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
    from pdfminer.pdfpage import PDFPage

    manager = PDFResourceManager()
    pages: list[str] = []
    size = 0
    with io.StringIO() as output:
        device = TextConverter(manager, output, laparams=LAParams())
        try:
            interpreter = PDFPageInterpreter(manager, device)
            for page in PDFPage.get_pages(io.BytesIO(data)):
                interpreter.process_page(page)
                text = output.getvalue().replace(PAGE_BREAK, "\n")  # the converter ends every page with one
                output.seek(0)
                output.truncate()
                size += len(text)
                if size > max_chars:
                    raise OutputTooLong
                pages.append(text)
        finally:
            device.close()
    return PAGE_BREAK.join(pages)


def markitdown_text(data: bytes, suffix: str, limits: ExtractLimits) -> str:
    """A Word or HTML file as markdown, through markitdown restricted to those two converters: no
    input can reach a converter that fetches URLs, runs exiftool or unpacks other archives."""
    from markitdown import ArchiveLimits, MarkItDown, ResourceLimitExceeded, StreamInfo
    from markitdown.converters import DocxConverter, HtmlConverter

    archive_limits = ArchiveLimits(max_member_bytes=limits.max_member_bytes, max_total_bytes=limits.max_total_bytes)
    markitdown = MarkItDown(enable_builtins=False, enable_plugins=False, archive_limits=archive_limits)
    for converter in (HtmlConverter(), DocxConverter()):
        markitdown.register_converter(converter)
    try:
        result = markitdown.convert_stream(io.BytesIO(data), stream_info=StreamInfo(extension=suffix))
    except ResourceLimitExceeded as exc:
        raise OutputTooLong from exc
    if len(result.markdown) > limits.max_text_chars:
        raise OutputTooLong
    return result.markdown
