"""One local file to a Document: the markdown READy reads aloud and searches.

Only local files are read, never URLs, and only regular files of the supported types up to a
size limit. The file is opened once, without following a final symbolic link and without waiting
(a FIFO or a device would block forever), and every check is made on what was opened, so the file
cannot be swapped between the checks and the reading. Markdown and plain text are read directly.
PDF, Word and HTML files are parsed by third-party code that a crafted file can drive to exhaust
memory or time, so they are parsed in a child process with a timeout and a memory cap (see
isolation.py and extract.py), from the bytes read here."""

import logging
import os
import stat
import threading
from functools import partial
from pathlib import Path
from typing import Final

from ready_agent.text.book import Document
from ready_agent.text.cleanup import clean_pdf_text, normalise_newlines, plain_text_markdown
from ready_agent.text.extract import ExtractLimits, extract_text
from ready_agent.text.isolation import ChildFailed, ChildRunner, Failure
from ready_agent.text.speech import first_heading

MARKDOWN_EXTENSIONS: Final = (".md", ".markdown")
TEXT_EXTENSIONS: Final = (".txt",)
CONVERTED_EXTENSIONS: Final = (".pdf", ".docx", ".html", ".htm")  # parsed in a child process
SUPPORTED_EXTENSIONS: Final = (*MARKDOWN_EXTENSIONS, *TEXT_EXTENSIONS, *CONVERTED_EXTENSIONS)
DEFAULT_TIMEOUT_S: Final = 120.0  # a long book takes seconds; minutes mean a file built to stall the parser
_BYTES_PER_MB: Final = 1024 * 1024
# How far a file may grow once parsed, in times READY_MAX_FILE_MB: the text it gives, and the parts
# of a Word file once inflated (its XML compresses well). Real documents stay well within it.
_EXPANSION: Final = 4
_ARCHIVE_READS: Final = 2  # markitdown inflates the parts of a Word file twice: a clean-up pass, then the conversion
_MEMORY_PER_BYTE: Final = 40  # a parser's memory for each byte of a file at the size cap
_MIN_MEMORY_BYTES: Final = 1024 * _BYTES_PER_MB
_OPEN_FLAGS: Final = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC

_log = logging.getLogger(__name__)


class ConversionError(Exception):
    """A file cannot be read as a document. The message is shown to the user: it is short, names
    the file (never its content) and says what to do."""


def display_name(path: Path) -> str:
    """The file's name, safe to show: a control character (which could drive the terminal) is
    replaced with "?"."""
    return "".join(ch if ch.isprintable() else "?" for ch in path.name or str(path))


class DocumentConverter:
    """Converts one local file to a Document. Conversions may run in several threads at once; each
    PDF, Word or HTML file is parsed in a child process of its own, killed after `timeout_s` or when
    it needs more than `max_memory_mb` (by default 40 times the size cap, at least 1 GB). close()
    kills the child processes at work."""

    def __init__(
        self, *, max_file_mb: float, timeout_s: float = DEFAULT_TIMEOUT_S, max_memory_mb: float | None = None
    ) -> None:
        if not max_file_mb > 0:
            raise ValueError("max_file_mb must be positive")
        if not timeout_s > 0:
            raise ValueError("timeout_s must be positive")
        if max_memory_mb is not None and not max_memory_mb > 0:
            raise ValueError("max_memory_mb must be positive")
        self._max_file_mb = max_file_mb
        self._max_bytes = max(1, int(max_file_mb * _BYTES_PER_MB))
        self._timeout_s = timeout_s
        expanded = _EXPANSION * self._max_bytes
        self._limits = ExtractLimits(
            max_text_chars=expanded, max_member_bytes=expanded, max_total_bytes=_ARCHIVE_READS * expanded
        )
        memory = (
            int(max_memory_mb * _BYTES_PER_MB)
            if max_memory_mb is not None
            else max(_MEMORY_PER_BYTE * self._max_bytes, _MIN_MEMORY_BYTES)
        )
        self._runner = ChildRunner(
            timeout_s=timeout_s, max_memory_bytes=memory, max_input_bytes=self._max_bytes, max_result_bytes=expanded
        )

    def convert(self, path: Path, *, doc_id: str, cancelled: threading.Event | None = None) -> Document:
        """The file at `path` as the document `doc_id`. Its title is its first heading, else the
        file name without its extension. Blocking: run it in a thread. Setting `cancelled` stops
        the conversion (its child process is killed). Raises ConversionError."""
        name = display_name(path)
        data, suffix = self._read(path, name)
        if suffix in MARKDOWN_EXTENSIONS:
            markdown = _decode(data)
        elif suffix in TEXT_EXTENSIONS:
            markdown = plain_text_markdown(_decode(data))
        else:
            text = self._extract(data, suffix, name, cancelled)
            markdown = clean_pdf_text(text) if suffix == ".pdf" else text
        markdown = normalise_newlines(markdown)
        _log.debug("converted %s to %d characters of markdown", name, len(markdown))
        title = first_heading(markdown) or display_name(Path(path.stem))
        return Document(doc_id=doc_id, title=title, markdown=markdown)

    def close(self) -> None:
        """Kill the child process of every conversion at work (they raise ConversionError), and
        refuse later PDF, Word and HTML conversions: READy is stopping."""
        self._runner.close()

    def _read(self, path: Path, name: str) -> tuple[bytes, str]:
        """The bytes of the regular file at `path`, within the size limit, and its type (the real
        file's extension, in lower case)."""
        try:
            resolved = path.resolve(strict=True)  # through symbolic links: the target is checked
        except FileNotFoundError as exc:
            raise ConversionError(f"{name} was not found: check the path.") from exc
        except OSError as exc:
            raise ConversionError(f"{name} cannot be opened: check the path and its permissions.") from exc
        suffix = resolved.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ConversionError(f"{name} is not a supported document: use {', '.join(SUPPORTED_EXTENSIONS)}.")
        try:
            descriptor = os.open(resolved, _OPEN_FLAGS)
        except FileNotFoundError as exc:
            raise ConversionError(f"{name} was not found: check the path.") from exc
        except PermissionError as exc:
            raise ConversionError(f"{name} cannot be opened: check its permissions.") from exc
        except OSError as exc:  # also a symbolic link put in its place since it was resolved
            raise ConversionError(f"{name} cannot be opened: check the path and its permissions.") from exc
        try:
            info = os.fstat(descriptor)
            if not stat.S_ISREG(info.st_mode):
                raise ConversionError(f"{name} is not a regular file: choose a document.")
            if info.st_size > self._max_bytes:
                raise ConversionError(self._too_large(name))
            os.set_blocking(descriptor, True)
            with os.fdopen(descriptor, "rb", closefd=False) as file:
                data = file.read(self._max_bytes + 1)  # at most the limit: the file may have grown since
        except OSError as exc:
            raise ConversionError(f"{name} could not be read: check that it is still there.") from exc
        finally:
            os.close(descriptor)
        if len(data) > self._max_bytes:
            raise ConversionError(self._too_large(name))
        return data, suffix

    def _extract(self, data: bytes, suffix: str, name: str, cancelled: threading.Event | None) -> str:
        """The text of a PDF, Word or HTML file, parsed in a child process."""
        try:
            text = self._runner.run(
                partial(extract_text, suffix=suffix, limits=self._limits), data, cancelled=cancelled
            )
            return text.decode("utf-8")
        except ChildFailed as exc:
            # the kind of failure and the parser's exception type: never the file's name or content
            _log.log(
                logging.DEBUG if exc.failure is Failure.CANCELLED else logging.WARNING, "conversion failed: %s", exc
            )
            raise ConversionError(self._failure(exc.failure, name)) from exc
        except UnicodeDecodeError as exc:  # the child answered junk
            _log.warning("conversion failed: the child's text is not UTF-8")
            raise ConversionError(self._failure(Failure.CRASHED, name)) from exc

    def _failure(self, failure: Failure, name: str) -> str:
        match failure:
            case Failure.TOO_LONG:
                return f"{name} is too long to convert: split it, or raise READY_MAX_FILE_MB."
            case Failure.TIMEOUT:
                return f"{name} took longer than {self._timeout_s:g} s to convert: it may be damaged, or split it."
            case Failure.MEMORY:
                return f"{name} needs too much memory to convert: it may be damaged, or split it."
            case Failure.CANCELLED:
                return f"The conversion of {name} was stopped."
            case Failure.FAILED | Failure.CRASHED:
                return f"{name} could not be converted: it may be damaged or protected."

    def _too_large(self, name: str) -> str:
        return f"{name} is larger than {self._max_file_mb:g} MB: split it, or raise READY_MAX_FILE_MB."


def _decode(data: bytes) -> str:
    """The file as UTF-8, a byte order mark dropped and invalid bytes replaced."""
    return data.decode("utf-8-sig", errors="replace")
