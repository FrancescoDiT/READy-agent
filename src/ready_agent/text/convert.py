"""One local file to a Document: the markdown READy reads aloud and searches.

Only local files are read, never URLs, and only regular files of the supported types up to a
size limit. The file is opened once, without following a final symbolic link and without waiting
(a FIFO or a device would block forever), and every check is made on what was opened, so the file
cannot be swapped between the checks and the reading. Markdown and plain text are read directly,
in the encoding their bytes show. PDF, Word and HTML files are parsed by third-party code that a
crafted file can drive to exhaust memory or time, so they are parsed in a child process with a
timeout and a memory cap (see isolation.py and extract.py), from the bytes read here."""

import codecs
import logging
import os
import re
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
# byte order marks, UTF-32 first: BOM_UTF32_LE starts with BOM_UTF16_LE
_BYTE_ORDER_MARKS: Final = (
    (codecs.BOM_UTF32_LE, "utf-32-le"),
    (codecs.BOM_UTF32_BE, "utf-32-be"),
    (codecs.BOM_UTF16_LE, "utf-16-le"),
    (codecs.BOM_UTF16_BE, "utf-16-be"),
    (codecs.BOM_UTF8, "utf-8"),
)
_SNIFF_BYTES: Final = 4096  # how much of a text without a byte order mark shows whether it is UTF-16
# Once bytes are decoded from UTF-8 with "surrogateescape", each byte that is not UTF-8 is a lone
# surrogate. A common character in UTF-8 (an accent, a curly quote, a dash, an arrow or a math
# sign, an emoji) is bytes that Windows-1252 reads as "Ã©" or "â€”": text hardly ever
# holds those, while an accented letter followed by punctuation (Windows-1252 "É™", or "é", a
# no-break space and "»") can happen to be valid UTF-8, but mostly reads as one character from
# far beyond Western text, alone. So the evidence of UTF-8 is a common character, or a word of
# characters beyond ASCII (Greek, Cyrillic, Chinese).
_UTF8_EVIDENCE: Final = re.compile(
    r"[\u00a0-\u017f\u2010-\u205e\u20ac\u2122\u2190-\u22ff\U0001f000-\U0001faff]|[^\x00-\x7f\udc80-\udcff]{2,}"
)
_MULTIBYTE: Final = re.compile(r"[^\x00-\x7f\udc80-\udcff]")
_NOT_UTF8: Final = re.compile(r"[\udc80-\udcff]")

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
    it needs more than `max_memory_mb` (by default 40 times the size cap, at least 1 GB). start()
    prepares the child processes, before a front-end takes the terminal over (see ChildRunner);
    close() kills the child processes at work."""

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

    def start(self) -> None:
        self._runner.start()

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
    """A text file's bytes as text: in the encoding its byte order mark names (the mark dropped);
    else as UTF-16 when the zero bytes of ASCII text in UTF-16 show (Windows' "Unicode" text);
    else as UTF-8 when it is UTF-8 cut short in its last character, with a multi-byte character
    before it, or mostly UTF-8: the characters that show it is (see _UTF8_EVIDENCE) are at least as
    many as its bytes that are not (a pasted Windows-1252 quote); else as Windows-1252, the 8-bit
    encoding of Western text on Windows, which Latin-1 text also reads as. Bytes the encoding
    cannot read are replaced with U+FFFD. Matches are counted, not collected: a 50 MB file can
    hold millions."""
    for mark, encoding in _BYTE_ORDER_MARKS:
        if data.startswith(mark):
            return data[len(mark) :].decode(encoding, errors="replace")
    if utf16 := _utf16_without_mark(data[:_SNIFF_BYTES]):
        return data.decode(utf16, errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        # final=False leaves out a sequence the end of the data cuts short
        text = codecs.getincrementaldecoder("utf-8")("surrogateescape").decode(data, final=False)
        if _NOT_UTF8.search(text) is None:
            utf8 = _MULTIBYTE.search(text) is not None  # cut short
        else:
            evidence = sum(match.end() - match.start() for match in _UTF8_EVIDENCE.finditer(text))
            utf8 = evidence > 0 and evidence >= sum(1 for _ in _NOT_UTF8.finditer(text))
        if utf8:
            return data.decode("utf-8", errors="replace")  # only the invalid bytes are lost, not every accent
        return data.decode("cp1252", errors="replace")  # it leaves 5 of the 256 bytes undefined


def _utf16_without_mark(sample: bytes) -> str | None:
    """The UTF-16 codec of `sample` ("utf-16-le" or "utf-16-be") when most of its odd or of its
    even bytes are zero, and not the others, as in mostly-ASCII text in UTF-16; text in UTF-8 or
    in an 8-bit encoding has no zero byte."""
    pairs = len(sample) // 2
    even, odd = sample[0 : 2 * pairs : 2].count(0), sample[1 : 2 * pairs : 2].count(0)
    if 2 * odd > pairs > 2 * even:
        return "utf-16-le"
    if 2 * even > pairs > 2 * odd:
        return "utf-16-be"
    return None
