"""One local file to a Document: the markdown READy reads aloud and searches.

Only local files are read, never URLs, and only regular files of the supported types up to a
size limit: a FIFO or a device would block the conversion forever, and a huge file would exhaust
memory. Markdown and plain text are read directly; PDF, Word and HTML files go through
markitdown, restricted to those three converters."""

import logging
import stat
from pathlib import Path
from typing import Final

from markitdown import MarkItDown, MarkItDownException
from markitdown.converters import DocxConverter, HtmlConverter, PdfConverter

from ready_agent.text.book import Document
from ready_agent.text.cleanup import clean_pdf_text, normalise_newlines, plain_text_markdown
from ready_agent.text.speech import first_heading

MARKDOWN_EXTENSIONS: Final = (".md", ".markdown")
TEXT_EXTENSIONS: Final = (".txt",)
CONVERTED_EXTENSIONS: Final = (".pdf", ".docx", ".html", ".htm")  # through markitdown
SUPPORTED_EXTENSIONS: Final = (*MARKDOWN_EXTENSIONS, *TEXT_EXTENSIONS, *CONVERTED_EXTENSIONS)
_BYTES_PER_MB: Final = 1024 * 1024

_log = logging.getLogger(__name__)


class ConversionError(Exception):
    """A file cannot be read as a document. The message is shown to the user: it is short, names
    the file (never its content) and says what to do."""


def display_name(path: Path) -> str:
    """The file's name, safe to show: a control character (which could drive the terminal) is
    replaced with "?"."""
    return "".join(ch if ch.isprintable() else "?" for ch in path.name or str(path))


class DocumentConverter:
    """Converts one local file to a Document. It holds no state between files, so conversions
    may run in several threads at once."""

    def __init__(self, *, max_file_mb: float) -> None:
        if not max_file_mb > 0:
            raise ValueError("max_file_mb must be positive")
        self._max_file_mb = max_file_mb
        self._max_bytes = int(max_file_mb * _BYTES_PER_MB)
        # No plugins and no built-ins: only the three converters READy needs, so no file can
        # reach a converter that fetches URLs, runs exiftool or unpacks archives.
        self._markitdown = MarkItDown(enable_builtins=False, enable_plugins=False)
        for converter in (HtmlConverter(), DocxConverter(), PdfConverter()):
            self._markitdown.register_converter(converter)

    def convert(self, path: Path, *, doc_id: str) -> Document:
        """The file at `path` as the document `doc_id`. Its title is its first heading, else the
        file name without its extension. Raises ConversionError."""
        name = display_name(path)
        resolved = self._checked(path, name)
        suffix = resolved.suffix.lower()
        try:
            if suffix in MARKDOWN_EXTENSIONS:
                markdown = self._read_text(resolved, name)
            elif suffix in TEXT_EXTENSIONS:
                markdown = plain_text_markdown(self._read_text(resolved, name))
            else:
                markdown = self._markitdown.convert_local(resolved).markdown
                if suffix == ".pdf":
                    markdown = clean_pdf_text(markdown)
        except PermissionError as exc:
            raise ConversionError(f"{name} cannot be opened: check its permissions.") from exc
        except OSError as exc:
            raise ConversionError(f"{name} could not be read: check that it is still there.") from exc
        except MarkItDownException as exc:
            raise ConversionError(f"{name} could not be converted: it may be damaged or protected.") from exc
        markdown = normalise_newlines(markdown)
        _log.debug("converted %s to %d characters of markdown", name, len(markdown))
        title = first_heading(markdown) or display_name(Path(path.stem))
        return Document(doc_id=doc_id, title=title, markdown=markdown)

    def _checked(self, path: Path, name: str) -> Path:
        """The real path of a regular file of a supported type within the size limit."""
        try:
            resolved = path.resolve(strict=True)  # through symbolic links: the target is checked
            info = resolved.stat()
        except FileNotFoundError as exc:
            raise ConversionError(f"{name} was not found: check the path.") from exc
        except OSError as exc:
            raise ConversionError(f"{name} cannot be opened: check the path and its permissions.") from exc
        if not stat.S_ISREG(info.st_mode):
            raise ConversionError(f"{name} is not a regular file: choose a document.")
        if resolved.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ConversionError(f"{name} is not a supported document: use {', '.join(SUPPORTED_EXTENSIONS)}.")
        if info.st_size > self._max_bytes:
            raise ConversionError(self._too_large(name))
        return resolved

    def _read_text(self, path: Path, name: str) -> str:
        """The file as UTF-8 (a byte order mark dropped, invalid bytes replaced). At most the size
        limit is read, in case the file grew since it was checked."""
        with path.open("rb") as file:
            data = file.read(self._max_bytes + 1)
        if len(data) > self._max_bytes:
            raise ConversionError(self._too_large(name))
        return data.decode("utf-8-sig", errors="replace")

    def _too_large(self, name: str) -> str:
        return f"{name} is larger than {self._max_file_mb:g} MB: split it, or raise READY_MAX_FILE_MB."
