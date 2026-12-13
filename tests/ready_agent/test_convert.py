"""Unit tests of DocumentConverter: one local file to a Document, and the files it refuses."""

import codecs
import multiprocessing
import os
import tempfile
import threading
import time
import unittest
import zipfile
import zlib
from pathlib import Path
from typing import Final
from unittest import mock

from ready_agent.text.convert import ConversionError, DocumentConverter, display_name
from ready_agent.text.speech import build_book

PROMPT_S: Final = 5.0  # a stopped conversion ends well within this, whatever the machine
ENCODED: Final = "Caf\u00e9 society met in the garden.\nThe na\u00efve gardener smiled."  # not ASCII
_MB: Final = 1024 * 1024
_WORDS: Final = ("alpha", "beta", "gamma", "delta", "river", "stone", "light", "window", "garden", "paper")

_DOCX_TYPES = (
    '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" '
    'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>'
)
_DOCX_RELS = (
    '<?xml version="1.0" encoding="UTF-8"?><Relationships '
    'xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" '
    'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" '
    'Target="word/document.xml"/></Relationships>'
)
_DOCX_BODY = (
    '<?xml version="1.0" encoding="UTF-8"?><w:document '
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
    '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Project Plan</w:t></w:r></w:p>'
    "<w:p><w:r><w:t>The plan has two phases.</w:t></w:r></w:p></w:body></w:document>"
)


def write_docx(path: Path, *, body: str = _DOCX_BODY, media: bytes = b"") -> None:
    """A minimal Word file: a heading and a paragraph (or `body`), deflated, and an unreferenced
    picture of `media` stored as it is."""
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("[Content_Types].xml", _DOCX_TYPES)
        archive.writestr("_rels/.rels", _DOCX_RELS)
        archive.writestr("word/document.xml", body)
        if media:
            archive.writestr("word/media/image1.jpeg", media, compress_type=zipfile.ZIP_STORED)


def write_pdf(path: Path, pages: list[list[str]]) -> None:
    """A minimal PDF, one text line per entry, with a running header and a page number."""
    contents: list[bytes] = []
    for number, lines in enumerate(pages, start=1):
        placed = [(760, "Running Header"), *((700 - 16 * i, line) for i, line in enumerate(lines)), (40, str(number))]
        content = "\n".join(["BT", "/F1 11 Tf", *(f"1 0 0 1 72 {y} Tm ({text}) Tj" for y, text in placed), "ET"])
        contents.append(content.encode("latin-1"))
    path.write_bytes(pdf_bytes(contents))


def write_report_pdf(path: Path) -> None:
    """Three pages, each with a running header, a dozen lines of prose and its number; the second
    also has a borderless table (three aligned columns), which markitdown took for a form."""
    contents: list[bytes] = []
    for page in range(1, 4):
        placed = [(40, 760, "Annual Garden Report")]
        placed += [
            (
                40,
                720 - 14 * line,
                " ".join(_WORDS[(page * 7 + line * 5 + word * 3) % len(_WORDS)] for word in range(12)),
            )
            for line in range(12)
        ]
        if page == 2:
            for row in range(8):
                y = 540 - 14 * row
                placed += [(40, y, f"Plot {row}"), (240, y, f"{row * 3} kg"), (440, y, f"{row + 1} rows")]
        placed.append((300, 40, str(page)))
        contents.append("\n".join(f"BT /F1 10 Tf {x} {y} Td ({text}.) Tj ET" for x, y, text in placed).encode())
    path.write_bytes(pdf_bytes(contents))


def write_long_pdf(path: Path, *, lines: int) -> None:
    """One page of `lines` lines of text, in a deflated stream: much text in few bytes."""
    content = "BT /F1 10 Tf 12 TL 40 760 Td\n" + "(the same words over and over again on this page.) '\n" * lines + "ET"
    path.write_bytes(pdf_bytes([zlib.compress(content.encode())], deflated=True))


def bomb_pdf(megabytes: int) -> bytes:
    """A PDF of a few hundred kilobytes whose page inflates to `megabytes` of comment, which the
    parser reads one character at a time."""
    deflate = zlib.compressobj(9)
    content = [deflate.compress(b"BT /F1 10 Tf 40 750 Td (Hello world.) Tj ET\n%")]
    content += [deflate.compress(b" " * _MB) for _ in range(megabytes)]
    return pdf_bytes([b"".join([*content, deflate.flush()])], deflated=True)


def pdf_bytes(contents: list[bytes], *, deflated: bool = False) -> bytes:
    """A minimal PDF with one page for each content stream, which may be `deflated` already."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(contents)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(contents)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for number, content in enumerate(contents, start=1):
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            + f"/Contents {3 + 2 * number} 0 R >>".encode()
        )
        flate = " /Filter /FlateDecode" if deflated else ""
        objects.append(f"<< /Length {len(content)}{flate} >>\nstream\n".encode() + content + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


class ConverterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.converter = DocumentConverter(max_file_mb=1)

    def tearDown(self) -> None:
        self.assertEqual(multiprocessing.active_children(), [])  # no parser outlives its conversion

    def write(self, name: str, content: str | bytes) -> Path:
        path = self.dir / name
        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)
        return path

    def refused(self, path: Path, *, converter: DocumentConverter | None = None) -> str:
        with self.assertRaises(ConversionError) as caught:
            (converter or self.converter).convert(path, doc_id="doc1")
        return str(caught.exception)


class ConvertTests(ConverterTestCase):
    def test_markdown_is_read_as_it_is_and_titled_by_its_first_heading(self) -> None:
        path = self.write("notes.md", "Intro line.\n\n## The *Real* Title\n\nBody.\r\n")
        document = self.converter.convert(path, doc_id="doc3")
        self.assertEqual((document.doc_id, document.title), ("doc3", "The Real Title"))
        self.assertEqual(document.markdown, "Intro line.\n\n## The *Real* Title\n\nBody.\n")

    def test_text_without_a_heading_is_titled_by_its_file_name(self) -> None:
        document = self.converter.convert(self.write("my notes.txt", "    Indented first line.\nSecond."), doc_id="d")
        self.assertEqual(document.title, "my notes")
        self.assertEqual(document.markdown, "Indented first line.\nSecond.")

    def test_invalid_utf8_is_replaced_and_a_byte_order_mark_dropped(self) -> None:
        document = self.converter.convert(self.write("a.markdown", b"\xef\xbb\xbfcaf\xe9 ok"), doc_id="d")
        self.assertEqual(document.markdown, "caf� ok")

    def test_text_is_read_in_the_encoding_its_byte_order_mark_names(self) -> None:
        for mark, encoding in (
            (codecs.BOM_UTF8, "utf-8"),
            (codecs.BOM_UTF16_LE, "utf-16-le"),
            (codecs.BOM_UTF16_BE, "utf-16-be"),
            (codecs.BOM_UTF32_LE, "utf-32-le"),  # it starts with the UTF-16 LE mark
            (codecs.BOM_UTF32_BE, "utf-32-be"),
        ):
            for name in ("notes.txt", "notes.md"):
                with self.subTest(encoding=encoding, name=name):
                    path = self.write(name, mark + ENCODED.encode(encoding))
                    self.assertEqual(self.converter.convert(path, doc_id="d").markdown, ENCODED)

    def test_utf16_without_a_byte_order_mark_is_told_by_its_zero_bytes(self) -> None:
        for encoding in ("utf-16-le", "utf-16-be"):
            with self.subTest(encoding=encoding):
                path = self.write("notes.txt", ENCODED.encode(encoding))
                self.assertEqual(self.converter.convert(path, doc_id="d").markdown, ENCODED)

    def test_text_that_is_not_utf8_is_read_as_windows_1252(self) -> None:
        for encoding in ("cp1252", "latin-1"):
            with self.subTest(encoding=encoding):
                path = self.write("notes.txt", ENCODED.encode(encoding))
                self.assertEqual(self.converter.convert(path, doc_id="d").markdown, ENCODED)
        # curly quotes and a dash: in Windows-1252, not Latin-1; no two of its bytes are a UTF-8 character
        quoted = "\u201cCaf\u00e9\u201d \u2013 a word."
        path = self.write("quoted.md", quoted.encode("cp1252"))
        self.assertEqual(self.converter.convert(path, doc_id="d").markdown, quoted)
        undefined = self.write("undefined.md", b"caf\xe9\x81")  # 0x81 is one of the 5 bytes it leaves undefined
        self.assertEqual(self.converter.convert(undefined, doc_id="d").markdown, "caf\u00e9\ufffd")

    def test_valid_utf8_is_read_as_utf8(self) -> None:
        path = self.write("notes.md", ENCODED.encode("utf-8"))  # its bytes are valid Windows-1252 too
        self.assertEqual(self.converter.convert(path, doc_id="d").markdown, ENCODED)
        ascii_only = self.write("ascii.md", b"Plain words, nothing more.")
        self.assertEqual(self.converter.convert(ascii_only, doc_id="d").markdown, "Plain words, nothing more.")

    def test_utf8_with_a_few_invalid_bytes_loses_only_those_bytes(self) -> None:
        good = "It\u2019s \u201cdone\u201d: the caf\u00e9 opened.\n"
        cafe, emoji = "The caf\u00e9 opened.\n", "Le caf\u00e9, le th\u00e9. Fin \U0001f600"
        cases = {
            "a pasted Windows-1252 quote": (good.encode() + b"Then it\x92s over.", good + "Then it\ufffds over."),
            "a file cut mid-character": ((good + "The end\u2019").encode()[:-1], good + "The end\ufffd"),
            "one accent and one pasted quote": (cafe.encode() + b"Then it\x92s over.", cafe + "Then it\ufffds over."),
            "pasted quotes": (
                "It\u2019s \u201cdone\u201d".encode() + b" \x93x\x94",
                "It\u2019s \u201cdone\u201d \ufffdx\ufffd",
            ),
            "cut in a 4-byte character": (emoji.encode()[:-1], emoji[:-1] + "\ufffd"),
            "Greek with a pasted quote": (
                "\u0397 \u03b3\u03c1\u03ae\u03b3\u03bf\u03c1\u03b7 ".encode() + b"\x92",
                "\u0397 \u03b3\u03c1\u03ae\u03b3\u03bf\u03c1\u03b7 \ufffd",
            ),
            "Cyrillic cut mid-character": ("\u0447\u0430\u044e \u0416".encode()[:-1], "\u0447\u0430\u044e \ufffd"),
            "symbols with a pasted quote": (
                "If x \u2264 y then f(x) \u2192 f(y)".encode() + b"\x92",
                "If x \u2264 y then f(x) \u2192 f(y)\ufffd",
            ),
        }
        for case, (data, text) in cases.items():
            for name in ("notes.txt", "notes.md"):
                with self.subTest(case, name=name):
                    self.assertEqual(self.converter.convert(self.write(name, data), doc_id="d").markdown, text)

    def test_windows_1252_text_with_an_accidental_utf8_sequence_is_still_windows_1252(self) -> None:
        texts = (
            # "\u00e9", a no-break space and "\u00bb" make a valid UTF-8 character
            "Il a cri\u00e9\u00a0: \u00ab\u00a0Vive la libert\u00e9\u00a0\u00bb\u00a0! Les \u00e9l\u00e8ves contents.",
            "He shouted at the caf\u00e9\u2014\u201d and then left. Na\u00efve r\u00e9sum\u00e9.",
            "Touch\u00e9\u2026\u201d she said. The fianc\u00e9e smiled.",
            "CAF\u00c9\u2122 et TH\u00c9\u2122 \u2014 menu",  # "\u00c9\u2122" is a valid UTF-8 character
            "\u2026 voil\u00e0\u00a0\u00bb dit-il. Et caf\u00e9\u00a0\u00bb.",
            "\u201eFu\u00df\u201c, \u201eGru\u00df\u201c und \u201eSpa\u00df\u201c.",
            "Caf\u00e9",  # cut short as UTF-8 would be
        )
        for text in texts:
            with self.subTest(text=text[:20]):
                path = self.write("notes.txt", text.encode("cp1252"))
                self.assertEqual(self.converter.convert(path, doc_id="d").markdown, text)

    def test_html_goes_through_markitdown(self) -> None:
        html = "<html><body><h1>Hello</h1><p>A <a href='https://example.com'>link</a> here.</p></body></html>"
        for name in ("page.html", "page.HTM"):
            with self.subTest(name):
                document = self.converter.convert(self.write(name, html), doc_id="d")
                self.assertEqual(document.title, "Hello")
                self.assertIn("link", document.markdown)

    def test_word_goes_through_markitdown(self) -> None:
        path = self.dir / "plan.docx"
        write_docx(path)
        document = self.converter.convert(path, doc_id="d")
        self.assertEqual(document.title, "Project Plan")
        self.assertIn("The plan has two phases.", document.markdown)

    def test_pdf_text_is_cleaned(self) -> None:
        path = self.dir / "report.pdf"
        write_pdf(path, [["First page text that", "wraps onto a second line."], ["Second page."]])
        document = self.converter.convert(path, doc_id="d")
        self.assertEqual(document.title, "report")
        self.assertEqual(document.markdown, "First page text that wraps onto a second line.\n\nSecond page.")

    def test_pdf_pages_stay_apart_when_a_page_holds_a_table(self) -> None:
        path = self.dir / "garden.pdf"
        write_report_pdf(path)
        markdown = self.converter.convert(path, doc_id="d").markdown
        self.assertNotIn("Annual Garden Report", markdown)  # the running header of every page
        self.assertEqual([p for p in markdown.split("\n\n") if p.strip(".").isdigit()], [])  # the page numbers
        self.assertIn("Plot 7", markdown)

    def test_pdf_text_that_looks_like_markup_is_read_as_written(self) -> None:
        path = self.dir / "code.pdf"
        write_pdf(path, [["Use vector<int> for the list.", "Compute 5*3*2 to get thirty."], ["# of items is 3."]])
        sentences = build_book([self.converter.convert(path, doc_id="d")]).sentences
        self.assertEqual(
            [(s.text, s.kind.value) for s in sentences],
            [
                ("Use vector<int> for the list.", "prose"),
                ("Compute 5*3*2 to get thirty.", "prose"),
                ("# of items is 3.", "prose"),
            ],
        )

    def test_a_large_part_of_a_word_file_within_the_size_cap_is_converted(self) -> None:
        path = self.dir / "photo.docx"  # one part over markitdown's own limit of 32 MB
        write_docx(path, media=os.urandom(33 * _MB))
        document = DocumentConverter(max_file_mb=50).convert(path, doc_id="d")
        self.assertIn("The plan has two phases.", document.markdown)


class RefusalTests(ConverterTestCase):
    def test_a_missing_file_or_a_url_is_not_found(self) -> None:
        self.assertIn("missing.md was not found", self.refused(self.dir / "missing.md"))
        self.assertIn("was not found", self.refused(Path("https://example.com/notes.md")))

    def test_a_directory_is_refused(self) -> None:
        folder = self.dir / "folder.md"
        folder.mkdir()
        self.assertIn("folder.md is not a regular file", self.refused(folder))

    @unittest.skipUnless(hasattr(os, "mkfifo"), "no FIFOs on this system")
    def test_a_fifo_is_refused_without_blocking(self) -> None:
        fifo = self.dir / "pipe.txt"
        os.mkfifo(fifo)
        self.assertIn("is not a regular file", self.refused(fifo))

    def test_an_unsupported_type_is_refused_even_behind_a_link(self) -> None:
        secret = self.write("id_rsa", "PRIVATE KEY")
        link = self.dir / "innocent.md"
        link.symlink_to(secret)
        for path in (self.write("tool.py", "print()"), link):
            with self.subTest(path.name):
                message = self.refused(path)
                self.assertIn("is not a supported document", message)
                self.assertNotIn("PRIVATE KEY", message)

    def test_a_file_over_the_size_limit_is_refused(self) -> None:
        small = DocumentConverter(max_file_mb=0.001)
        message = self.refused(self.write("big.txt", "x" * 2_000), converter=small)
        self.assertEqual(message, "big.txt is larger than 0.001 MB: split it, or raise READY_MAX_FILE_MB.")

    def test_a_damaged_document_is_reported_by_name_without_its_content(self) -> None:
        with self.assertLogs("ready_agent.text.convert") as logs:
            message = self.refused(self.write("broken.pdf", b"%PDF-1.4 secret words, not a real PDF"))
        self.assertEqual(message, "broken.pdf could not be converted: it may be damaged or protected.")
        self.assertNotIn("secret", "".join(logs.output))

    def test_a_document_whose_text_passes_the_limits_is_too_long(self) -> None:
        small = DocumentConverter(max_file_mb=0.004)  # at most about 16,000 characters of text
        pdf = self.dir / "long.pdf"
        write_long_pdf(pdf, lines=400)  # 20,000 characters
        docx = self.dir / "long.docx"  # a part that inflates past four times the cap
        write_docx(docx, body=_DOCX_BODY.replace("</w:body>", "<w:p/>" * 20_000 + "</w:body>"))
        for path in (pdf, docx):
            with self.subTest(path.name), self.assertLogs("ready_agent.text.convert"):
                self.assertEqual(
                    self.refused(path, converter=small),
                    f"{path.name} is too long to convert: split it, or raise READY_MAX_FILE_MB.",
                )

    @unittest.skipUnless(hasattr(os, "mkfifo"), "no FIFOs on this system")
    def test_a_file_swapped_for_a_fifo_after_its_checks_is_refused_without_blocking(self) -> None:
        fifo = self.dir / "notes.md"
        os.mkfifo(fifo)
        regular = self.write("real.md", "Real.").stat()
        failures: list[Exception] = []

        def convert() -> None:
            try:
                self.converter.convert(fifo, doc_id="d")
            except ConversionError as exc:
                failures.append(exc)

        # what a check by path sees when the FIFO replaces a regular file just after it
        with mock.patch.object(Path, "stat", return_value=regular):
            thread = threading.Thread(target=convert, daemon=True)
            thread.start()
            thread.join(PROMPT_S)
        if thread.is_alive():
            os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))  # opening the other end releases it
            self.fail("the conversion blocked on a FIFO")
        self.assertEqual([str(failure) for failure in failures], ["notes.md is not a regular file: choose a document."])

    def test_control_characters_in_a_file_name_are_not_shown(self) -> None:
        self.assertEqual(display_name(Path("/tmp/a\x1b[31mb.md")), "a?[31mb.md")

    def test_the_limits_must_be_positive(self) -> None:
        for limits in ({"max_file_mb": 0}, {"max_file_mb": 1, "timeout_s": 0}, {"max_file_mb": 1, "max_memory_mb": -1}):
            with self.subTest(limits), self.assertRaises(ValueError):
                DocumentConverter(**limits)


class ParserIsolationTests(ConverterTestCase):
    """A file crafted to exhaust the parser: it is stopped, and READy is told why."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.bomb = bomb_pdf(200)

    def stopped(self, converter: DocumentConverter, *, cancelled: threading.Event | None = None) -> str:
        path = self.write("bomb.pdf", self.bomb)
        started = time.monotonic()
        with self.assertRaises(ConversionError) as caught, self.assertLogs("ready_agent.text.convert", "DEBUG"):
            converter.convert(path, doc_id="d", cancelled=cancelled)
        self.assertLess(time.monotonic() - started, PROMPT_S)
        return str(caught.exception)

    def test_a_pdf_that_inflates_past_the_memory_cap_is_stopped(self) -> None:
        message = self.stopped(DocumentConverter(max_file_mb=1, max_memory_mb=100))
        self.assertEqual(message, "bomb.pdf needs too much memory to convert: it may be damaged, or split it.")

    def test_a_pdf_that_keeps_the_parser_busy_is_stopped_at_the_timeout(self) -> None:
        message = self.stopped(DocumentConverter(max_file_mb=1, timeout_s=1, max_memory_mb=4096))
        self.assertEqual(message, "bomb.pdf took longer than 1 s to convert: it may be damaged, or split it.")

    def test_close_stops_the_conversions_at_work_and_refuses_later_ones(self) -> None:
        converter = DocumentConverter(max_file_mb=1, max_memory_mb=4096)
        threading.Timer(0.5, converter.close).start()
        for _ in range(2):
            self.assertEqual(self.stopped(converter), "The conversion of bomb.pdf was stopped.")

    def test_setting_cancelled_stops_the_conversion(self) -> None:
        cancelled = threading.Event()
        threading.Timer(0.5, cancelled.set).start()
        converter = DocumentConverter(max_file_mb=1, max_memory_mb=4096)
        self.assertEqual(self.stopped(converter, cancelled=cancelled), "The conversion of bomb.pdf was stopped.")


if __name__ == "__main__":
    unittest.main()
