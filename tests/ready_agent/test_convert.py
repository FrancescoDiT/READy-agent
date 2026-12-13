"""Unit tests of DocumentConverter: one local file to a Document, and the files it refuses."""

import os
import tempfile
import unittest
import zipfile
from pathlib import Path

from ready_agent.text.convert import ConversionError, DocumentConverter, display_name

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


def write_docx(path: Path) -> None:
    """A minimal Word file: a heading and a paragraph."""
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", _DOCX_TYPES)
        archive.writestr("_rels/.rels", _DOCX_RELS)
        archive.writestr("word/document.xml", _DOCX_BODY)


def write_pdf(path: Path, pages: list[list[str]]) -> None:
    """A minimal PDF, one text line per entry, with a running header and a page number."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for number, lines in enumerate(pages, start=1):
        placed = [(760, "Running Header"), *((700 - 16 * i, line) for i, line in enumerate(lines)), (40, str(number))]
        content = "\n".join(["BT", "/F1 11 Tf", *(f"1 0 0 1 72 {y} Tm ({text}) Tj" for y, text in placed), "ET"])
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            + f"/Contents {3 + 2 * number} 0 R >>".encode()
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream".encode("latin-1"))
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    path.write_bytes(bytes(out))


class ConverterTestCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name)
        self.converter = DocumentConverter(max_file_mb=1)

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
        message = self.refused(self.write("broken.pdf", b"%PDF-1.4 secret words, not a real PDF"))
        self.assertEqual(message, "broken.pdf could not be converted: it may be damaged or protected.")

    def test_control_characters_in_a_file_name_are_not_shown(self) -> None:
        self.assertEqual(display_name(Path("/tmp/a\x1b[31mb.md")), "a?[31mb.md")

    def test_the_size_limit_must_be_positive(self) -> None:
        with self.assertRaises(ValueError):
            DocumentConverter(max_file_mb=0)


if __name__ == "__main__":
    unittest.main()
