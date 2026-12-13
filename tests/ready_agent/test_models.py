"""The model files: pinned, verified before every use, downloaded atomically."""

import errno
import hashlib
import io
import os
import re
import stat
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import AbstractContextManager
from http.client import HTTPMessage, IncompleteRead
from pathlib import Path
from unittest.mock import patch

from ready_agent import models
from ready_agent.models import (
    EMBEDDING_MODELS,
    KOKORO_RELEASE_URL,
    WHISPER_MODELS,
    ModelFile,
    ModelFileError,
    Snapshot,
    Stream,
    ensure_embedding_model,
    ensure_file,
    ensure_kokoro,
    ensure_snapshot,
    ensure_whisper,
    fetch_https,
)
from ready_agent.settings import default_cache_dir

CONTENT = b"kokoro weights " * 1000
FILE = ModelFile("model.onnx", len(CONTENT), hashlib.sha256(CONTENT).hexdigest())
URL = "https://example.invalid/model.onnx"


def refuse(url: str) -> AbstractContextManager[Stream]:
    raise AssertionError(f"unexpected download of {url}")


class Reset(io.BytesIO):
    """A response whose connection is reset after its first chunk."""

    def read(self, size: int | None = -1, /) -> bytes:
        if self.tell():
            raise ConnectionResetError(errno.ECONNRESET, os.strerror(errno.ECONNRESET))
        return super().read(size)


class CutShort(io.BytesIO):
    """A response that ends after its first chunk, before the length it announced."""

    def read(self, size: int | None = -1, /) -> bytes:
        if self.tell():
            raise IncompleteRead(b"", len(self.getvalue()) - self.tell())
        return super().read(size)


class DeferredWriteError(io.FileIO):
    """A file on a file system that reports a failed write only when the file is closed (NFS)."""

    def close(self) -> None:
        if not self.closed:
            super().close()
            raise OSError(errno.EIO, os.strerror(errno.EIO))


class Server:
    """A fake fetch that serves `content` and records the URLs asked for."""

    def __init__(self, content: bytes) -> None:
        self.content = content
        self.urls: list[str] = []

    def __call__(self, url: str) -> AbstractContextManager[Stream]:
        self.urls.append(url)
        return io.BytesIO(self.content)


class EnsureFileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def leftovers(self) -> list[str]:
        return sorted(os.listdir(self.dir))

    def test_a_present_file_is_verified_and_not_downloaded(self) -> None:
        (self.dir / FILE.name).write_bytes(CONTENT)
        self.assertEqual(ensure_file(self.dir, FILE, URL, fetch=refuse), self.dir / FILE.name)

    def test_a_present_file_that_does_not_match_is_refused_and_kept(self) -> None:
        for content in (CONTENT[:-1] + b"X", CONTENT[:-1]):  # same size but changed; truncated
            (self.dir / FILE.name).write_bytes(content)
            with self.assertRaisesRegex(ModelFileError, "Delete it"):
                ensure_file(self.dir, FILE, URL, fetch=refuse)
            self.assertEqual((self.dir / FILE.name).read_bytes(), content)

    def test_a_missing_file_is_downloaded_verified_and_moved_into_place(self) -> None:
        server = Server(CONTENT)
        progress: list[tuple[str, int, int]] = []
        target = self.dir / "kokoro"
        path = ensure_file(target, FILE, URL, fetch=server, progress=lambda *step: progress.append(step))
        self.assertEqual(path.read_bytes(), CONTENT)
        self.assertEqual(server.urls, [URL])
        self.assertEqual(progress[-1], (FILE.name, FILE.size, FILE.size))
        self.assertEqual(os.listdir(target), [FILE.name])  # no temporary file left behind

    def test_a_download_that_does_not_match_leaves_nothing(self) -> None:
        for content in (CONTENT[:-1] + b"X", CONTENT[:-1], CONTENT + b"more"):
            with self.assertRaisesRegex(ModelFileError, FILE.name):
                ensure_file(self.dir, FILE, URL, fetch=Server(content))
            self.assertEqual(self.leftovers(), [])

    def test_a_network_failure_is_reported_and_leaves_nothing(self) -> None:
        def offline(url: str) -> AbstractContextManager[Stream]:
            raise urllib.error.URLError("no route to host")

        with self.assertRaisesRegex(ModelFileError, "Check the internet connection") as caught:
            ensure_file(self.dir, FILE, URL, fetch=offline)
        self.assertIsInstance(caught.exception.__cause__, urllib.error.URLError)
        self.assertEqual(self.leftovers(), [])

    def test_a_connection_lost_during_the_download_is_a_network_failure(self) -> None:
        with (
            patch.object(models, "_CHUNK", 1000),
            self.assertRaisesRegex(ModelFileError, "Could not download model.onnx .*Check the internet connection"),
        ):
            ensure_file(self.dir, FILE, URL, fetch=lambda url: Reset(CONTENT))
        self.assertEqual(self.leftovers(), [])

    def test_a_full_disk_is_told_as_one_not_as_a_network_failure(self) -> None:
        for failing in ("fsync", "replace"):
            full = OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            with (
                self.subTest(failing),
                patch.object(os, failing, side_effect=full),
                self.assertRaisesRegex(
                    ModelFileError, f"^Could not save model.onnx in {re.escape(str(self.dir))} .*Free some space"
                ) as caught,
            ):
                ensure_file(self.dir, FILE, URL, fetch=Server(CONTENT))
            self.assertIs(caught.exception.__cause__, full)
            self.assertNotIn("internet", str(caught.exception))
            self.assertEqual(self.leftovers(), [])

    def test_a_write_the_file_system_reports_at_close_is_told_as_a_saving_failure(self) -> None:
        with (
            patch.object(os, "fdopen", lambda descriptor, mode: DeferredWriteError(descriptor, mode)),
            self.assertRaisesRegex(ModelFileError, "^Could not save model.onnx in .*READY_CACHE_DIR") as caught,
        ):
            ensure_file(self.dir, FILE, URL, fetch=Server(CONTENT))
        self.assertIsInstance(caught.exception.__cause__, OSError)
        self.assertEqual(self.leftovers(), [])

    def test_a_progress_display_that_fails_is_not_blamed_on_the_network(self) -> None:
        def stderr_gone(name: str, received: int, expected: int) -> None:
            raise BrokenPipeError(errno.EPIPE, os.strerror(errno.EPIPE))

        responses: list[io.BytesIO] = []

        def fetch(url: str) -> AbstractContextManager[Stream]:
            responses.append(io.BytesIO(CONTENT))
            return responses[-1]

        with self.assertRaises(BrokenPipeError):  # its own failure, as it is
            ensure_file(self.dir, FILE, URL, fetch=fetch, progress=stderr_gone)
        self.assertTrue(responses[0].closed)  # the connection was not left open
        self.assertEqual(self.leftovers(), [])

    def test_a_response_cut_short_is_a_network_failure(self) -> None:
        with (
            patch.object(models, "_CHUNK", 1000),
            self.assertRaisesRegex(ModelFileError, "Could not download model.onnx .*Check the internet connection"),
        ):
            ensure_file(self.dir, FILE, URL, fetch=lambda url: CutShort(CONTENT))
        self.assertEqual(self.leftovers(), [])

    @unittest.skipIf(os.geteuid() == 0, "root writes to a read-only directory")
    def test_an_unwritable_cache_is_named_and_not_blamed_on_the_network(self) -> None:
        self.dir.chmod(stat.S_IRUSR | stat.S_IXUSR)
        self.addCleanup(self.dir.chmod, stat.S_IRWXU)
        for directory in (self.dir, self.dir / "kokoro"):  # where the file goes; a directory to create
            with (
                self.subTest(directory),
                self.assertRaisesRegex(
                    ModelFileError, f"^Could not save model.onnx in {re.escape(str(directory))} .*READY_CACHE_DIR"
                ),
            ):
                ensure_file(directory, FILE, URL, fetch=refuse)
        self.assertEqual(self.leftovers(), [])


class EnsureKokoroTests(unittest.TestCase):
    def test_the_variant_picks_the_pinned_model_file_of_the_release(self) -> None:
        with tempfile.TemporaryDirectory() as cache:
            server = Server(b"not the model")
            with self.assertRaises(ModelFileError):
                ensure_kokoro(Path(cache), "int8", fetch=server)
            self.assertEqual(server.urls, [KOKORO_RELEASE_URL + "kokoro-v1.0.int8.onnx"])
            self.assertEqual(os.listdir(Path(cache) / "kokoro"), [])

    def test_an_unknown_variant_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "fp16, int8"):
            ensure_kokoro(Path("/nonexistent"), "fp32", fetch=refuse)

    @unittest.skipUnless(
        os.environ.get("READY_AUDIO_TESTS") == "1", "set READY_AUDIO_TESTS=1 to verify the cached models"
    )
    def test_the_cached_files_match_their_pins(self) -> None:
        for variant in models.KOKORO_MODELS:
            model, voices = ensure_kokoro(default_cache_dir(), variant, fetch=refuse)
            self.assertTrue(model.is_file() and voices.is_file())


class EnsureSnapshotTests(unittest.TestCase):
    def test_every_file_comes_from_the_pinned_commit_and_is_verified(self) -> None:
        other = b"tokenizer"
        snapshot = Snapshot(
            "org/model", "0123abcd", (FILE, ModelFile("tok.json", len(other), hashlib.sha256(other).hexdigest()))
        )
        served = {"model.onnx": CONTENT, "tok.json": other}
        urls: list[str] = []

        def server(url: str) -> AbstractContextManager[Stream]:
            urls.append(url)
            return io.BytesIO(served[url.rsplit("/", 1)[1]])

        with tempfile.TemporaryDirectory() as cache:
            directory = ensure_snapshot(Path(cache) / "m", snapshot, fetch=server)
            self.assertEqual(sorted(os.listdir(directory)), ["model.onnx", "tok.json"])
            ensure_snapshot(directory, snapshot, fetch=refuse)  # present and verified: nothing downloaded
        self.assertEqual(
            urls,
            [
                "https://huggingface.co/org/model/resolve/0123abcd/model.onnx",
                "https://huggingface.co/org/model/resolve/0123abcd/tok.json",
            ],
        )

    def test_whisper_and_the_embedding_model_have_their_own_directories(self) -> None:
        with tempfile.TemporaryDirectory() as cache:
            with self.assertRaises(ModelFileError):
                ensure_whisper(Path(cache), "small.en", fetch=Server(b"not the model"))
            with self.assertRaises(ModelFileError):
                ensure_embedding_model(Path(cache), "BAAI/bge-small-en-v1.5", fetch=Server(b"not the model"))
            self.assertEqual(sorted(os.listdir(cache)), ["embeddings", "whisper"])
            self.assertTrue((Path(cache) / "embeddings" / "BAAI--bge-small-en-v1.5").is_dir())

    def test_unknown_models_are_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "small.en"):
            ensure_whisper(Path("/nonexistent"), "../../etc", fetch=refuse)
        with self.assertRaisesRegex(ValueError, "bge-small"):
            ensure_embedding_model(Path("/nonexistent"), "any/model", fetch=refuse)

    def test_pins_name_a_commit_and_full_hashes(self) -> None:
        for snapshot in (*WHISPER_MODELS.values(), *EMBEDDING_MODELS.values()):
            with self.subTest(snapshot.repo):
                self.assertRegex(snapshot.revision, r"^[0-9a-f]{40}$")
                for file in snapshot.files:
                    self.assertRegex(file.sha256, r"^[0-9a-f]{64}$")
                    self.assertNotIn("/", file.name)

    @unittest.skipUnless(
        os.environ.get("READY_AUDIO_TESTS") == "1", "set READY_AUDIO_TESTS=1 to verify the cached models"
    )
    def test_the_cached_files_match_their_pins(self) -> None:
        for name in WHISPER_MODELS:
            ensure_whisper(default_cache_dir(), name, fetch=refuse)
        for name in EMBEDDING_MODELS:
            ensure_embedding_model(default_cache_dir(), name, fetch=refuse)


class HttpsOnlyTests(unittest.TestCase):
    def test_plain_http_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "https"):
            fetch_https("http://example.invalid/model.onnx")

    def test_a_redirect_to_plain_http_is_refused(self) -> None:
        handler = models._HttpsOnlyRedirects()
        request = urllib.request.Request("https://github.com/model.onnx")
        with self.assertRaises(urllib.error.URLError):
            handler.redirect_request(request, io.BytesIO(), 302, "Found", HTTPMessage(), "http://example.invalid/m")
        redirected = handler.redirect_request(
            request, io.BytesIO(), 302, "Found", HTTPMessage(), "https://objects.example.invalid/m"
        )
        self.assertIsNotNone(redirected)


if __name__ == "__main__":
    unittest.main()
