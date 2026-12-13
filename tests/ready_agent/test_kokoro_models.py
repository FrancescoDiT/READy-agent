"""The Kokoro model files: pinned, verified before every use, downloaded atomically."""

import hashlib
import io
import os
import tempfile
import unittest
import urllib.error
import urllib.request
from contextlib import AbstractContextManager
from http.client import HTTPMessage
from pathlib import Path

from ready_agent.audio import models
from ready_agent.audio.models import (
    KOKORO_RELEASE_URL,
    ModelFile,
    ModelFileError,
    Stream,
    ensure_file,
    ensure_kokoro,
    fetch_https,
)
from ready_agent.settings import default_cache_dir

CONTENT = b"kokoro weights " * 1000
FILE = ModelFile("model.onnx", len(CONTENT), hashlib.sha256(CONTENT).hexdigest())
URL = "https://example.invalid/model.onnx"


def refuse(url: str) -> AbstractContextManager[Stream]:
    raise AssertionError(f"unexpected download of {url}")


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
