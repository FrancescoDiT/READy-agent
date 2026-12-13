"""The ready-agent command: arguments and exit codes, the model downloads, and whole runs of READy
in a fake front-end (on the main thread, and beside a window's main loop)."""

import asyncio
import contextlib
import dataclasses
import hashlib
import io
import logging
import os
import signal
import tempfile
import threading
import time
import tkinter
import unittest
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import Any, Final
from unittest import mock

from base_agent.runtime import EXIT_FAILED, EXIT_OK
from ready_agent import cli, models
from ready_agent.app import Agent
from ready_agent.audio.speaker import SpeakerError
from ready_agent.cli import (
    EXIT_USAGE,
    STOPPING,
    fetch_missing_models,
    main,
    needed_models,
    open_window,
    prefetch,
    read_book,
)
from ready_agent.logfile import log_path
from ready_agent.models import ModelFile, Snapshot, Stream
from ready_agent.rag.retrieval import Vectors
from ready_agent.session import EXIT_INTERRUPTED
from ready_agent.settings import ConfigError, Settings
from ready_agent.ui.frontend import FrontEnd
from ready_agent.ui.screen import Action, Screen
from tests.ready_agent.app_fakes import FakeEmbedder, FakeFrontEnd, FakeParts, settings_for, write_book
from tests.support import TIMEOUT, until

FAKE_KEY: Final = "sk-test-not-a-real-key"
CONTENT: Final = {  # small stand-ins for the model files, pinned below in their place
    "kokoro-v1.0.fp16.onnx": b"kokoro weights",
    "voices-v1.0.bin": b"voices",
    "config.json": b"{}",
    "model.bin": b"whisper weights",
    "tokenizer.json": b"tokens",
    "vocabulary.txt": b"words",
    "model_optimized.onnx": b"embedding weights",
    "special_tokens_map.json": b"{ }",
    "tokenizer_config.json": b"{  }",
}


def pin(name: str) -> ModelFile:
    return ModelFile(name, len(CONTENT[name]), hashlib.sha256(CONTENT[name]).hexdigest())


def snapshot(*names: str) -> Snapshot:
    return Snapshot("org/repo", "0" * 40, tuple(pin(name) for name in names))


@contextlib.contextmanager
def small_models() -> Generator[None]:
    """The pinned models replaced by the small files of CONTENT."""
    with (
        mock.patch.dict(models.KOKORO_MODELS, {"fp16": pin("kokoro-v1.0.fp16.onnx")}),
        mock.patch.object(models, "KOKORO_VOICES", pin("voices-v1.0.bin")),
        mock.patch.dict(
            models.WHISPER_MODELS,
            {"small.en": snapshot("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")},
        ),
        mock.patch.dict(
            models.EMBEDDING_MODELS,
            {
                "BAAI/bge-small-en-v1.5": snapshot(
                    "config.json",
                    "model_optimized.onnx",
                    "special_tokens_map.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                )
            },
        ),
    ):
        yield


def wait_for(predicate: Callable[[], object]) -> None:
    """until() for a thread that is not the event loop's: poll `predicate` for TIMEOUT seconds."""
    deadline = time.monotonic() + TIMEOUT
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("the condition never came true")
        time.sleep(0.005)


@contextlib.contextmanager
def built_agents() -> Generator[list[Agent]]:
    """Every agent the command line builds meanwhile, for a test to watch its state machine."""
    agents: list[Agent] = []
    build = cli._build

    def recording(settings: Settings, frontend: FrontEnd, **options: Any) -> Agent:
        agent = build(settings, frontend, **options)
        agents.append(agent)
        return agent

    with mock.patch.object(cli, "_build", recording):
        yield agents


def failed(agents: list[Agent]) -> bool:
    """The run of the agent built has failed: its machine finished with EXIT_FAILED."""
    return bool(agents) and agents[0].runtime.machine.exit_code == EXIT_FAILED


class Server:
    """A fake fetch serving CONTENT by file name (or `corrupt` bytes), recording the names asked for."""

    def __init__(self, *, corrupt: bytes | None = None) -> None:
        self.names: list[str] = []
        self.corrupt = corrupt

    def __call__(self, url: str) -> AbstractContextManager[Stream]:
        name = url.rsplit("/", 1)[-1]
        self.names.append(name)
        return io.BytesIO(self.corrupt if self.corrupt is not None else CONTENT[name])


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


class CommandLineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cache = self.dir / "cache"
        self.env = {"HOME": str(self.dir), "READY_CACHE_DIR": str(self.cache), "OPENAI_API_KEY": FAKE_KEY}
        self.enterContext(mock.patch.dict(os.environ, self.env, clear=True))

    def run_main(self, *argv: str) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            code = main(list(argv))
        return code, err.getvalue()

    def usage_error(self, *argv: str) -> str:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            main(list(argv))
        self.assertEqual(raised.exception.code, EXIT_USAGE)
        return err.getvalue()

    def test_a_command_is_required(self) -> None:
        self.usage_error()
        self.usage_error("listen")

    def test_read_needs_a_file(self) -> None:
        self.usage_error("read")

    def test_files_are_checked_before_anything_starts(self) -> None:
        (self.dir / "tool.exe").write_bytes(b"MZ")
        (self.dir / "folder.md").mkdir()
        (self.dir / "link.md").symlink_to(write_book(self.dir))
        self.assertIn("missing.md: no such file", self.usage_error("read", str(self.dir / "missing.md")))
        self.assertIn("unsupported type", self.usage_error("read", str(self.dir / "tool.exe")))
        self.assertIn("not a regular file", self.usage_error("read", str(self.dir / "folder.md")))
        self.assertIn("not a regular file", self.usage_error("read", str(self.dir / "link.md")))
        self.assertFalse(self.cache.exists())  # nothing started: no log, no download

    def test_a_file_name_cannot_reach_the_terminal_as_an_escape_sequence(self) -> None:
        shown = self.usage_error("read", str(self.dir / "evil\x1b[2J.md"))
        self.assertNotIn("\x1b", shown)
        self.assertIn("\\x1b[2J", shown)

    def test_read_without_the_api_key_says_so_in_one_line(self) -> None:
        del os.environ["OPENAI_API_KEY"]
        code, err = self.run_main("read", str(write_book(self.dir)))
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(err, "ready-agent: OPENAI_API_KEY is not set\n")

    def test_read_needs_a_terminal_and_never_shows_the_key(self) -> None:
        book = str(write_book(self.dir))
        # Textual reads the process's stdin, sizes the panels from its stdout and draws on its
        # stderr, whatever sys.stdin, sys.stdout and sys.stderr are
        piped, tty = io.StringIO, Terminal
        for stdin, stdout, stderr in ((piped(), tty(), tty()), (tty(), piped(), tty()), (tty(), tty(), piped())):
            with mock.patch.multiple("sys", __stdin__=stdin, __stdout__=stdout, __stderr__=stderr, stdin=tty()):
                code, err = self.run_main("read", book)
            self.assertEqual(code, EXIT_FAILED)
            self.assertEqual(
                err,
                "ready-agent: read needs a terminal on stdin, stdout and stderr to show its panels "
                "(or try: ready-agent window)\n",
            )
        self.assertFalse(self.cache.exists())  # refused before the log or a download

    def test_read_on_a_terminal_gets_past_the_check(self) -> None:
        with (
            mock.patch.multiple("sys", __stdin__=Terminal(), __stdout__=Terminal(), __stderr__=Terminal()),
            mock.patch.object(cli, "fetch_missing_models") as fetch,
            mock.patch.object(cli, "read_book", return_value=EXIT_OK) as read,
        ):
            code, _ = self.run_main("read", str(write_book(self.dir)))
        self.assertEqual(code, EXIT_OK)
        fetch.assert_called_once()
        read.assert_called_once()

    def test_a_window_with_no_display_fails_in_one_line_before_anything_starts(self) -> None:
        os.environ["DISPLAY"] = "secret-host:7"
        for reason, told in (
            (
                "no display name and no $DISPLAY environment variable",
                "no display name and no $DISPLAY environment variable",
            ),
            ('couldn\'t connect to display "secret-host:7"', 'couldn\'t connect to display "$DISPLAY"'),
        ):
            with (
                self.subTest(reason),
                mock.patch.object(tkinter, "Tk", side_effect=tkinter.TclError(reason)),
                mock.patch.object(cli, "fetch_missing_models") as fetch,
            ):
                code, err = self.run_main("window")
            self.assertEqual(code, EXIT_FAILED)
            self.assertEqual(err, f"ready-agent: cannot open a window: {told}; try: ready-agent read FILE\n")
            fetch.assert_not_called()
        self.assertFalse(self.cache.exists())  # no log either

    def test_prefetch_needs_no_api_key_and_downloads_every_model(self) -> None:
        del os.environ["OPENAI_API_KEY"]
        server = Server()
        with small_models(), mock.patch.object(models, "fetch_https", server):
            code, err = self.run_main("prefetch")
            self.assertEqual(code, EXIT_OK, err)
            self.assertIn("model_optimized.onnx", server.names)
            self.assertTrue(models.has_kokoro(self.cache, "fp16"))
            self.assertTrue(models.has_whisper(self.cache, "small.en"))
            self.assertTrue(models.has_embedding_model(self.cache, "BAAI/bge-small-en-v1.5"))
            downloads = len(server.names)
            code, _ = self.run_main("prefetch")  # all there: verified, nothing downloaded
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(len(server.names), downloads)
        self.assertIn("the models are ready", err)

    def test_prefetch_with_bm25_leaves_the_embedding_model_out(self) -> None:
        os.environ["READY_RETRIEVER"] = "bm25"
        server = Server()
        with small_models(), mock.patch.object(models, "fetch_https", server):
            code, _ = self.run_main("prefetch")
        self.assertEqual(code, EXIT_OK)
        self.assertNotIn("model_optimized.onnx", server.names)

    def test_a_download_that_does_not_match_its_pin_fails_in_one_line(self) -> None:
        with small_models(), mock.patch.object(models, "fetch_https", Server(corrupt=b"tampered")):
            code, err = self.run_main("prefetch")
        self.assertEqual(code, EXIT_FAILED)
        self.assertIn("does not match its pinned SHA-256", err)
        self.assertFalse(models.has_kokoro(self.cache, "fp16"))

    def test_a_bad_setting_fails_in_one_line(self) -> None:
        os.environ["READY_TOP_K"] = "0"
        code, err = self.run_main("prefetch")
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(err, "ready-agent: top_k must be positive\n")

    def test_ctrl_c_exits_with_130(self) -> None:
        with mock.patch.object(cli, "prefetch", side_effect=KeyboardInterrupt):
            code, _ = self.run_main("prefetch")
        self.assertEqual(code, EXIT_INTERRUPTED)

    def test_a_second_ctrl_c_in_the_window_stops_every_worker_then_exits_with_130(self) -> None:
        fakes, window = FakeParts(), FakeWindow(user="ctrl-c")
        with (
            mock.patch.object(cli, "fetch_missing_models"),
            mock.patch("ready_agent.app.real_parts", return_value=fakes.parts),
            mock.patch("ready_agent.ui.window.Window", return_value=window),
        ):
            code, err = self.run_main("window")
        self.assertEqual(code, EXIT_INTERRUPTED)
        self.assertTrue(window.looped)
        self.assertTrue(window.closed.is_set())  # the front-end's run() was cancelled
        self.assertTrue(fakes.output.closed.is_set())  # every stop() ran: the speaker's
        self.assertEqual(fakes.microphone.closed, fakes.microphone.opened)  # the listener's
        self.assertTrue(fakes.llm.closed)  # the model worker's, the first to start and the last to stop
        self.assertNotIn("ready-agent-loop", [thread.name for thread in threading.enumerate()])
        self.assertNotIn("READy", err)  # nothing to tell after Ctrl-C
        self.assertIn("state (start) -> IDLE", log_path(self.cache).read_text())


class CancelUntilOverTests(unittest.TestCase):
    def test_each_further_ctrl_c_cancels_the_run_again_until_it_is_over(self) -> None:
        thread = mock.Mock(spec=cli._LoopThread)
        thread.wait.side_effect = [KeyboardInterrupt, KeyboardInterrupt, None]  # a stop() hangs twice
        cli._cancel_until_over(thread)
        self.assertEqual(thread.cancel.call_count, 3)
        self.assertEqual(thread.wait.call_count, 3)


class ModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(small_models())

    def test_the_settings_need_no_api_key_for_prefetch(self) -> None:
        environ = {"HOME": str(self.cache)}
        with self.assertRaises(ConfigError):
            Settings.from_env(environ)
        self.assertEqual(Settings.from_env(environ, check_openai=False).retriever, "hybrid_rrf")

    def test_the_embedding_model_is_needed_only_by_a_retriever_that_uses_it(self) -> None:
        self.assertEqual(len(needed_models(Settings(cache_dir=self.cache))), 3)
        self.assertEqual(len(needed_models(Settings(cache_dir=self.cache, retriever="bm25"))), 2)

    def test_only_missing_models_are_downloaded_before_a_run_with_a_notice(self) -> None:
        settings = Settings(cache_dir=self.cache, retriever="bm25")
        err, server = io.StringIO(), Server()
        prefetch(settings, err=io.StringIO(), fetch=server)
        fetch_missing_models(settings, err=err, fetch=server)
        self.assertEqual(err.getvalue(), "")  # all there: nothing said, nothing fetched
        (self.cache / "whisper" / "small.en" / "model.bin").unlink()
        server.names.clear()
        fetch_missing_models(settings, err=err, fetch=server)
        self.assertIn("one-time download", err.getvalue())
        self.assertEqual(server.names, ["model.bin"])

    def test_a_file_of_the_wrong_size_counts_as_missing(self) -> None:
        settings = Settings(cache_dir=self.cache, retriever="bm25")
        prefetch(settings, err=io.StringIO(), fetch=Server())
        (self.cache / "kokoro" / "voices-v1.0.bin").write_bytes(b"short")
        self.assertFalse(models.has_kokoro(self.cache, "fp16"))


class FakeWindow(FakeFrontEnd):
    """A window whose main loop does what `user` does, then waits for the run to close it. On
    "ctrl-c" it raises KeyboardInterrupt while READy runs, as the window does on a second Ctrl-C."""

    def __init__(self, user: str = "quit") -> None:
        super().__init__()
        self.user = user
        self.looped = False

    def mainloop(self) -> None:
        self.looped = True
        if self.user == "ctrl-c":
            if not self.running.wait(TIMEOUT):
                raise AssertionError("the run never showed the window")
            raise KeyboardInterrupt
        assert self.controls is not None
        self.controls.act(Action.QUIT)
        if not self.closed.wait(TIMEOUT):
            raise AssertionError("the run never closed the window")


class RunTests(unittest.TestCase):
    """Whole runs through the command line's entry points, on the fakes of app_fakes."""

    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = settings_for(self.dir / "cache")
        self.log = log_path(self.settings.cache_dir)
        self.err = io.StringIO()
        self.enterContext(self.assertLogs("ready_agent.run", logging.INFO))  # each run tells its story

    def test_a_book_read_to_the_end_exits_0_and_tells_nothing(self) -> None:
        fakes = FakeParts()
        code = read_book(
            self.settings, FakeFrontEnd(), (write_book(self.dir),), log=self.log, err=self.err, parts=fakes.parts
        )
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(self.err.getvalue(), "")

    def test_a_speaker_that_cannot_be_used_ends_the_run_with_a_clear_line(self) -> None:
        fakes = FakeParts(output_error=SpeakerError("Cannot open the speaker (no output device)."))
        frontend = FakeFrontEnd()
        code = read_book(
            self.settings, frontend, (write_book(self.dir),), log=self.log, err=self.err, parts=fakes.parts
        )
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(
            self.err.getvalue(),
            "ready-agent: READy could not start: Cannot open the speaker (no output device). "
            f"(details in {self.log})\n",
        )
        self.assertFalse(frontend.running.is_set())

    def test_an_ingestion_error_exits_1_with_the_error_shown(self) -> None:
        empty = self.dir / "empty.md"
        empty.write_text("")
        code = read_book(self.settings, FakeFrontEnd(), (empty,), log=self.log, err=self.err, parts=FakeParts().parts)
        self.assertEqual(code, EXIT_FAILED)
        self.assertIn("ready-agent: There is no text to read in these files.", self.err.getvalue())

    def test_the_window_opens_once_started_and_the_run_ends_with_it(self) -> None:
        window = FakeWindow()
        code = open_window(self.settings, window, log=self.log, err=self.err, parts=FakeParts().parts)
        self.assertEqual(code, EXIT_OK)
        self.assertTrue(window.looped)
        self.assertEqual(self.err.getvalue(), "")

    def test_a_window_that_cannot_start_is_never_shown(self) -> None:
        window = FakeWindow()
        fakes = FakeParts(output_error=SpeakerError("Cannot open the speaker."))
        code = open_window(self.settings, window, log=self.log, err=self.err, parts=fakes.parts)
        self.assertEqual(code, EXIT_FAILED)
        self.assertFalse(window.looped)
        self.assertIn("READy could not start: Cannot open the speaker.", self.err.getvalue())

    def test_a_front_end_that_fails_while_reading_ends_the_reading_and_exits_1(self) -> None:
        book = self.dir / "long.md"
        book.write_text("\n\n".join(f"Sentence number {i} is here." for i in range(400)), encoding="utf-8")
        frontend = FailingWhileReading()
        code = read_book(self.settings, frontend, (book,), log=self.log, err=self.err, parts=FakeParts().parts)
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(
            self.err.getvalue(),
            f"ready-agent: READy stopped after an error: the terminal went away (details in {self.log})\n",
        )
        assert frontend.failed_at is not None
        # nothing more was read: at most what was already in flight when it failed
        self.assertLessEqual(max(s.live.index for s in frontend.screens if s.live is not None), frontend.failed_at + 1)

    def test_a_quit_with_work_in_flight_says_why_the_program_goes_on(self) -> None:
        err, embedder = StoppingNotices(), BlockedEmbedder()
        embedder.release = err.told  # the indexing outlasts the notice
        parts = dataclasses.replace(FakeParts().parts, embedder_factory=lambda: embedder)
        with mock.patch.object(cli, "STOPPING_NOTICE_S", 0.05):
            code = read_book(
                self.settings,
                QuittingWhileIndexing(embedder),
                (write_book(self.dir),),
                log=self.log,
                err=err,
                parts=parts,
            )
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(err.getvalue(), f"ready-agent: {STOPPING}\n")

    def test_a_window_closed_with_work_in_flight_says_why_the_program_goes_on(self) -> None:
        err, embedder = StoppingNotices(), BlockedEmbedder()
        embedder.release = err.told
        parts = dataclasses.replace(FakeParts().parts, embedder_factory=lambda: embedder)
        window = ClosedWhileIndexing(embedder, write_book(self.dir))
        with mock.patch.object(cli, "STOPPING_NOTICE_S", 0.05):
            code = open_window(self.settings, window, log=self.log, err=err, parts=parts)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(err.getvalue(), f"ready-agent: {STOPPING}\n")

    def test_a_failed_run_cut_short_by_ctrl_c_still_says_why(self) -> None:
        """The terminal goes away while the book is indexed, and the user presses Ctrl-C as the
        stopping notice invites: the program exits with 130, and still tells what failed."""
        self.addCleanup(signal.signal, signal.SIGINT, signal.signal(signal.SIGINT, signal.default_int_handler))
        err, embedder, fakes = StoppingNotices(), BlockedEmbedder(), FakeParts()
        embedder.release = fakes.output.closed  # the indexing ends once the run is cancelled
        parts = dataclasses.replace(fakes.parts, embedder_factory=lambda: embedder)
        with built_agents() as agents, mock.patch.object(cli, "STOPPING_NOTICE_S", 0.05):
            user = threading.Thread(target=ctrl_c_after_the_failure, args=(agents, err))
            user.start()
            code = read_book(
                self.settings,
                FailingWhileIndexing(embedder),
                (write_book(self.dir),),
                log=self.log,
                err=err,
                parts=parts,
            )
            user.join(TIMEOUT)
        self.assertEqual(code, EXIT_INTERRUPTED)
        self.assertEqual(
            err.getvalue(),
            f"ready-agent: {STOPPING}\n"
            f"ready-agent: READy stopped after an error: the terminal went away (details in {self.log})\n",
        )

    def test_a_failed_window_run_cut_short_by_ctrl_c_still_says_why(self) -> None:
        embedder, fakes = BlockedEmbedder(), FakeParts()
        embedder.release = fakes.output.closed
        parts = dataclasses.replace(fakes.parts, embedder_factory=lambda: embedder)
        with (
            built_agents() as agents,
            mock.patch.object(cli, "STOPPING_NOTICE_S", 10 * TIMEOUT),  # only the failure is told
            self.assertRaises(KeyboardInterrupt),  # main() returns 130 on it
        ):
            window = WindowFailingWhileIndexing(embedder, write_book(self.dir), agents)
            open_window(self.settings, window, log=self.log, err=self.err, parts=parts)
        self.assertTrue(fakes.output.closed.is_set())  # the run was cancelled: every stop() ran
        self.assertEqual(
            self.err.getvalue(),
            f"ready-agent: READy stopped after an error: the window went away (details in {self.log})\n",
        )

    def test_a_window_that_fails_after_a_recovered_error_is_told_as_the_reason(self) -> None:
        empty = self.dir / "empty.md"
        empty.write_text("")
        window = BrokenWindow(empty)
        code = open_window(self.settings, window, log=self.log, err=self.err, parts=FakeParts().parts)
        self.assertEqual(code, EXIT_FAILED)
        self.assertEqual(
            self.err.getvalue(),
            f"ready-agent: READy stopped after an error: the front-end closed by itself (details in {self.log})\n",
        )


class FailingWhileReading(FakeFrontEnd):
    """A front-end that fails once it shows a sentence being read, as a terminal that went away."""

    def __init__(self) -> None:
        super().__init__()
        self.failed_at: int | None = None

    async def run(self) -> None:
        self.running.set()
        try:
            await until(lambda: any(s.state == "READING" and s.live is not None for s in self.screens))
            self.failed_at = max(s.live.index for s in self.screens if s.live is not None)
            raise RuntimeError("the terminal went away")
        finally:
            self.closed.set()


class StoppingNotices(io.StringIO):
    """Standard error: `told` is set once the stopping notice is written."""

    def __init__(self) -> None:
        super().__init__()
        self.told = threading.Event()

    def write(self, text: str) -> int:
        written = super().write(text)
        if STOPPING in text:
            self.told.set()
        return written


class BlockedEmbedder(FakeEmbedder):
    """Indexing in flight: embed() waits for `release`, in a thread asyncio cannot cancel."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def embed(self, texts: list[str]) -> Vectors:
        self.started.set()
        if not self.release.wait(TIMEOUT):
            raise AssertionError("the indexing was never released")
        return super().embed(texts)


class QuittingWhileIndexing(FakeFrontEnd):
    """A terminal where the user quits while the book is being indexed."""

    def __init__(self, embedder: BlockedEmbedder) -> None:
        super().__init__()
        self.embedder = embedder

    async def run(self) -> None:
        self.running.set()
        try:
            await until(self.embedder.started.is_set)
            assert self.controls is not None
            self.controls.act(Action.QUIT)
            await asyncio.Event().wait()  # until the run closes it
        finally:
            self.closed.set()


class ClosedWhileIndexing(FakeWindow):
    """A window that opens `book`, and is closed while the book is being indexed."""

    def __init__(self, embedder: BlockedEmbedder, book: Path) -> None:
        super().__init__()
        self.embedder = embedder
        self.book = book

    def mainloop(self) -> None:
        self.looped = True
        assert self.controls is not None
        self.controls.open((self.book,))
        if not self.embedder.started.wait(TIMEOUT):
            raise AssertionError("the book was never indexed")
        self.controls.act(Action.QUIT)  # what closing the window does
        if not self.closed.wait(TIMEOUT):
            raise AssertionError("the run never closed the window")


def ctrl_c_after_the_failure(agents: list[Agent], err: StoppingNotices) -> None:
    """The user, in a thread of their own: a Ctrl-C once the run has failed and the stopping
    notice is out."""
    if err.told.wait(TIMEOUT):
        wait_for(lambda: failed(agents))
        os.kill(os.getpid(), signal.SIGINT)


class FailingWhileIndexing(FakeFrontEnd):
    """A terminal that goes away while the book is being indexed."""

    def __init__(self, embedder: BlockedEmbedder) -> None:
        super().__init__()
        self.embedder = embedder

    async def run(self) -> None:
        self.running.set()
        try:
            await until(self.embedder.started.is_set)
            raise RuntimeError("the terminal went away")
        finally:
            self.closed.set()


class WindowFailingWhileIndexing(FakeWindow):
    """A window that opens `book` and fails while the book is being indexed. Once READy has
    stopped after that failure (its machine finished), the user presses Ctrl-C twice in it to cut
    short the shutdown, which waits for the indexing."""

    def __init__(self, embedder: BlockedEmbedder, book: Path, agents: list[Agent]) -> None:
        super().__init__()
        self.embedder = embedder
        self.book = book
        self.agents = agents

    async def run(self) -> None:
        self.running.set()
        try:
            await until(self.embedder.started.is_set)
            raise RuntimeError("the window went away")
        finally:
            self.closed.set()

    def mainloop(self) -> None:
        self.looped = True
        assert self.controls is not None
        self.controls.open((self.book,))
        wait_for(lambda: failed(self.agents))
        raise KeyboardInterrupt


class BrokenWindow(FakeWindow):
    """A window that opens `book`, which has no text, and once READy has shown that error (and
    recovered from it) stops by itself, as only a failure of its own would."""

    def __init__(self, book: Path) -> None:
        super().__init__()
        self.book = book
        self.told = threading.Event()
        self.broken = threading.Event()

    def render(self, screen: Screen) -> None:
        super().render(screen)
        if screen.error is not None:
            self.told.set()

    async def run(self) -> None:
        self.running.set()
        try:
            await until(self.broken.is_set)
        finally:
            self.closed.set()

    def mainloop(self) -> None:
        self.looped = True
        assert self.controls is not None
        self.controls.open((self.book,))
        if not self.told.wait(TIMEOUT):
            raise AssertionError("READy never told the error")
        self.broken.set()
        if not self.closed.wait(TIMEOUT):
            raise AssertionError("the window never stopped")


if __name__ == "__main__":
    unittest.main()
