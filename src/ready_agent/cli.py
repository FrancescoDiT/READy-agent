"""The ready-agent command: read files in the terminal, open the window, or fetch the models.

A child process spawned to parse a document imports the program's main module again
(text/isolation.py), and through it this one: so this module imports only what parsing the
arguments needs, and each command imports the heavy parts (audio, models, front-ends) when it runs."""

import argparse
import asyncio
import os
import stat
import sys
import threading
from collections.abc import Callable, Coroutine, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Protocol, TextIO

from base_agent.runtime import EXIT_FAILED
from base_agent.workers.react.log.logger_worker import safe
from ready_agent.logfile import private_log
from ready_agent.models import (
    Fetch,
    ModelFileError,
    Progress,
    ensure_embedding_model,
    ensure_kokoro,
    ensure_whisper,
    has_embedding_model,
    has_kokoro,
    has_whisper,
)
from ready_agent.session import EXIT_INTERRUPTED
from ready_agent.settings import ConfigError, Settings
from ready_agent.text.convert import SUPPORTED_EXTENSIONS
from ready_agent.ui.frontend import FrontEnd

if TYPE_CHECKING:
    from ready_agent.app import Agent, Parts

PROG: Final = "ready-agent"
EXIT_USAGE: Final = 2  # argparse's own code for a usage error
# how long a run may go on silently once its front-end has closed, before the user is told why
STOPPING_NOTICE_S: Final = 1.0
STOPPING: Final = "stopping: finishing the work in flight (Ctrl-C to stop now)..."
_MB: Final = 1_000_000

_EPILOG: Final = """\
keys (both front-ends): Enter continue, q stop reading, Esc or Ctrl-D quit,
Space ask a question (push-to-talk mode). Settings come from READY_* environment
variables (see the README); OPENAI_API_KEY is needed by read and window."""


class _Abort(Exception):
    """A problem the user can fix, told in one line; the program exits with code 1."""


class WindowFrontEnd(FrontEnd, Protocol):
    """A front-end that needs the main thread: ui/window.py's Window."""

    def mainloop(self) -> None:
        """Runs on the main thread until run() was cancelled or the window was closed."""
        ...


@dataclass(frozen=True, slots=True)
class Model:
    """A model READy needs: a cheap presence check, and its full check that downloads what is missing."""

    label: str
    present: Callable[[], bool]
    ensure: Callable[[Fetch | None, Progress], object]


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the command in `argv` (sys.argv[1:] by default) and returns the exit code: 0 when the
    book ended or the user stopped or quit, 1 on a failure (told in one line), 2 on a usage error,
    130 on Ctrl-C. A usage error found by argparse exits through SystemExit(2), as argparse does."""
    parser = _parser()
    args = parser.parse_args(argv)
    err = sys.stderr
    try:
        if args.command == "read":
            files = tuple(args.files)
            problem = _problem_with(files)
            if problem is not None:
                parser.error(safe(problem))  # a file name is anyone's text
            return _read(files, err)
        if args.command == "window":
            return _window(err)
        return prefetch(Settings.from_env(check_openai=False), err=err)
    except (ConfigError, ModelFileError, _Abort) as exc:
        _say(err, str(exc))
        return EXIT_FAILED
    except KeyboardInterrupt:
        return EXIT_INTERRUPTED


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG,
        description="READy reads documents aloud, answers spoken questions about them, then resumes.",
        epilog=_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")
    read = commands.add_parser("read", help="read the files aloud in the terminal, as one book")
    read.add_argument(
        "files", nargs="+", type=Path, metavar="FILE", help=f"a file to read ({', '.join(SUPPORTED_EXTENSIONS)})"
    )
    commands.add_parser("window", help="open the window and read the files chosen there")
    commands.add_parser("prefetch", help="download and verify the speech and search models ahead of time")
    return parser


def _problem_with(files: tuple[Path, ...]) -> str | None:
    """Why `files` cannot be read, checked before anything starts; None when they can."""
    for path in files:
        try:
            status = path.lstat()
        except FileNotFoundError:
            return f"{path}: no such file"
        except OSError as exc:
            return f"{path}: {exc.strerror}"
        if not stat.S_ISREG(status.st_mode):  # the converter does not follow a symbolic link either
            return f"{path}: not a regular file (a directory or a symbolic link?)"
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return f"{path}: unsupported type (READy reads {', '.join(SUPPORTED_EXTENSIONS)})"
        if not os.access(path, os.R_OK):
            return f"{path}: not readable"
    return None


def _read(files: tuple[Path, ...], err: TextIO) -> int:
    settings = Settings.from_env()
    # Textual reads the keys from the process's stdin, takes the size of the panels from its stdout
    # and draws on its stderr (its driver on macOS and Linux), whatever sys.stdin, sys.stdout and
    # sys.stderr were replaced with: a piped stdout would lay the panels out at 80x24
    if not all(_is_terminal(stream) for stream in (sys.__stdin__, sys.__stdout__, sys.__stderr__)):
        raise _Abort(f"read needs a terminal on stdin, stdout and stderr to show its panels (or try: {PROG} window)")
    with ExitStack() as stack:
        log = _prepare(stack, settings, err)
        from ready_agent.ui.terminal import TerminalUI  # Textual: only now

        return read_book(settings, TerminalUI(), files, log=log, err=err)


def _is_terminal(stream: TextIO | None) -> bool:
    try:
        return stream is not None and stream.isatty()
    except ValueError:  # closed
        return False


def _window(err: TextIO) -> int:
    settings = Settings.from_env()
    from tkinter import TclError  # Tkinter: only now

    from ready_agent.ui.window import Window

    try:
        window = Window()  # first: where no window can open, nothing else is worth doing
    except TclError as exc:
        raise _Abort(_no_window(exc)) from exc
    with ExitStack() as stack:
        log = _prepare(stack, settings, err)
        return open_window(settings, window, log=log, err=err)


def _no_window(exc: Exception) -> str:
    """Why Tk could not open a window (e.g. no display), in one line. Tk may name the display it
    could not reach: the value of $DISPLAY, which is not printed."""
    reason = str(exc) or type(exc).__name__
    display = os.environ.get("DISPLAY")
    if display:
        reason = reason.replace(display, "$DISPLAY")
    return f"cannot open a window: {reason}; try: {PROG} read FILE"


def _prepare(stack: ExitStack, settings: Settings, err: TextIO) -> Path:
    """Before a front-end shows: the private log opened (for as long as `stack`), and the models
    that are missing downloaded in view. Returns the log's path."""
    try:
        log = stack.enter_context(private_log(settings.cache_dir))
    except OSError as exc:
        raise _Abort(f"cannot open the private log under {settings.cache_dir}: {exc}") from exc
    fetch_missing_models(settings, err=err)
    _say(err, "starting (loading the voice and the speech recognition)...")
    return log


def read_book(
    settings: Settings,
    frontend: FrontEnd,
    files: tuple[Path, ...],
    *,
    log: Path,
    err: TextIO,
    parts: Parts | None = None,
) -> int:
    """Reads `files` as one book in `frontend`, with the event loop on this thread, which must be
    the main one (Ctrl-C is handled there); then tells the user on `err` what they must know."""
    stopping = _StoppingNotice(err, STOPPING_NOTICE_S)
    agent = _build(
        settings, frontend, files=files, handle_sigint=True, parts=parts, on_closed=stopping.front_end_closed
    )
    try:
        return asyncio.run(agent.runtime.run())
    except KeyboardInterrupt:  # before the front-end took Ctrl-C over, or after it closed: the runtime was cancelled
        return EXIT_INTERRUPTED
    finally:
        stopping.run_over()
        _tell(agent, log=log, err=err)


def open_window(
    settings: Settings, window: WindowFrontEnd, *, log: Path, err: TextIO, parts: Parts | None = None
) -> int:
    """Runs READy in `window`: Tk keeps the main thread (macOS requires it), and the runtime's event
    loop runs in a second thread. The window is shown once READy has started, so a start failure
    is told on `err` instead of leaving an idle window behind. A KeyboardInterrupt (a Ctrl-C the
    window does not handle) is raised once READy has stopped and what it must tell is told: main()
    returns 130 on it."""
    ready = threading.Event()
    agent = _build(settings, window, parts=parts, on_started=ready.set)

    async def run() -> int:
        try:
            return await agent.runtime.run()
        finally:
            ready.set()  # also when it could not start

    thread = _LoopThread(run())
    thread.start()
    stopping = _StoppingNotice(err, STOPPING_NOTICE_S)
    try:
        ready.wait()
        if agent.outcome.started:
            window.mainloop()
            stopping.front_end_closed()
        thread.wait()
    except BaseException:
        # Ctrl-C before the window took it over, or a second one in the window or after it
        # closed, or the window failed: the run is cancelled, and every worker's stop() runs
        stopping.front_end_closed()
        _cancel_until_over(thread)
        raise
    finally:
        stopping.run_over()
        _tell(agent, log=log, err=err)
    code = thread.result()
    return EXIT_INTERRUPTED if code is None else code


def _cancel_until_over(thread: _LoopThread) -> None:
    """Cancel the run and wait for it to end. Each further Ctrl-C cancels it again: a stop() that
    hangs is then given up, and the next worker's stop() still runs."""
    thread.cancel()
    while True:
        try:
            thread.wait()
            return
        except KeyboardInterrupt:
            thread.cancel()


def _build(settings: Settings, frontend: FrontEnd, **options: Any) -> Agent:
    from ready_agent.app import build_agent  # audio, models, the model client: only now

    try:
        return build_agent(settings, frontend, **options)
    except ValueError as exc:  # a component refused the settings
        raise ConfigError(f"the settings do not fit together: {exc}") from exc


def _tell(agent: Agent, *, log: Path, err: TextIO) -> None:
    """After the front-end has closed: why the run could not start, or the error that ended it.
    The machine's exit code says whether the run failed, also when a Ctrl-C then cut its shutdown
    short (the program exits with 130, and the failure is still told)."""
    outcome = agent.outcome
    if outcome.start_failure is not None:
        message = f"READy could not start: {outcome.start_failure}"
    elif agent.runtime.machine.exit_code == EXIT_FAILED:
        message = outcome.last_error or "READy stopped after an error"
    else:
        return
    _say(err, f"{message} (details in {log})")


class _StoppingNotice:
    """Once the front-end has closed, the run may still finish its work in flight (for up to the
    settings' shutdown_timeout_s) with nothing on screen: a terminal that looks hung. If that lasts
    `delay` seconds, the user is told why, once, on `err`; a run that ends sooner tells nothing."""

    def __init__(self, err: TextIO, delay: float) -> None:
        self._err = err
        self._lock = threading.Lock()
        self._timer = threading.Timer(delay, self._tell)
        self._timer.daemon = True  # never what keeps the process alive
        self._armed = False
        self._over = False

    def front_end_closed(self) -> None:
        """From any thread; only the first call counts."""
        with self._lock:
            if not (self._armed or self._over):
                self._armed = True
                self._timer.start()

    def run_over(self) -> None:
        """Nothing is told from now on. Once this returns, nothing is being told either: what the
        caller prints next comes after the notice."""
        with self._lock:
            self._over = True
        self._timer.cancel()

    def _tell(self) -> None:
        with self._lock:
            if not self._over:
                self._over = True
                _say(self._err, STOPPING)


class _LoopThread:
    """Runs a coroutine on an event loop of its own, in a second thread. cancel() may be called
    from any thread, at any time; result() is None when the coroutine was cancelled."""

    def __init__(self, coroutine: Coroutine[Any, Any, int]) -> None:
        self._coroutine = coroutine
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._task: asyncio.Task[int] | None = None
        self._cancelled = False
        self._result: int | None = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="ready-agent-loop")

    def start(self) -> None:
        self._thread.start()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._loop is not None and self._task is not None:
                self._loop.call_soon_threadsafe(self._task.cancel)

    def wait(self) -> None:
        self._thread.join()

    def result(self) -> int | None:
        """The coroutine's result, after wait(); its exception is raised here."""
        if self._error is not None:
            raise self._error
        return self._result

    def _run(self) -> None:
        try:
            self._result = asyncio.run(self._main())
        except asyncio.CancelledError:
            self._result = None
        except BaseException as exc:  # noqa: BLE001 - handed over to result(), on the caller's thread
            self._error = exc

    async def _main(self) -> int:
        with self._lock:
            self._loop, self._task = asyncio.get_running_loop(), asyncio.current_task()
            if self._cancelled:
                self._coroutine.close()
                raise asyncio.CancelledError
        try:
            return await self._coroutine
        finally:
            with self._lock:
                self._loop = self._task = None  # the loop closes next: nothing may be scheduled on it


def needed_models(settings: Settings) -> tuple[Model, ...]:
    """The models READy runs with these settings; the embedding model only for a retriever that
    uses it (not with READY_RETRIEVER=bm25)."""
    from ready_agent.rag.registry import uses_embedder  # imports fastembed: only now

    cache, variant, whisper, embedding = (
        settings.cache_dir,
        settings.tts_model,
        settings.whisper_model,
        settings.embedding_model,
    )
    models = [
        Model(
            f"the voice (Kokoro {variant})",
            lambda: has_kokoro(cache, variant),
            lambda fetch, progress: ensure_kokoro(cache, variant, fetch=fetch, progress=progress),
        ),
        Model(
            f"speech recognition (Whisper {whisper})",
            lambda: has_whisper(cache, whisper),
            lambda fetch, progress: ensure_whisper(cache, whisper, fetch=fetch, progress=progress),
        ),
    ]
    if uses_embedder(settings.retriever):
        models.append(
            Model(
                f"search (embeddings {embedding})",
                lambda: has_embedding_model(cache, embedding),
                lambda fetch, progress: ensure_embedding_model(cache, embedding, fetch=fetch, progress=progress),
            )
        )
    return tuple(models)


def prefetch(settings: Settings, *, err: TextIO, fetch: Fetch | None = None) -> int:
    """Downloads what is missing of every model READy needs and verifies them all, with progress on
    `err`, so that read and window never wait for a download. Raises ModelFileError."""
    fetch_models(needed_models(settings), err=err, fetch=fetch)
    _say(err, f"the models are ready in {settings.cache_dir}")
    return 0


def fetch_missing_models(settings: Settings, *, err: TextIO, fetch: Fetch | None = None) -> None:
    """Before a front-end takes the terminal: downloads the models that are not there yet, with
    progress on `err`, so that nothing downloads unseen behind the front-end."""
    missing = [model for model in needed_models(settings) if not model.present()]
    if missing:
        _say(err, f"a one-time download of the models READy needs (or run: {PROG} prefetch)")
        fetch_models(missing, err=err, fetch=fetch)


def fetch_models(models: Sequence[Model], *, err: TextIO, fetch: Fetch | None = None) -> None:
    for model in models:
        _say(err, f"checking {model.label}")
        progress = _ProgressLine(err)
        try:
            model.ensure(fetch, progress)
        finally:
            progress.end()


class _ProgressLine:
    """Download progress: one line rewritten in place on a terminal, else a line per file."""

    def __init__(self, stream: TextIO) -> None:
        self._stream = stream
        self._live = stream.isatty()
        self._shown: tuple[str, int] | None = None
        self._open = False  # a progress line awaits its end

    def __call__(self, name: str, received: int, expected: int) -> None:
        percent = 100 * received // expected if expected else 100
        if self._shown == (name, percent):
            return
        self._shown = (name, percent)
        done = received >= expected
        if self._live:
            self._stream.write(f"\r  {name}: {percent:3d}% of {expected / _MB:,.0f} MB")
            self._open = not done
            if done:
                self._stream.write("\n")
            self._stream.flush()
        elif done:
            print(f"  {name}: {expected / _MB:,.0f} MB downloaded", file=self._stream, flush=True)

    def end(self) -> None:
        """Ends a line left open by a download that stopped half way."""
        if self._open:
            self._stream.write("\n")
            self._open = False


def _say(err: TextIO, text: str) -> None:
    print(f"{PROG}: {safe(text)}", file=err, flush=True)
