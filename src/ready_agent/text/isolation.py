"""Running a function on untrusted bytes in a child process that can be stopped.

Parsing a PDF, Word or HTML file runs third-party code on input anyone can craft: a few hundred
kilobytes of PDF can inflate to gigabytes, or keep a parser busy for hours. In a thread that code
could be neither bounded nor stopped, and a thread that never ends also keeps the program from
exiting. In a child process it is bounded: the child is killed when it runs out of time, when its
resident memory passes a cap, and when the caller cancels or closes the runner. A fresh interpreter
is started for every run ("spawn"): the child shares nothing with the parent but the bytes it is
given and the one answer it sends back, whose size is bounded too."""

import contextlib
import logging
import multiprocessing
import os
import resource
import shutil
import subprocess
import sys
import threading
import time
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from functools import cache
from multiprocessing import resource_tracker
from multiprocessing.connection import Connection
from multiprocessing.context import SpawnProcess
from pathlib import Path
from typing import Final

POLL_S: Final = 0.2  # how often the parent checks the child's time, memory and cancellation
_REAP_S: Final = 1.0  # how long to wait for the exit code of a child that ended without an answer
_PS_TIMEOUT_S: Final = 5.0
_ORPHANED_EXIT: Final = 70
_MAX_DETAIL: Final = 100
_RESULT: Final = b"="  # an answer: this tag, then the result
_FAILURE: Final = b"!"  # an answer: this tag, then a Failure's value, ":" and the exception's type name

_log = logging.getLogger(__name__)


class Failure(Enum):
    """Why a run gave no result."""

    TIMEOUT = "timeout"  # the child ran out of time
    MEMORY = "memory"  # the child passed the memory cap
    TOO_LONG = "too long"  # the result would pass its bound
    FAILED = "failed"  # the function raised
    CRASHED = "crashed"  # the child ended without an answer, or answered what the parent cannot read
    CANCELLED = "cancelled"  # the caller cancelled the run, or closed the runner


# what a child may report about itself; the rest only the parent can tell
_REPORTED: Final = {failure.value: failure for failure in (Failure.MEMORY, Failure.TOO_LONG, Failure.FAILED)}


class ChildFailed(Exception):
    """A run gave no result. `detail` says more for the log (an exception's type, an exit code),
    never anything of the input."""

    def __init__(self, failure: Failure, detail: str = "") -> None:
        super().__init__(f"{failure.value} ({detail})" if detail else failure.value)
        self.failure = failure
        self.detail = detail


class OutputTooLong(Exception):
    """Raised by a function run in a child when its result would pass the bound: the run fails as
    TOO_LONG, which the caller can tell apart from a damaged input."""


@dataclass(frozen=True, slots=True)
class _ChildLimits:
    max_input_bytes: int
    max_result_bytes: int
    max_memory_bytes: int


class ChildRunner:
    """Runs `target(data)` in a fresh child process and returns its result, or raises ChildFailed.
    Several runs may go on at once, from several threads; close() kills them all.

    A spawned child imports the program's main module before it runs `target`, as multiprocessing
    does, so the program must start from a main module that does nothing on import: `python -m`
    with a package, or a script whose work is under `if __name__ == "__main__":`. Otherwise every
    child ends at once, and every run fails as CRASHED."""

    def __init__(
        self,
        *,
        timeout_s: float,
        max_memory_bytes: int,
        max_input_bytes: int,
        max_result_bytes: int,
        poll_s: float = POLL_S,
    ) -> None:
        if not min(timeout_s, max_memory_bytes, max_input_bytes, max_result_bytes, poll_s) > 0:
            raise ValueError("the timeout, the limits and the poll interval must be positive")
        self._timeout_s = timeout_s
        self._poll_s = poll_s
        self._limits = _ChildLimits(max_input_bytes, max_result_bytes, max_memory_bytes)
        self._context = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()  # guards _children, and close() against a start
        self._children: set[SpawnProcess] = set()
        self._closed = threading.Event()

    def run(self, target: Callable[[bytes], bytes], data: bytes, *, cancelled: threading.Event | None = None) -> bytes:
        """`target(data)`, computed in a child process. Blocking: run it in a thread. `target` must
        be importable by name (a module-level function, or a functools.partial of one), as the child
        imports it. Raises ChildFailed, as CANCELLED soon after `cancelled` is set, and ValueError
        if `data` is larger than max_input_bytes."""
        if len(data) > self._limits.max_input_bytes:
            raise ValueError("the input is larger than max_input_bytes")
        inbox, to_child = self._context.Pipe(duplex=False)
        from_child, outbox = self._context.Pipe(duplex=False)
        try:
            with inbox, outbox:  # the parent keeps only its own ends: a pipe breaks when the child ends
                child = self._start(target, inbox, outbox)
        except BaseException:
            to_child.close()
            from_child.close()
            raise
        with from_child, contextlib.closing(child):
            # the write blocks until the child reads, and meanwhile this thread watches the child
            sender = threading.Thread(target=_send, args=(to_child, data), name="ready-parse-input", daemon=True)
            try:
                sender.start()  # from now on the sender owns to_child
                message = self._wait(child, from_child, cancelled)
            finally:
                self._end(child)  # a sender still writing gets a broken pipe, and ends
                if sender.ident is None:
                    to_child.close()  # the sender never started
                else:
                    sender.join()
        return _answer(message)

    def start(self) -> None:
        """Start the helper process multiprocessing needs for every child it spawns: its resource
        tracker, launched once for the program, with the file descriptor of sys.stderr. Call it
        before a front-end replaces sys.stderr: Textual puts an object there whose descriptor is
        -1, and a tracker launched then fails every run ("bad value(s) in fds_to_keep")."""
        resource_tracker.ensure_running()

    def close(self) -> None:
        """Kill every child at work, and fail every later run as CANCELLED: the program is stopping."""
        with self._lock:
            self._closed.set()
            for child in self._children:
                child.kill()

    def _start(self, target: Callable[[bytes], bytes], inbox: Connection, outbox: Connection) -> SpawnProcess:
        child = self._context.Process(
            target=_child_main, args=(target, inbox, outbox, self._limits), name="ready-parse", daemon=True
        )
        with self._lock:
            if self._closed.is_set():
                raise ChildFailed(Failure.CANCELLED, "the runner is closed")
            try:
                child.start()
            except OSError as exc:
                raise ChildFailed(Failure.CRASHED, f"the child could not start: {type(exc).__name__}") from exc
            self._children.add(child)
        return child

    def _wait(self, child: SpawnProcess, from_child: Connection, cancelled: threading.Event | None) -> bytes:
        """The child's answer, once it comes; ChildFailed if the child is out of time or memory, is
        cancelled, or ends without one."""
        deadline = time.monotonic() + self._timeout_s
        while not from_child.poll(self._poll_s):  # an answer, or the end of the pipe: the child ended
            if self._closed.is_set() or (cancelled is not None and cancelled.is_set()):
                raise ChildFailed(Failure.CANCELLED)
            if time.monotonic() >= deadline:
                raise ChildFailed(Failure.TIMEOUT, f"over {self._timeout_s:g} s")
            resident = resident_bytes(child.pid) if child.pid is not None else None
            if resident is not None and resident > self._limits.max_memory_bytes:
                raise ChildFailed(Failure.MEMORY, f"{resident} bytes resident")
        try:
            return from_child.recv_bytes(len(_RESULT) + self._limits.max_result_bytes)
        except (EOFError, OSError) as exc:  # no answer, or one longer than any answer can be
            if self._closed.is_set():
                raise ChildFailed(Failure.CANCELLED) from exc  # close() killed it
            child.join(_REAP_S)
            raise ChildFailed(Failure.CRASHED, f"no answer, exit code {child.exitcode}") from exc

    def _end(self, child: SpawnProcess) -> None:
        with self._lock:
            self._children.discard(child)
            child.kill()  # nothing happens if it has ended
        child.join()


def resident_bytes(pid: int) -> int | None:
    """The resident memory of process `pid`, or None if it cannot be measured (the process has
    ended, or this system offers no way to tell)."""
    if sys.platform == "linux":
        try:
            pages = int(Path(f"/proc/{pid}/statm").read_text(encoding="ascii").split()[1])
        except OSError, ValueError, IndexError:
            return None
        return pages * os.sysconf("SC_PAGE_SIZE")
    return _ps_resident_bytes(pid)


def _ps_resident_bytes(pid: int) -> int | None:
    """Through ps(1), where there is no /proc (macOS): its rss column is in kilobytes."""
    ps = _ps_path()
    if ps is None:
        return None
    try:
        done = subprocess.run(
            [ps, "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=_PS_TIMEOUT_S, check=False
        )
        return int(done.stdout.strip()) * 1024
    except OSError, subprocess.TimeoutExpired, ValueError:  # ValueError: no output, the process has ended
        return None


@cache
def _ps_path() -> str | None:
    path = shutil.which("ps")
    if path is None:
        _log.warning("ps is not available: a child's memory is capped only where the system enforces limits")
    return path


def _send(to_child: Connection, data: bytes) -> None:
    # a child that ends before reading breaks the pipe: nothing to do, the caller reports how it ended
    with to_child, contextlib.suppress(OSError):
        to_child.send_bytes(data)


def _answer(message: bytes) -> bytes:
    """The result in the child's answer, or the failure it reports. Anything else is CRASHED: the
    parent trusts nothing in an answer but its tag, a known failure and a short printable detail."""
    tag, body = message[:1], message[1:]
    if tag == _RESULT:
        return body
    failure, detail = None, ""
    if tag == _FAILURE:
        code, _, detail = body.decode("ascii", errors="replace").partition(":")
        failure = _REPORTED.get(code)
    if failure is None:
        raise ChildFailed(Failure.CRASHED, "an answer the parent cannot read")
    raise ChildFailed(failure, "".join(ch if ch.isprintable() else "?" for ch in detail[:_MAX_DETAIL]))


def _child_main(target: Callable[[bytes], bytes], inbox: Connection, outbox: Connection, limits: _ChildLimits) -> None:
    """The child's whole life: cap its memory, read the input, run `target`, send one answer."""
    threading.Thread(target=_exit_with_parent, name="ready-parse-watchdog", daemon=True).start()
    _quiet()
    _cap_memory(limits.max_memory_bytes)
    with inbox:
        data = inbox.recv_bytes(limits.max_input_bytes)
    try:
        result = target(data)
        if len(result) > limits.max_result_bytes:
            raise OutputTooLong
        answer = _RESULT + result
    except OutputTooLong:
        answer = _failure(Failure.TOO_LONG)
    except MemoryError:
        answer = _failure(Failure.MEMORY)
    except Exception as exc:  # noqa: BLE001 - any failure of the parser is an answer, told by its type only
        answer = _failure(Failure.FAILED, type(exc).__name__)
    with outbox:
        outbox.send_bytes(answer)


def _failure(failure: Failure, detail: str = "") -> bytes:
    return _FAILURE + f"{failure.value}:{detail}".encode("ascii", errors="replace")


def _exit_with_parent() -> None:
    """End the child when the parent ends: a parent that crashed or was killed no longer enforces
    the timeout, and the child must not run on alone."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        parent.join()
        os._exit(_ORPHANED_EXIT)


def _quiet() -> None:
    """Silence the libraries' logging and warnings in the child: a parser describes what it could not
    parse, which may be the document's text, and that must not reach the terminal."""
    logging.disable(logging.CRITICAL)
    warnings.simplefilter("ignore")


def _cap_memory(max_bytes: int) -> None:
    """Where the system enforces it (Linux), the child's own limit on its data turns an allocation
    past the cap into a MemoryError. macOS refuses or ignores it: there the parent's watch is the
    cap. The address space is not limited: libraries such as ONNX Runtime reserve far more of it
    than they ever touch."""
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    with contextlib.suppress(ValueError, OSError):
        resource.setrlimit(
            resource.RLIMIT_DATA, (max_bytes if hard == resource.RLIM_INFINITY else min(max_bytes, hard), hard)
        )
