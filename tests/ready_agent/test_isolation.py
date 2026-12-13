"""Unit tests of ChildRunner: a function run in a child process that is bounded in time and memory,
can be cancelled, and whose answer is checked."""

import multiprocessing
import os
import subprocess
import sys
import textwrap
import threading
import time
import unittest
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Final

from ready_agent.text.isolation import ChildFailed, ChildRunner, Failure, OutputTooLong, _answer, resident_bytes

PROMPT_S: Final = 5.0  # a stopped run ends well within this, whatever the machine
_MB: Final = 1024 * 1024
_ROOT: Final = Path(__file__).resolve().parents[2]  # the repository, from which tests import
# A fresh interpreter, where multiprocessing has started nothing yet: a front-end takes sys.stderr
# over as Textual does (with no file descriptor), then a child runs. {start} is a statement.
_FRONT_END_TAKES_STDERR: Final = textwrap.dedent(
    """
    import sys
    from tests.ready_agent.test_isolation import runner, shout

    class Captured:  # Textual's stand-in for sys.stderr
        def write(self, text): return len(text)
        def flush(self): pass
        def fileno(self): return -1

    children = runner()
    {start}
    sys.stderr = Captured()
    try:
        print(children.run(shout, b"read").decode())
    except Exception as exc:
        print(type(exc).__name__, exc)
    """
)


# The functions a child runs: the child imports them from this module by name.
def shout(data: bytes) -> bytes:
    return data.upper()


def sleep(data: bytes) -> bytes:
    time.sleep(60)
    return data


def hold(data: bytes, *, megabytes: int) -> bytes:
    block = b"x" * (megabytes * _MB)  # written, so resident
    time.sleep(60)
    return block[:1]


def fail(data: bytes) -> bytes:
    raise ValueError(data.decode())


def die(data: bytes) -> bytes:
    os._exit(3)


def refuse(data: bytes) -> bytes:
    raise OutputTooLong


def runner(
    *,
    timeout_s: float = 30.0,
    max_memory_bytes: int = 1024 * _MB,
    max_input_bytes: int = 8 * _MB,
    max_result_bytes: int = 8 * _MB,
) -> ChildRunner:
    return ChildRunner(
        timeout_s=timeout_s,
        max_memory_bytes=max_memory_bytes,
        max_input_bytes=max_input_bytes,
        max_result_bytes=max_result_bytes,
    )


class ChildRunnerTests(unittest.TestCase):
    def tearDown(self) -> None:
        self.assertEqual(multiprocessing.active_children(), [])  # no child outlives its run

    def failure(
        self,
        run: ChildRunner,
        target: Callable[[bytes], bytes],
        data: bytes = b"",
        *,
        cancelled: threading.Event | None = None,
    ) -> ChildFailed:
        started = time.monotonic()
        with self.assertRaises(ChildFailed) as caught:
            run.run(target, data, cancelled=cancelled)
        self.assertLess(time.monotonic() - started, PROMPT_S)
        return caught.exception

    def test_the_result_comes_back_even_for_an_input_larger_than_a_pipe_buffer(self) -> None:
        data = b"ab" * (2 * _MB)
        self.assertEqual(runner().run(shout, data), b"AB" * (2 * _MB))

    def test_a_child_out_of_time_is_killed(self) -> None:
        self.assertIs(self.failure(runner(timeout_s=0.5), sleep).failure, Failure.TIMEOUT)

    def test_a_child_over_the_memory_cap_is_killed(self) -> None:
        caught = self.failure(runner(max_memory_bytes=128 * _MB), partial(hold, megabytes=512))
        self.assertIs(caught.failure, Failure.MEMORY)

    def test_setting_cancelled_stops_the_run(self) -> None:
        cancelled = threading.Event()
        threading.Timer(0.3, cancelled.set).start()
        self.assertIs(self.failure(runner(), sleep, cancelled=cancelled).failure, Failure.CANCELLED)

    def test_close_stops_the_runs_at_work_and_refuses_later_ones(self) -> None:
        run = runner()
        threading.Timer(0.3, run.close).start()
        self.assertIs(self.failure(run, sleep).failure, Failure.CANCELLED)
        self.assertIs(self.failure(run, shout).failure, Failure.CANCELLED)

    def test_an_exception_is_reported_by_its_type_without_its_message(self) -> None:
        caught = self.failure(runner(), fail, b"secret words")
        self.assertEqual((caught.failure, caught.detail), (Failure.FAILED, "ValueError"))
        self.assertNotIn("secret", str(caught))

    def test_a_child_that_dies_without_an_answer_has_crashed(self) -> None:
        caught = self.failure(runner(), die)
        self.assertIs(caught.failure, Failure.CRASHED)
        self.assertIn("exit code 3", caught.detail)

    def test_a_result_over_its_bound_is_too_long(self) -> None:
        self.assertIs(self.failure(runner(max_result_bytes=10), shout, b"x" * 11).failure, Failure.TOO_LONG)
        self.assertIs(self.failure(runner(), refuse).failure, Failure.TOO_LONG)

    def test_children_start_after_a_front_end_took_stderr_over_once_the_runner_started(self) -> None:
        for start, expected in (("children.start()", "READ"), ("pass", "ValueError bad value(s) in fds_to_keep")):
            with self.subTest(start=start):
                script = _FRONT_END_TAKES_STDERR.format(start=start)
                done = subprocess.run(
                    [sys.executable, "-c", script], cwd=_ROOT, capture_output=True, text=True, timeout=60, check=True
                )
                self.assertEqual(done.stdout.strip(), expected)

    def test_an_input_over_its_bound_is_refused_before_any_child_starts(self) -> None:
        with self.assertRaises(ValueError):
            runner(max_input_bytes=4).run(shout, b"12345")


class AnswerTests(unittest.TestCase):
    def test_a_result_and_the_failures_a_child_may_report_are_read(self) -> None:
        self.assertEqual(_answer(b"=text"), b"text")
        with self.assertRaises(ChildFailed) as caught:
            _answer(b"!too long:")
        self.assertIs(caught.exception.failure, Failure.TOO_LONG)

    def test_anything_else_is_a_crash(self) -> None:
        for junk in (b"", b"?text", b"!cancelled:", b"!timeout:", b"!no such failure"):
            with self.subTest(junk), self.assertRaises(ChildFailed) as caught:
                _answer(junk)
            self.assertIs(caught.exception.failure, Failure.CRASHED)

    def test_the_detail_is_short_and_printable(self) -> None:
        with self.assertRaises(ChildFailed) as caught:
            _answer(b"!failed:\x1b[31m" + b"x" * 500)
        self.assertEqual(caught.exception.detail, "?[31m" + "x" * 95)


class ResidentBytesTests(unittest.TestCase):
    def test_the_memory_of_a_live_process_is_measured(self) -> None:
        resident = resident_bytes(os.getpid())
        self.assertIsNotNone(resident)
        self.assertGreater(resident or 0, _MB)


if __name__ == "__main__":
    unittest.main()
