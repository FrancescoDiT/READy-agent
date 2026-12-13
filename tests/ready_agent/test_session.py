"""The session context: the cursor, the book and the run's exit code."""

import unittest

from base_agent.runtime import EXIT_FAILED, EXIT_OK
from ready_agent.session import EXIT_INTERRUPTED, CaptureMode, ReadingSession, RunMode
from tests.ready_agent.fakes import BOOK


def session(run_mode: RunMode = RunMode.CLI) -> ReadingSession:
    return ReadingSession(run_mode=run_mode, capture_mode=CaptureMode.PUSH_TO_TALK)


class SessionTests(unittest.TestCase):
    def test_a_new_run_has_read_nothing(self) -> None:
        s = session()
        self.assertEqual((s.book, s.last_sentence, s.submitted, s.exit_code), (None, 0, False, EXIT_OK))
        self.assertFalse(s.over)

    def test_begin_forgets_the_previous_reading_and_counts_as_failed_until_it_ends(self) -> None:
        s = session()
        s.book, s.last_sentence, s.question = BOOK, 3, "why?"
        s.begin()
        self.assertEqual((s.book, s.last_sentence, s.question), (None, 0, None))
        self.assertEqual(s.exit_code, EXIT_FAILED)
        s.end()
        self.assertEqual(s.exit_code, EXIT_OK)
        s.end(failed=True)
        self.assertEqual(s.exit_code, EXIT_FAILED)

    def test_the_end_keeps_the_book_and_the_cursor(self) -> None:
        s = session()
        s.begin()
        s.book, s.last_sentence = BOOK, 2
        s.end()
        self.assertEqual((s.book, s.last_sentence), (BOOK, 2))

    def test_quit_is_a_success_unless_interrupted(self) -> None:
        s = session()
        s.begin()
        s.quit(interrupted=False)
        self.assertEqual(s.exit_code, EXIT_OK)
        s.quit(interrupted=True)
        self.assertEqual(s.exit_code, EXIT_INTERRUPTED)

    def test_only_a_command_line_run_is_over_after_its_reading(self) -> None:
        cli, window = session(RunMode.CLI), session(RunMode.WINDOW)
        for s in (cli, window):
            s.begin()
        self.assertTrue(cli.over)
        self.assertFalse(window.over)


if __name__ == "__main__":
    unittest.main()
