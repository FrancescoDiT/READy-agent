"""The session context every READy state shares: what is being read and where the reader is."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from base_agent.runtime import EXIT_FAILED, EXIT_OK
from ready_agent.text.book import Book

EXIT_INTERRUPTED: Final = 130  # 128 + SIGINT, the shell convention


class RunMode(StrEnum):
    CLI = "cli"  # every file of the command line as one book; the program ends with the reading
    WINDOW = "window"  # one file at a time from the picker; back to IDLE for the next one


class CaptureMode(StrEnum):
    PUSH_TO_TALK = "push_to_talk"  # Space starts a question (and ends it early)
    HANDS_FREE = "hands_free"  # speaking interrupts, with echo cancellation


@dataclass
class ReadingSession:
    """One object for the whole run, owned by the state machine (it survives every transition and
    every fall-back). The cursor `last_sentence` is the sentence to restart from: a new submission
    resets it, READING moves it to the sentence it is speaking, an interruption of READING or
    RESUMING sets it to the sentence at the speaker, and nothing else changes it. It lives in
    memory only."""

    run_mode: RunMode
    capture_mode: CaptureMode
    book: Book | None = None
    last_sentence: int = 0
    submitted: bool = False  # a reading was started in this run
    exit_code: int = EXIT_OK

    def begin(self) -> None:
        """A new submission: forget the previous book. Until the reading ends cleanly, the run
        counts as failed."""
        self.book = None
        self.last_sentence = 0
        self.submitted = True
        self.exit_code = EXIT_FAILED

    def end(self, *, failed: bool = False) -> None:
        """The reading is over: the book ended, the user stopped it, or it failed."""
        self.exit_code = EXIT_FAILED if failed else EXIT_OK

    def quit(self, *, interrupted: bool) -> None:
        """The user ends the program: a normal quit is a success, whatever was going on."""
        self.exit_code = EXIT_INTERRUPTED if interrupted else EXIT_OK

    @property
    def over(self) -> bool:
        """True when a CLI run has nothing left to do: its one reading is over."""
        return self.run_mode is RunMode.CLI and self.submitted
