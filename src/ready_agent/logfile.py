"""READy's private log: one file under the cache directory, for the user's eyes only.

The log holds what the user said and asked and what the model answered, so its directory is 0700
and the file 0600 (an existing file's mode is fixed), and the file is opened without following a
symbolic link, so another program cannot point it elsewhere. It keeps the latest run only: each run
starts it afresh, so nobody's words are kept longer than they help. Every record is cleaned of
control characters, so reading the log in a terminal is safe.

It is the file users are told to read, and to share, when a run fails: the OpenAI settings never
reach it. Only READy's own loggers write their INFO records to it (httpx's, for one, names each
request's full URL, with any credentials of OPENAI_BASE_URL), and the API key, the base URL and its
password are hidden in whatever else gets in: a library's warning, an error, a traceback."""

import logging
import os
import stat
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Final, TextIO
from urllib.parse import unquote, urlsplit

from base_agent.workers.react.log.logger_worker import safe

LOG_DIR: Final = "logs"
LOG_FILE: Final = "ready-agent.log"
FORMAT: Final = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"
OWN_LOGGERS: Final = ("ready_agent", "base_agent")  # READy's modules log under their own name
REDACTED: Final = "<redacted>"
# A shorter value is no secret worth the name (a local server's key is often "x"), and hiding it
# would hide every word it is part of.
_MIN_SECRET: Final = 4
_DIR_MODE: Final = 0o700
_FILE_MODE: Final = 0o600
# O_NONBLOCK: a FIFO planted in place of the file fails at once instead of blocking the start
_OPEN_FLAGS: Final = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC


def log_path(cache_dir: Path) -> Path:
    return cache_dir / LOG_DIR / LOG_FILE


def secrets_of(environ: Mapping[str, str]) -> tuple[str, ...]:
    """What the log must never show, longest first so that a secret is hidden whole before a part
    of it: the API key, the base URL, and the password the URL may carry, as written and decoded."""
    base_url = environ.get("OPENAI_BASE_URL", "").strip()
    found = {environ.get("OPENAI_API_KEY", "").strip(), base_url}
    try:
        password = urlsplit(base_url).password
    except ValueError:  # a malformed URL: hidden whole, as written
        password = None
    if password:
        found |= {password, unquote(password)}
    return tuple(sorted((value for value in found if len(value) >= _MIN_SECRET), key=len, reverse=True))


class _InertFormatter(logging.Formatter):
    """Hides `secrets` and shows the control characters of a formatted record (from a transcript, a
    document, a library's error) as escapes; newlines are kept for tracebacks."""

    def __init__(self, fmt: str, secrets: tuple[str, ...]) -> None:
        super().__init__(fmt)
        self._secrets = secrets

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        for secret in self._secrets:
            text = text.replace(secret, REDACTED)
        return safe(text, keep_newlines=True)


def _admitted(record: logging.LogRecord) -> bool:
    """Below WARNING, only READy's own records: whatever level a library's logger was given (by
    the root's, or by a switch such as OPENAI_LOG), its INFO and DEBUG stay out."""
    return record.levelno >= logging.WARNING or any(
        record.name == name or record.name.startswith(f"{name}.") for name in OWN_LOGGERS
    )


@contextmanager
def private_log(
    cache_dir: Path, *, level: int = logging.INFO, environ: Mapping[str, str] = os.environ
) -> Generator[Path]:
    """While open, READy's own log records at `level` or above, and every library's warnings and
    errors (Python's warnings included), go to the private log file (whose path it yields), with
    the OpenAI secrets of `environ` hidden, and to no console: a front-end owns the terminal. The
    root logger's level is left as it is. Raises OSError when the file cannot be opened safely."""
    stream = _open_private(log_path(cache_dir))
    handler = logging.StreamHandler(stream)
    handler.setFormatter(_InertFormatter(FORMAT, secrets_of(environ)))
    handler.addFilter(_admitted)
    own = [logging.getLogger(name) for name in OWN_LOGGERS]
    previous_levels = [logger.level for logger in own]
    root = logging.getLogger()
    root.addHandler(handler)
    for logger in own:
        logger.setLevel(level)
    logging.captureWarnings(True)
    try:
        yield log_path(cache_dir)
    finally:
        logging.captureWarnings(False)
        for logger, previous in zip(own, previous_levels, strict=True):
            logger.setLevel(previous)
        root.removeHandler(handler)
        handler.close()
        stream.close()


def _open_private(path: Path) -> TextIO:
    directory = path.parent
    directory.mkdir(mode=_DIR_MODE, parents=True, exist_ok=True)
    status = directory.lstat()
    if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid():
        raise PermissionError(f"{directory} is not a directory of this user: refusing to keep the log there")
    if stat.S_IMODE(status.st_mode) != _DIR_MODE:
        os.chmod(directory, _DIR_MODE)
    descriptor = os.open(path, _OPEN_FLAGS, _FILE_MODE)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise PermissionError(f"{path} is not a regular file: refusing to write the log there")
        os.fchmod(descriptor, _FILE_MODE)  # the file may have been there with another mode
        return os.fdopen(descriptor, "w", encoding="utf-8", errors="backslashreplace")
    except BaseException:
        os.close(descriptor)
        raise
