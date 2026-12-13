"""The Kokoro model files: found in the cache, or downloaded once, and verified before every use.

Every file is pinned by size and SHA-256, so a damaged, truncated or tampered file is refused
instead of being loaded into ONNX Runtime. Everything here blocks (disk, network, hashing): call
it in a thread."""

import hashlib
import http.client
import logging
import os
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final, Protocol
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

KOKORO_RELEASE_URL: Final = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
DOWNLOAD_TIMEOUT_S: Final = 30.0  # per network operation, not for the whole file
_CHUNK: Final = 1 << 20


class ModelFileError(RuntimeError):
    """A model file is missing and cannot be downloaded, or does not match its pinned hash."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    name: str
    size: int  # bytes
    sha256: str


KOKORO_MODELS: Final[Mapping[str, ModelFile]] = {
    "fp16": ModelFile(
        "kokoro-v1.0.fp16.onnx", 177_464_787, "c1610a859f3bdea01107e73e50100685af38fff88f5cd8e5c56df109ec880204"
    ),
    "int8": ModelFile(
        "kokoro-v1.0.int8.onnx", 92_361_271, "6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb"
    ),
}
KOKORO_VOICES: Final = ModelFile(
    "voices-v1.0.bin", 28_214_398, "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d"
)


class Stream(Protocol):
    """A readable byte stream, such as an HTTP response."""

    def read(self, size: int, /) -> bytes: ...


type Fetch = Callable[[str], AbstractContextManager[Stream]]
type Progress = Callable[[str, int, int], None]  # (file name, bytes received, bytes expected)


def ensure_kokoro(
    cache_dir: Path, variant: str, *, fetch: Fetch | None = None, progress: Progress | None = None
) -> tuple[Path, Path]:
    """(model path, voices path) of the Kokoro `variant` ("fp16" or "int8"), under cache_dir/kokoro.
    A file that is missing is downloaded; one that is present is verified every time."""
    model = KOKORO_MODELS.get(variant)
    if model is None:
        raise ValueError(f"unknown Kokoro variant {variant!r}: choose one of {', '.join(KOKORO_MODELS)}")
    directory = cache_dir / "kokoro"
    get = fetch_https if fetch is None else fetch
    return (
        ensure_file(directory, model, KOKORO_RELEASE_URL + model.name, fetch=get, progress=progress),
        ensure_file(directory, KOKORO_VOICES, KOKORO_RELEASE_URL + KOKORO_VOICES.name, fetch=get, progress=progress),
    )


def ensure_file(directory: Path, file: ModelFile, url: str, *, fetch: Fetch, progress: Progress | None = None) -> Path:
    """The path of `file` in `directory`, verified, downloading it from `url` if it is missing."""
    path = directory / file.name
    if path.exists():
        verify(path, file)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        _download(url, path, file, fetch, progress)
    return path


def verify(path: Path, file: ModelFile) -> None:
    """Refuse a file whose size or SHA-256 is not the pinned one."""
    with path.open("rb") as stream:
        matches = os.fstat(stream.fileno()).st_size == file.size and (
            hashlib.file_digest(stream, "sha256").hexdigest() == file.sha256
        )
    if not matches:
        raise ModelFileError(
            f"{path} is damaged or was changed (it does not match its pinned SHA-256). "
            "Delete it and start READy again to download it."
        )


def _download(url: str, path: Path, file: ModelFile, fetch: Fetch, progress: Progress | None) -> None:
    """Stream `url` into a temporary file next to `path`, hashing as it goes, and move it into
    place only if it matches: `path` never holds a partial or unverified file."""
    logger.info("Downloading %s (%d MB)", file.name, file.size // 1_000_000)
    descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{file.name}.", suffix=".part")
    temp = Path(temp_name)
    moved = False
    try:
        digest = hashlib.sha256()
        received = 0
        with os.fdopen(descriptor, "wb") as sink, fetch(url) as source:
            while chunk := source.read(_CHUNK):
                received += len(chunk)
                if received > file.size:
                    raise ModelFileError(f"The download of {file.name} is larger than expected: refused.")
                digest.update(chunk)
                sink.write(chunk)
                if progress is not None:
                    progress(file.name, received, file.size)
            sink.flush()
            os.fsync(sink.fileno())
        if received != file.size or digest.hexdigest() != file.sha256:
            raise ModelFileError(f"The download of {file.name} does not match its pinned SHA-256: refused.")
        temp.replace(path)  # atomic within one directory
        moved = True
    except (OSError, http.client.HTTPException) as error:
        raise ModelFileError(
            f"Could not download {file.name} ({error}). Check the internet connection and try again."
        ) from error
    finally:
        if not moved:
            temp.unlink(missing_ok=True)
    logger.info("Downloaded %s", file.name)


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects (GitHub sends release files from another host) but never to plain http."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if urlsplit(newurl).scheme != "https":
            raise urllib.error.URLError("refused a redirect to a non-https URL")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_https(url: str) -> AbstractContextManager[Stream]:
    """Open `url` for reading, over HTTPS only, with a timeout on every network operation."""
    if urlsplit(url).scheme != "https":
        raise ValueError("model files are downloaded over https only")
    opener = urllib.request.build_opener(_HttpsOnlyRedirects())
    return opener.open(url, timeout=DOWNLOAD_TIMEOUT_S)
