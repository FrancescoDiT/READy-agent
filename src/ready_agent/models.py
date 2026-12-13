"""The model files READy runs (Kokoro, Whisper, the embedding model): found in READy's cache, or
downloaded once, and verified before every use.

Every file is pinned by size and SHA-256 (Hugging Face files also by repository commit), so a
damaged, truncated or tampered file is refused instead of being loaded into ONNX Runtime or
CTranslate2. Everything here blocks (disk, network, hashing): call it in a thread."""

import hashlib
import http.client
import logging
import os
import stat
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Generator, Mapping
from contextlib import AbstractContextManager, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Final, Protocol
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)

KOKORO_RELEASE_URL: Final = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
HUGGING_FACE_URL: Final = "https://huggingface.co/{repo}/resolve/{revision}/{name}"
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


@dataclass(frozen=True, slots=True)
class Snapshot:
    """The files a model needs from a Hugging Face repository, at one commit (a branch can move)."""

    repo: str
    revision: str
    files: tuple[ModelFile, ...]


# The hashes are checked against those Hugging Face publishes (LFS sha256, git blob ids).
WHISPER_MODELS: Final[Mapping[str, Snapshot]] = {
    "small.en": Snapshot(
        "Systran/faster-whisper-small.en",
        "d1d751a5f8271d482d14ca55d9e2deeebbae577f",
        (
            ModelFile("config.json", 2_657, "666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae"),
            ModelFile("model.bin", 483_545_366, "62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a"),
            ModelFile("tokenizer.json", 2_128_466, "929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df"),
            ModelFile("vocabulary.txt", 422_309, "ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf"),
        ),
    ),
}
EMBEDDING_MODELS: Final[Mapping[str, Snapshot]] = {  # by fastembed's name for the model
    "BAAI/bge-small-en-v1.5": Snapshot(
        "Qdrant/bge-small-en-v1.5-onnx-Q",
        "aa8f8b060edb00e03bfdd08813a2949946c8ba55",
        (
            ModelFile("config.json", 706, "13582bcf2effc85b7bf3d3f5532e686bc1c9ce86bb009d10f0ec33cbe92299dd"),
            ModelFile(
                "model_optimized.onnx", 66_465_124, "51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431"
            ),
            ModelFile(
                "special_tokens_map.json", 695, "5d5b662e421ea9fac075174bb0688ee0d9431699900b90662acd44b2a350503a"
            ),
            ModelFile("tokenizer.json", 711_396, "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
            ModelFile(
                "tokenizer_config.json", 1_242, "0b29c7bfc889e53b36d9dd3e686dd4300f6525110eaa98c76a5dafceb2029f53"
            ),
        ),
    ),
}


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
    model = _kokoro_model(variant)
    directory = _kokoro_dir(cache_dir)
    get = fetch_https if fetch is None else fetch
    return (
        ensure_file(directory, model, KOKORO_RELEASE_URL + model.name, fetch=get, progress=progress),
        ensure_file(directory, KOKORO_VOICES, KOKORO_RELEASE_URL + KOKORO_VOICES.name, fetch=get, progress=progress),
    )


def ensure_whisper(cache_dir: Path, name: str, *, fetch: Fetch | None = None, progress: Progress | None = None) -> Path:
    """The directory of the Whisper model `name`, under cache_dir/whisper, every file verified."""
    return ensure_snapshot(
        _whisper_dir(cache_dir, name), _pinned("Whisper model", WHISPER_MODELS, name), fetch, progress
    )


def ensure_embedding_model(
    cache_dir: Path, name: str, *, fetch: Fetch | None = None, progress: Progress | None = None
) -> Path:
    """The directory of the embedding model `name`, under cache_dir/embeddings, every file verified."""
    return ensure_snapshot(
        _embedding_dir(cache_dir, name), _pinned("embedding model", EMBEDDING_MODELS, name), fetch, progress
    )


def ensure_snapshot(
    directory: Path, snapshot: Snapshot, fetch: Fetch | None = None, progress: Progress | None = None
) -> Path:
    """`directory`, holding every file of `snapshot`: the missing ones downloaded, all verified."""
    get = fetch_https if fetch is None else fetch
    for file in snapshot.files:
        url = HUGGING_FACE_URL.format(repo=snapshot.repo, revision=snapshot.revision, name=file.name)
        ensure_file(directory, file, url, fetch=get, progress=progress)
    return directory


def has_kokoro(cache_dir: Path, variant: str) -> bool:
    """Whether the files of the Kokoro `variant` are in the cache (a cheap check: see is_present)."""
    directory = _kokoro_dir(cache_dir)
    return all(is_present(directory, file) for file in (_kokoro_model(variant), KOKORO_VOICES))


def has_whisper(cache_dir: Path, name: str) -> bool:
    """Whether the files of the Whisper model `name` are in the cache (see is_present)."""
    snapshot = _pinned("Whisper model", WHISPER_MODELS, name)
    return all(is_present(_whisper_dir(cache_dir, name), file) for file in snapshot.files)


def has_embedding_model(cache_dir: Path, name: str) -> bool:
    """Whether the files of the embedding model `name` are in the cache (see is_present)."""
    snapshot = _pinned("embedding model", EMBEDDING_MODELS, name)
    return all(is_present(_embedding_dir(cache_dir, name), file) for file in snapshot.files)


def is_present(directory: Path, file: ModelFile) -> bool:
    """Whether `file` is in `directory` with its pinned size. It reads no content, so it can tell
    before READy starts whether a download is due; ensure_*() still verifies the SHA-256 before
    every use."""
    try:
        status = (directory / file.name).stat()
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size == file.size


def _kokoro_model(variant: str) -> ModelFile:
    model = KOKORO_MODELS.get(variant)
    if model is None:
        raise ValueError(f"unknown Kokoro variant {variant!r}: choose one of {', '.join(KOKORO_MODELS)}")
    return model


def _kokoro_dir(cache_dir: Path) -> Path:
    return cache_dir / "kokoro"


def _whisper_dir(cache_dir: Path, name: str) -> Path:
    return cache_dir / "whisper" / name


def _embedding_dir(cache_dir: Path, name: str) -> Path:
    return cache_dir / "embeddings" / name.replace("/", "--")


def _pinned(kind: str, table: Mapping[str, Snapshot], name: str) -> Snapshot:
    snapshot = table.get(name)
    if snapshot is None:
        raise ValueError(f"unknown {kind} {name!r}: choose one of {', '.join(table)}")
    return snapshot


def ensure_file(directory: Path, file: ModelFile, url: str, *, fetch: Fetch, progress: Progress | None = None) -> Path:
    """The path of `file` in `directory`, verified, downloading it from `url` if it is missing."""
    path = directory / file.name
    if path.exists():
        verify(path, file)
    else:
        with _saving(file, directory):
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
    with _saving(file, path.parent):
        descriptor, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{file.name}.", suffix=".part")
    temp = Path(temp_name)
    moved = False
    try:
        digest = hashlib.sha256()
        received = 0
        with os.fdopen(descriptor, "wb") as sink, closing(_received(file, url, fetch)) as chunks:
            for chunk in chunks:
                received += len(chunk)
                if received > file.size:
                    raise ModelFileError(f"The download of {file.name} is larger than expected: refused.")
                digest.update(chunk)
                with _saving(file, path.parent):
                    sink.write(chunk)
                if progress is not None:
                    progress(file.name, received, file.size)  # its own failure is raised as it is
            with _saving(file, path.parent):
                sink.flush()
                os.fsync(sink.fileno())
                sink.close()  # where a file system that defers its writes reports them
        if received != file.size or digest.hexdigest() != file.sha256:
            raise ModelFileError(f"The download of {file.name} does not match its pinned SHA-256: refused.")
        with _saving(file, path.parent):
            temp.replace(path)  # atomic within one directory
        moved = True
    finally:
        if not moved:
            temp.unlink(missing_ok=True)
    logger.info("Downloaded %s", file.name)


def _received(file: ModelFile, url: str, fetch: Fetch) -> Generator[bytes]:
    """The body of `url`, chunk by chunk. Only a failure of the connection or of the response
    (unreachable, reset, timed out, cut short) is the network's: what the caller does with a chunk
    runs outside this generator, so its own failure (saving it, showing progress) is never blamed
    on the network."""
    try:
        with fetch(url) as source:
            while chunk := source.read(_CHUNK):
                yield chunk
    except (OSError, http.client.HTTPException) as error:
        raise ModelFileError(
            f"Could not download {file.name} ({error}). Check the internet connection and try again."
        ) from error


@contextmanager
def _saving(file: ModelFile, directory: Path) -> Generator[None]:
    """Tell a local I/O error while saving `file` (a full disk or quota, a read-only or unwritable
    cache) for what it is, with the advice that fits it: the network is not to blame."""
    try:
        yield
    except OSError as error:
        raise ModelFileError(
            f"Could not save {file.name} in {directory} ({error}). "
            "Free some space there, or set READY_CACHE_DIR to a writable directory with room."
        ) from error


class _HttpsOnlyRedirects(urllib.request.HTTPRedirectHandler):
    """Follows redirects (GitHub and Hugging Face send files from another host), never to plain http."""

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
