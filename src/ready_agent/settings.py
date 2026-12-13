"""Configuration of READy, read once from the environment (READY_<FIELD>) by the entry point.

The OpenAI client reads OPENAI_API_KEY and OPENAI_BASE_URL itself; from_env() only checks them,
and never stores the key."""

import ipaddress
import math
import os
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from enum import StrEnum
from pathlib import Path
from typing import Final
from urllib.parse import urlsplit

from ready_agent.session import CaptureMode

ENV_PREFIX: Final = "READY_"
KOKORO_VARIANTS: Final = ("fp16", "int8", "fp32")
CHUNKERS: Final = ("sentence_window",)
RETRIEVERS: Final = ("hybrid_rrf", "bm25")  # bm25: the lexical half only, no embedding model


class ConfigError(ValueError):
    """The environment does not describe a usable configuration."""


def default_cache_dir(environ: Mapping[str, str] = os.environ) -> Path:
    base = environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "ready-agent"


@dataclass(frozen=True, slots=True)
class Settings:
    """Every field can be set with the environment variable READY_<FIELD NAME IN UPPER CASE>."""

    # answers
    model: str = "gpt-4o-mini"  # OpenAI shuts it down on 2027-01-14: change it here
    max_completion_tokens: int = 200  # a short spoken answer
    call_timeout_s: float = 30.0  # one model call, SDK retries included
    max_retries: int = 2
    turn_timeout_s: float = 90.0  # default budget of a turn; longer than a model call
    max_question_chars: int = 2_000
    # retrieval
    chunker: str = "sentence_window"
    retriever: str = "hybrid_rrf"
    top_k: int = 4
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # speech out
    tts_model: str = "fp16"
    voice: str = "af_heart"
    speed: float = 1.0
    output_device: str | None = None  # None: the system default
    # speech in
    capture_mode: CaptureMode = CaptureMode.PUSH_TO_TALK
    input_device: str | None = None
    whisper_model: str = "small.en"
    vad_threshold: float = 0.5
    barge_in_verify_s: float = 0.4
    preroll_s: float = 0.3
    end_silence_s: float = 0.8
    max_utterance_s: float = 15.0
    no_speech_timeout_s: float = 8.0
    # files
    max_file_mb: float = 50.0
    cache_dir: Path = field(default_factory=default_cache_dir)

    def __post_init__(self) -> None:
        for name in ("model", "voice", "whisper_model", "embedding_model"):
            if not getattr(self, name).strip():
                raise ConfigError(f"{name} must not be empty")
        for name in ("max_completion_tokens", "max_question_chars", "top_k"):
            if getattr(self, name) < 1:
                raise ConfigError(f"{name} must be positive")
        if self.max_retries < 0:
            raise ConfigError("max_retries must not be negative")
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, float) and not (math.isfinite(value) and value > 0):
                raise ConfigError(f"{f.name} must be a positive number")  # "nan" parses as a float
        if self.turn_timeout_s <= self.call_timeout_s:
            raise ConfigError("turn_timeout_s must be longer than call_timeout_s, or slow but valid calls are cut")
        if not 0.5 <= self.speed <= 2.0:
            raise ConfigError("speed must be between 0.5 and 2.0")
        if not 0 < self.vad_threshold < 1:
            raise ConfigError("vad_threshold must be between 0 and 1")
        if self.no_speech_timeout_s <= self.end_silence_s or self.max_utterance_s <= self.end_silence_s:
            raise ConfigError("no_speech_timeout_s and max_utterance_s must be longer than end_silence_s")
        _check_choice("tts_model", self.tts_model, KOKORO_VARIANTS)
        _check_choice("chunker", self.chunker, CHUNKERS)
        _check_choice("retriever", self.retriever, RETRIEVERS)

    @property
    def shutdown_timeout_s(self) -> float:
        """How long the work in flight may take at exit: never shorter than a turn."""
        return self.turn_timeout_s + 5.0

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> Settings:
        check_openai_env(environ)
        hints = typing.get_type_hints(cls)
        values: dict[str, object] = {}
        for f in fields(cls):
            raw = environ.get(ENV_PREFIX + f.name.upper())
            if raw is not None:
                values[f.name] = _convert(f.name, raw.strip(), hints[f.name])
        if "cache_dir" not in values:
            values["cache_dir"] = default_cache_dir(environ)
        return cls(**values)  # ty: ignore[invalid-argument-type]


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise ConfigError(f"{name} must be one of {', '.join(choices)}, not {value!r}")


def _convert(name: str, raw: str, hint: object) -> object:
    variable = ENV_PREFIX + name.upper()
    if isinstance(hint, types.UnionType):  # X | None: an empty value means None
        if not raw:
            return None
        (hint,) = (arg for arg in typing.get_args(hint) if arg is not type(None))
    try:
        if isinstance(hint, type) and issubclass(hint, StrEnum):
            return hint(raw)
        if hint is Path:
            return Path(raw).expanduser()
        if hint is int:
            return int(raw)
        if hint is float:
            return float(raw)
        if hint is str:
            return raw
    except ValueError:
        raise ConfigError(f"{variable} has an invalid value {raw!r}") from None
    raise TypeError(f"no parser for the type of {name}: {hint!r}")  # a programming error


def check_openai_env(environ: Mapping[str, str]) -> None:
    """Fail fast, before anything starts, on a configuration that cannot work or is unsafe."""
    if not environ.get("OPENAI_API_KEY", "").strip():
        raise ConfigError("OPENAI_API_KEY is not set")
    base_url = environ.get("OPENAI_BASE_URL")
    if base_url is None:
        return
    parts = urlsplit(base_url)
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and _is_loopback(parts.hostname):
        return  # a local proxy or test server
    # the API key travels in every request: never send it in clear text over the network
    raise ConfigError("OPENAI_BASE_URL must be an https:// URL (plain http is allowed only for localhost)")


def _is_loopback(host: str | None) -> bool:
    if host == "localhost":
        return True
    try:
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
