"""Text to speech: the Synthesizer the speaker uses, and its Kokoro implementation."""

import threading
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from kokoro_onnx import Kokoro

from ready_agent.audio.models import Fetch, ensure_kokoro

type Samples = npt.NDArray[np.float32]

KOKORO_SAMPLE_RATE: Final = 24_000


class Synthesizer(Protocol):
    """Turns one piece of text into mono float32 samples at `sample_rate`. synthesize() blocks
    (it runs the model): call it in a thread."""

    @property
    def sample_rate(self) -> int: ...

    def synthesize(self, text: str) -> Samples: ...


class KokoroSynthesizer:
    """Kokoro-82M through ONNX Runtime. Building one loads the model (about 0.3 s): do it in a
    thread. Syntheses run one at a time: the phonemizer and the model share state, and two at once
    would only compete for the same cores."""

    def __init__(self, model_path: Path, voices_path: Path, voice: str, speed: float, lang: str = "en-us") -> None:
        if not 0.5 <= speed <= 2.0:
            raise ValueError("speed must be between 0.5 and 2.0")
        self.sample_rate = KOKORO_SAMPLE_RATE
        self._kokoro = Kokoro(str(model_path), str(voices_path))
        if voice not in self._kokoro.get_voices():
            raise ValueError(f"{voice!r} is not a Kokoro voice: set READY_VOICE to one such as af_heart")
        self._voice = voice
        self._speed = speed
        self._lang = lang
        self._lock = threading.Lock()

    def synthesize(self, text: str) -> Samples:
        """The samples of `text`; none for text with nothing to pronounce (Kokoro would raise)."""
        with self._lock:
            phonemes = self._kokoro.tokenizer.phonemize(text, self._lang)
            if not phonemes:
                return np.zeros(0, dtype=np.float32)
            samples, rate = self._kokoro.create(
                phonemes, voice=self._voice, speed=self._speed, lang=self._lang, is_phonemes=True
            )
        if rate != self.sample_rate:
            raise RuntimeError(f"Kokoro produced {rate} Hz audio, expected {self.sample_rate} Hz")
        return np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)


def load_kokoro(
    cache_dir: Path, variant: str, voice: str, speed: float, *, fetch: Fetch | None = None
) -> KokoroSynthesizer:
    """Verify (or download) the model files of `variant`, then load them. Blocks: run it in a thread."""
    model_path, voices_path = ensure_kokoro(cache_dir, variant, fetch=fetch)
    return KokoroSynthesizer(model_path, voices_path, voice, speed)
