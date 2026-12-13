"""Speech to text: one finished utterance in, its words out."""

import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
from faster_whisper import WhisperModel
from livekit import rtc

SAMPLE_RATE: Final = 16_000  # what Whisper listens at


class Transcriber(Protocol):
    def load(self) -> None:
        """Load the model (blocking): call it off the event loop."""
        ...

    def transcribe(self, audio: bytes, sample_rate: int) -> str:
        """The words of 16-bit little-endian mono PCM (blocking); "" when there are none."""
        ...


class WhisperTranscriber:
    """faster-whisper (CTranslate2) in English, greedy, one utterance at a time: a question of a
    few seconds takes about a second on a laptop CPU with small.en in int8.

    `locate_model` returns the model's directory with every file verified (models.ensure_whisper),
    and is called once, by the first load: faster-whisper itself never downloads anything. The VAD
    filter is off (the listener already cut the utterance) and so is conditioning on previous text
    (each utterance stands alone)."""

    def __init__(
        self,
        locate_model: Callable[[], Path],
        *,
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self._locate_model = locate_model
        self._device = device
        self._compute_type = compute_type
        self._model: WhisperModel | None = None
        self._lock = threading.Lock()  # one transcription at a time: they share the model

    def load(self) -> None:
        with self._lock:
            self._loaded()

    def transcribe(self, audio: bytes, sample_rate: int) -> str:
        samples = _as_whisper_input(audio, sample_rate)
        if not len(samples):
            return ""
        with self._lock:
            segments, _ = self._loaded().transcribe(
                samples, language="en", beam_size=1, vad_filter=False, condition_on_previous_text=False
            )
            return " ".join(segment.text.strip() for segment in segments).strip()  # decoding runs here

    def _loaded(self) -> WhisperModel:
        if self._model is None:
            self._model = WhisperModel(
                str(self._locate_model()),
                device=self._device,
                compute_type=self._compute_type,
                local_files_only=True,
            )
        return self._model


def _as_whisper_input(audio: bytes, sample_rate: int) -> npt.NDArray[np.float32]:
    """16-bit PCM at any rate to floats in [-1, 1] at 16 kHz."""
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if len(audio) % 2:
        raise ValueError("16-bit PCM has an even number of bytes")
    pcm = np.frombuffer(audio, dtype="<i2")
    if sample_rate != SAMPLE_RATE and len(pcm):
        resampler = rtc.AudioResampler(sample_rate, SAMPLE_RATE, num_channels=1, quality=rtc.AudioResamplerQuality.HIGH)
        frames = [*resampler.push(rtc.AudioFrame(pcm.tobytes(), sample_rate, 1, len(pcm))), *resampler.flush()]
        pcm = np.concatenate([np.frombuffer(frame.data, dtype=np.int16) for frame in frames]) if frames else pcm[:0]
    return pcm.astype(np.float32) / 32768.0
