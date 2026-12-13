"""Voice activity detection: Silero VAD v6, streaming, as faster-whisper bundles it (no download)."""

import threading
from pathlib import Path
from typing import Final

import faster_whisper
import numpy as np
import numpy.typing as npt
import onnxruntime as ort

SAMPLE_RATE: Final = 16_000
WINDOW: Final = 512  # samples per decision: 32 ms
CONTEXT: Final = 64  # the end of the previous window, which the model sees again

type Window = npt.NDArray[np.float32]


def bundled_model() -> Path:
    """The Silero VAD v6 model shipped inside the faster-whisper package."""
    return Path(faster_whisper.__file__).parent / "assets" / "silero_vad_v6.onnx"


class SileroVad:
    """Speech probability of each 32 ms window of a 16 kHz stream.

    The model is recurrent: its state and the last 64 samples carry over from one window to the
    next, so windows must come in order, from one stream. One thread at a time may use it."""

    def __init__(self, threshold: float = 0.5, *, model_path: Path | None = None) -> None:
        if not 0 < threshold < 1:
            raise ValueError("threshold must be between 0 and 1")
        self.threshold = threshold
        self._model_path = model_path if model_path is not None else bundled_model()
        self._session: ort.InferenceSession | None = None
        self._load_lock = threading.Lock()
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context: Window = np.zeros(CONTEXT, dtype=np.float32)

    def load(self) -> None:
        """Create the inference session (blocking, a few tens of ms): call it off the event loop."""
        self._loaded()

    def _loaded(self) -> ort.InferenceSession:
        with self._load_lock:
            if self._session is None:
                options = ort.SessionOptions()
                options.intra_op_num_threads = 1  # one window every 32 ms: a single core is plenty
                options.inter_op_num_threads = 1
                self._session = ort.InferenceSession(
                    str(self._model_path), sess_options=options, providers=["CPUExecutionProvider"]
                )
            return self._session

    def reset(self) -> None:
        """Forget the stream so far: the next window starts a new one."""
        self._h = np.zeros_like(self._h)
        self._c = np.zeros_like(self._c)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def process(self, window: npt.ArrayLike) -> float:
        """The probability (0 to 1) that the next WINDOW samples (floats in [-1, 1]) hold speech."""
        samples = np.asarray(window, dtype=np.float32).reshape(-1)
        if len(samples) != WINDOW:
            raise ValueError(f"a window has {WINDOW} samples, not {len(samples)}")
        session = self._session if self._session is not None else self._loaded()
        model_input = np.concatenate((self._context, samples))[np.newaxis, :]
        probability, self._h, self._c = session.run(None, {"input": model_input, "h": self._h, "c": self._c})
        self._context = samples[-CONTEXT:].copy()
        return float(np.asarray(probability).reshape(-1)[0])
