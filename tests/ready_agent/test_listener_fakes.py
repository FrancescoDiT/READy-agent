"""Fakes shared by the listener tests (no test here): a microphone the test feeds, a VAD that calls
loud windows speech, a pass-through echo canceller, and audio "tapes" whose every sample says
where it comes from, so a test can check exactly which samples a capture returned."""

import math
from collections.abc import Callable
from typing import Final

import numpy as np
import numpy.typing as npt

from ready_agent.audio.listener import FRAME, BargeIn, Listener, ListenerTiming, MicrophoneError, Pcm
from ready_agent.audio.vad import SAMPLE_RATE, WINDOW

W: Final = WINDOW / SAMPLE_RATE  # one VAD window, in seconds (32 ms)

# in windows: verify 4, cooldown 4, pre-roll 2, end silence 5, at most 40, no speech 20, history 30
TIMING: Final = ListenerTiming(
    verify_s=4 * W,
    min_speech=0.5,
    cooldown_s=4 * W,
    preroll_s=2 * W,
    end_silence_s=5 * W,
    max_utterance_s=40 * W,
    no_speech_timeout_s=20 * W,
    history_s=30 * W,
    mute_check_s=0,
)


def tape(*parts: tuple[str, int]) -> Pcm:
    """("loud" | "quiet", windows) parts, one after the other. Sample i holds a value derived
    from i, so tape[a:b] names exactly the samples a capture should return."""
    kinds = np.concatenate([np.full(windows * WINDOW, kind == "loud") for kind, windows in parts])
    index = np.arange(len(kinds))
    return np.where(kinds, 8000 + index % 1000, 1 + index % 50).astype(np.int16)


def fed(windows: int) -> int:
    """How many samples Feeder.to(windows) has fed: whole 10 ms frames, just enough for the
    VAD to judge `windows` windows (and not one more)."""
    return math.ceil(windows * WINDOW / FRAME) * FRAME


class Feeder:
    """Plays a tape into a sink (the engine, or a fake microphone) up to a window boundary."""

    def __init__(self, samples: Pcm, sink: Callable[[Pcm], None]) -> None:
        self.samples = samples
        self._sink = sink
        self._at = 0

    def to(self, windows: int) -> None:
        end = fed(windows)
        if end > len(self.samples):
            raise AssertionError(f"the tape is too short to judge {windows} windows: lengthen its last part")
        for at in range(self._at, end, FRAME):
            self._sink(self.samples[at : at + FRAME])
        self._at = max(self._at, end)

    def pcm(self, start_window: int, end: int) -> bytes:
        """The capture of the tape from `start_window` to sample `end`, as the listener returns it."""
        return self.samples[start_window * WINDOW : end].astype("<i2").tobytes()


class LoudnessVad:
    """A VoiceDetector that calls a window speech when it is loud, and counts its calls."""

    threshold = 0.5

    def __init__(self, *, fail: bool = False) -> None:
        self.loads = 0
        self.resets = 0
        self._fail = fail

    def load(self) -> None:
        self.loads += 1

    def reset(self) -> None:
        self.resets += 1

    def process(self, window: npt.NDArray[np.float32]) -> float:
        if self._fail:
            raise RuntimeError("inference failed")
        return 0.9 if float(np.abs(window).mean()) > 0.1 else 0.1


class PassThroughCanceller:
    """An EchoCanceller that keeps the microphone as it is and records what the speaker played."""

    def __init__(self) -> None:
        self.delay_ms: int | None = None
        self.frames = 0
        self.far: list[tuple[Pcm, int]] = []

    def set_delay_ms(self, delay_ms: int) -> None:
        self.delay_ms = delay_ms

    def process(self, near: Pcm, far: Pcm, far_rate: int) -> Pcm:
        self.frames += 1
        self.far.append((far, far_rate))
        return near


class FakeMicrophone:
    """An AudioInput the test feeds from its own thread, as PortAudio's callback would."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, *, error: MicrophoneError | None = None) -> None:
        self.sample_rate = sample_rate
        self.latency_s = 0.02
        self.opened = 0
        self.closed = 0
        self._error = error
        self._on_block: Callable[[Pcm], None] | None = None
        self._on_stopped: Callable[[], None] | None = None

    def open(self, on_block: Callable[[Pcm], None], on_stopped: Callable[[], None]) -> None:
        if self._error is not None:
            raise self._error
        self.opened += 1
        self._on_block, self._on_stopped = on_block, on_stopped

    def close(self) -> None:
        self.closed += 1

    def feed(self, block: Pcm) -> None:
        if self._on_block is None:
            raise AssertionError("the microphone is not open")
        self._on_block(block)

    def stop_by_itself(self) -> None:
        if self._on_stopped is None:
            raise AssertionError("the microphone is not open")
        self._on_stopped()


class SpyListener(Listener):
    """A Listener on fakes that tells the test what its adapters asked of it."""

    def __init__(self, mic: FakeMicrophone, vad: LoudnessVad | None = None, *, stall_s: float = 2.0) -> None:
        super().__init__(
            mic,
            vad=vad if vad is not None else LoudnessVad(),
            canceller=PassThroughCanceller(),
            timing=TIMING,
            stall_s=stall_s,
        )
        self.barge_in_enabled: bool | None = None
        self.captures = 0  # capture() calls: each has queued its order when this counts it

    def open(
        self,
        *,
        on_barge_in: Callable[[BargeIn], None] | None = None,
        on_failure: Callable[[str], None] | None = None,
    ) -> None:
        self.barge_in_enabled = on_barge_in is not None
        super().open(on_barge_in=on_barge_in, on_failure=on_failure)

    async def capture(self) -> bytes | None:
        self.captures += 1
        return await super().capture()
