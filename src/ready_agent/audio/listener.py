"""The listener: the microphone, echo cancellation, voice activity, barge-in and utterance capture.

One Listener serves the whole app (the barge-in worker opens it, the utterance worker captures
with it). Its audio never touches the event loop: PortAudio's callback only queues each 10 ms
block, with what the speaker played while it was recorded, and the listener's own thread cleans it
(echo cancellation against that), runs the VAD and decides. Captures come back to asyncio as
thread-safe futures, barge-in signals as callbacks from that thread. The decisions count time in
samples heard, not wall time, so the same audio always gives the same decisions. Only a device
that stops delivering blocks at all is noticed on the wall clock."""

import asyncio
import concurrent.futures
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, Final, Protocol

import numpy as np
import numpy.typing as npt
import sounddevice as sd
from livekit import rtc

from ready_agent.audio.echo import EchoReference, Samples
from ready_agent.audio.vad import SAMPLE_RATE, WINDOW

FRAME: Final = SAMPLE_RATE // 100  # 10 ms: the unit of the echo canceller
MAX_FAR_BACKLOG_S: Final = 0.04  # two of the speaker's 20 ms blocks: its normal lead over the microphone
MIC_UNAVAILABLE: Final = (
    "Microphone not available: allow your terminal in System Settings > Privacy & Security > Microphone"
)
MIC_STOPPED: Final = "The microphone stopped: check that it is connected, then restart READy"
MIC_OFF: Final = "The microphone is off: use the keys"
# A stall is confirmed by one more wait this long. When the whole process was held up (stopped, or
# a native call kept the GIL), the listener's thread may run again before PortAudio's callback does.
_STALL_RECHECK_S: Final = 0.1

_log = logging.getLogger(__name__)

type Pcm = npt.NDArray[np.int16]
type Capture = concurrent.futures.Future[bytes | None]

_EMPTY: Final[Pcm] = np.zeros(0, dtype=np.int16)


class MicrophoneError(Exception):
    """The microphone cannot be used. The message is meant for the user."""


class BargeIn(StrEnum):
    """What the listener heard over the narration. Every SUSPECTED is followed by exactly one
    DETECTED or CLEARED, so a speaker paused on a suspicion is never left paused."""

    SUSPECTED = "suspected"
    DETECTED = "detected"
    CLEARED = "cleared"


class AudioInput(Protocol):
    """A capture device that delivers mono 16-bit blocks from its own thread."""

    @property
    def sample_rate(self) -> int:
        """The rate of the blocks, already right when the first block is delivered."""
        ...

    @property
    def latency_s(self) -> float: ...

    def open(self, on_block: Callable[[Pcm], None], on_stopped: Callable[[], None]) -> None:
        """Start delivering blocks; `on_stopped` is called if the device stops by itself. Raises
        MicrophoneError when the device cannot be used."""
        ...

    def close(self) -> None:
        """Stop delivering blocks. Safe to call more than once, and when open() failed."""
        ...


class EchoCanceller(Protocol):
    def set_delay_ms(self, delay_ms: int) -> None:
        """How late the echo reaches the microphone after the speaker was handed it (a hint)."""
        ...

    def process(self, near: Pcm, far: Pcm, far_rate: int) -> Pcm:
        """Clean one 10 ms frame of the microphone (16 kHz) given the 10 ms the speaker played
        meanwhile (`far`, at `far_rate`)."""
        ...


class VoiceDetector(Protocol):
    threshold: float  # a window whose probability reaches it holds speech

    def load(self) -> None: ...

    def reset(self) -> None: ...

    def process(self, window: npt.NDArray[np.float32]) -> float:
        """The speech probability of the next WINDOW samples at 16 kHz."""
        ...


@dataclass(frozen=True, slots=True)
class ListenerTiming:
    """How the listener decides, in seconds of audio."""

    verify_s: float = 0.4  # how long a suspected barge-in is verified
    min_speech: float = 0.5  # the share of the verified windows that must hold speech
    cooldown_s: float = 0.5  # after a suspicion turned out to be noise, before the next one
    preroll_s: float = 0.3  # audio kept before the onset of an utterance
    end_silence_s: float = 0.8  # silence that ends an utterance
    max_utterance_s: float = 15.0
    no_speech_timeout_s: float = 8.0  # a capture with no speech this long returns None
    history_s: float = 3.0  # audio kept for the pre-roll and for speech already going on
    mute_check_s: float = 2.0  # pure digital silence this long means no permission (0: no check)

    def __post_init__(self) -> None:
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in ("cooldown_s", "preroll_s", "mute_check_s"):
                if value < 0:
                    raise ValueError(f"{f.name} must not be negative")
            elif not value > 0:
                raise ValueError(f"{f.name} must be positive")
        if self.min_speech > 1:
            raise ValueError("min_speech is a share: at most 1")
        if self.history_s <= self.preroll_s + self.verify_s:
            raise ValueError("history_s must hold the pre-roll and a barge-in verification")


class LiveKitEchoCanceller:
    """WebRTC's audio processing through LiveKit: echo cancellation, noise suppression, high-pass
    filter and automatic gain, on 10 ms frames. The far end goes in at its own rate: the module
    resamples it itself, which measured as good as resampling it first, with no extra delay."""

    def __init__(self) -> None:
        self._apm = rtc.AudioProcessingModule(
            echo_cancellation=True, noise_suppression=True, high_pass_filter=True, auto_gain_control=True
        )

    def set_delay_ms(self, delay_ms: int) -> None:
        self._apm.set_stream_delay_ms(delay_ms)

    def process(self, near: Pcm, far: Pcm, far_rate: int) -> Pcm:
        self._apm.process_reverse_stream(rtc.AudioFrame(far.tobytes(), far_rate, 1, len(far)))
        frame = rtc.AudioFrame(near.tobytes(), SAMPLE_RATE, 1, len(near))
        self._apm.process_stream(frame)  # in place
        return np.frombuffer(frame.data, dtype=np.int16).copy()


class SoundDeviceInput:
    """The microphone through PortAudio: 10 ms blocks of mono 16-bit samples, at 16 kHz when the
    device supports it, else at its own rate (the listener resamples). `device` is a name (or a
    part of it) or an index; None is the system default."""

    def __init__(self, device: str | None = None, *, block_s: float = 0.01) -> None:
        self._device: str | int | None = int(device) if device is not None and device.isdigit() else device
        self._block_s = block_s
        self._stream: Any = None  # sd.InputStream, untyped
        self._on_block: Callable[[Pcm], None] | None = None
        self.sample_rate = SAMPLE_RATE
        self.latency_s = 0.0

    def open(self, on_block: Callable[[Pcm], None], on_stopped: Callable[[], None]) -> None:
        self._on_block = on_block
        try:
            rate = self._supported_rate()
            stream = sd.InputStream(
                samplerate=rate,
                blocksize=round(rate * self._block_s),
                device=self._device,
                channels=1,
                dtype="int16",
                callback=self._callback,
                finished_callback=on_stopped,
            )
        except (sd.PortAudioError, ValueError) as exc:
            raise self._unavailable(exc) from exc
        self.sample_rate = rate  # before start(): the first blocks may come before start() returns
        try:
            stream.start()
        except sd.PortAudioError as exc:
            stream.close()
            raise self._unavailable(exc) from exc
        self._stream = stream
        self.latency_s = float(stream.latency)

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.close()

    def _supported_rate(self) -> int:
        try:
            sd.check_input_settings(device=self._device, channels=1, dtype="int16", samplerate=SAMPLE_RATE)
        except sd.PortAudioError:
            return int(sd.query_devices(self._device, "input")["default_samplerate"])
        return SAMPLE_RATE

    def _callback(self, indata: npt.NDArray[np.int16], frames: int, time: object, status: object) -> None:
        # PortAudio's thread: copy and hand over, nothing slow (the listener takes the block's echo
        # reference here too, and queues both). An overflow only drops samples, and the listener's
        # clock is the audio itself.
        if self._on_block is not None:
            self._on_block(indata[:, 0].copy())

    def _unavailable(self, exc: Exception) -> MicrophoneError:
        _log.warning("cannot open the microphone: %s", exc)
        if isinstance(exc, ValueError) and self._device is not None:
            return MicrophoneError(f"Microphone {self._device!r} not found: check the input device setting")
        return MicrophoneError(MIC_UNAVAILABLE)


class _EchoTap:
    """Takes from the echo reference, in PortAudio's thread, what the speaker played while each
    microphone block was recorded. Taken then, and not when the listener's thread gets to the
    block, the reference stays with its block however far that thread falls behind.

    The speaker writes ahead in blocks of its own; a backlog beyond MAX_FAR_BACKLOG_S (what it wrote
    before the listener started, or clock drift) is dropped, or the reference would reach the echo
    canceller after its echo, where it cannot cancel anything. Only PortAudio's thread calls take()."""

    def __init__(self, echo: EchoReference) -> None:
        self._echo = echo
        self._backlog = round(echo.sample_rate * MAX_FAR_BACKLOG_S)
        self._owed = 0  # reference samples owed to the blocks so far, times the input rate

    def take(self, samples: int, input_rate: int) -> Samples:
        """The reference of a block of `samples` at `input_rate`: as long as the block, at the
        reference's rate (the remainders carried over, so no rate pair drifts)."""
        self._echo.trim(self._backlog)
        count, self._owed = divmod(self._owed + samples * self._echo.sample_rate, input_rate)
        return self._echo.read(count)


class _StreamResampler:
    """Converts a stream of blocks between two rates, keeping the filter state across blocks."""

    def __init__(self, input_rate: int, output_rate: int) -> None:
        self._rate = input_rate
        self._resampler = rtc.AudioResampler(input_rate, output_rate, num_channels=1)

    def push(self, block: Pcm) -> Pcm:
        frames = self._resampler.push(rtc.AudioFrame(block.tobytes(), self._rate, 1, len(block)))
        if not frames:
            return _EMPTY
        return np.concatenate([np.frombuffer(frame.data, dtype=np.int16) for frame in frames])


class _Framer:
    """Cuts a stream into blocks of `size` samples."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._pending = _EMPTY

    def push(self, samples: Pcm) -> list[Pcm]:
        data = np.concatenate((self._pending, samples)) if len(self._pending) else samples
        whole = len(data) - len(data) % self._size
        self._pending = data[whole:].copy()
        return [data[at : at + self._size] for at in range(0, whole, self._size)]


class _History:
    """The last `capacity` samples of the stream, addressed by their position in it."""

    def __init__(self, capacity: int) -> None:
        self._buffer: Pcm = np.zeros(capacity, dtype=np.int16)
        self.end = 0  # position of the next sample

    @property
    def start(self) -> int:
        return max(0, self.end - len(self._buffer))

    def append(self, samples: Pcm) -> None:
        capacity = len(self._buffer)
        kept = samples[-capacity:]
        at = (self.end + len(samples) - len(kept)) % capacity
        first = min(len(kept), capacity - at)
        self._buffer[at : at + first] = kept[:first]
        self._buffer[: len(kept) - first] = kept[first:]
        self.end += len(samples)

    def slice(self, begin: int, end: int) -> Pcm:
        if not self.start <= begin <= end <= self.end:
            raise ValueError(f"samples {begin}:{end} are not held (held: {self.start}:{self.end})")
        capacity = len(self._buffer)
        at, count = begin % capacity, end - begin
        if at + count <= capacity:
            return self._buffer[at : at + count].copy()
        return np.concatenate((self._buffer[at:], self._buffer[: at + count - capacity]))


@dataclass(eq=False)
class _Recording:
    future: Capture
    ordered_at: int  # stream position when the capture began
    start: int | None = None  # first sample of the utterance (its onset minus the pre-roll)
    last_speech: int = 0  # end of its last speech window
    collected: int = 0  # the samples before this position are in `chunks`
    chunks: list[Pcm] = field(default_factory=list)


class ListenerEngine:
    """The listener's decisions, confined to one thread: echo cancellation, VAD, barge-in
    verification and utterance capture. Positions are samples of the cleaned 16 kHz stream.

    Barge-in (only with `on_barge_in`, and never while capturing): a speech window is SUSPECTED;
    if enough of the next `verify_s` is speech it is DETECTED, else CLEARED. A detection spends
    the speech segment it came from (speech separated by less than `end_silence_s`), so one
    sentence of the user fires once; a clearance waits `cooldown_s`.

    Capture: from the onset of the speech, minus the pre-roll, until `end_silence_s` of silence
    or `max_utterance_s` in all. With barge-in (hands-free), speech already going on when the
    capture begins (the user who barged in is still talking) is taken from its onset, out of the
    history. Without (push-to-talk), what came before the capture is READy's own narration, whose
    echo the VAD may still score as speech: the capture starts at its own first speech window.

    Echo cancellation: each microphone frame is cleaned against the speaker's audio that came with
    its block (`far`, at `far_rate`; without a reference, against silence)."""

    def __init__(
        self,
        *,
        input_rate: int,
        vad: VoiceDetector,
        canceller: EchoCanceller,
        far_rate: int | None,
        timing: ListenerTiming,
        on_barge_in: Callable[[BargeIn], None] | None,
        on_failure: Callable[[str], None],
    ) -> None:
        self._vad = vad
        self._canceller = canceller
        self._on_barge_in = on_barge_in
        self._on_failure = on_failure
        self._resampler = None if input_rate == SAMPLE_RATE else _StreamResampler(input_rate, SAMPLE_RATE)
        self._frames = _Framer(FRAME)
        self._windows = _Framer(WINDOW)
        self._far_rate = SAMPLE_RATE if far_rate is None else far_rate
        self._far_framer = _Framer(self._far_rate // 100)
        # the speaker's 10 ms frames, waiting for the microphone frames recorded with them: the
        # resampler holds a few milliseconds of the microphone back, so a few of them wait
        self._far_frames: deque[Pcm] = deque()
        self._no_echo: Pcm = np.zeros(self._far_rate // 100, dtype=np.int16)

        def samples(seconds: float) -> int:
            return round(seconds * SAMPLE_RATE)

        self._verify = samples(timing.verify_s)
        self._min_speech = timing.min_speech
        self._cooldown = samples(timing.cooldown_s)
        self._preroll = samples(timing.preroll_s)
        self._end_silence = samples(timing.end_silence_s)
        self._max_utterance = samples(timing.max_utterance_s)
        self._no_speech = samples(timing.no_speech_timeout_s)
        self._history = _History(samples(timing.history_s))
        self._mute_left = round(timing.mute_check_s * input_rate)  # device samples
        self._heard = timing.mute_check_s == 0
        self._vad_end = 0  # end of the last window the VAD judged
        self._onset: int | None = None  # start of the current (or last) speech segment
        self._last_speech: int | None = None  # end of the last speech window
        self._spent_onset: int | None = None  # a segment that already fired a barge-in or was captured
        self._verify_from: int | None = None  # start of the suspected window being verified
        self._verify_windows = 0
        self._verify_speech = 0
        self._rearm_at = 0
        self._recording: _Recording | None = None
        self._failure: str | None = None

    # --- input ---------------------------------------------------------------------------------

    def audio(self, block: Pcm, far: Samples | None = None) -> None:
        """One block from the device, at its own rate, with `far`: what the speaker played while it
        was recorded, at the reference's rate (None: no reference)."""
        if self._failure is not None or (not self._heard and self._muted(block)):
            return
        if far is not None:
            self._far_frames.extend(self._far_framer.push((np.clip(far, -1.0, 1.0) * 32767).astype(np.int16)))
        samples = block if self._resampler is None else self._resampler.push(block)
        for frame in self._frames.push(samples):
            far_frame = self._far_frames.popleft() if self._far_frames else self._no_echo
            clean = self._canceller.process(frame, far_frame, self._far_rate)
            self._history.append(clean)
            for window in self._windows.push(clean):
                self._vad_end += WINDOW
                self._decide(self._vad.process(window.astype(np.float32) / 32768.0) >= self._vad.threshold)

    def _muted(self, block: Pcm) -> bool:
        # macOS hands a terminal without microphone permission pure digital silence, and no
        # real microphone is that quiet
        if block.any():
            self._heard = True
            return False
        self._mute_left -= len(block)
        if self._mute_left > 0:
            return False
        self.fail(MIC_UNAVAILABLE)
        return True

    def _decide(self, speech: bool) -> None:
        start, end = self._vad_end - WINDOW, self._vad_end
        if speech:
            if self._last_speech is None or start - self._last_speech >= self._end_silence:
                self._onset = start
            self._last_speech = end
        if self._recording is not None:
            self._advance_capture(self._recording, start, end, speech)
        elif self._on_barge_in is not None:
            self._advance_barge_in(start, end, speech)

    # --- barge-in ------------------------------------------------------------------------------

    def _advance_barge_in(self, start: int, end: int, speech: bool) -> None:
        if self._verify_from is not None:
            self._verify_windows += 1
            self._verify_speech += speech
            if end - self._verify_from >= self._verify:
                self._verify_from = None
                if self._verify_speech >= self._min_speech * self._verify_windows:
                    self._spent_onset = self._onset
                    self._signal(BargeIn.DETECTED)
                else:
                    self._rearm_at = end + self._cooldown
                    self._signal(BargeIn.CLEARED)
        elif speech and start >= self._rearm_at and self._onset != self._spent_onset:
            self._verify_from = start
            self._verify_windows = self._verify_speech = 1
            self._signal(BargeIn.SUSPECTED)

    def _abort_verification(self) -> None:
        if self._verify_from is not None:
            self._verify_from = None
            self._signal(BargeIn.CLEARED)

    def _signal(self, what: BargeIn) -> None:
        _log.debug("barge-in %s at sample %d", what, self._vad_end)
        if self._on_barge_in is not None:
            self._on_barge_in(what)

    # --- capture -------------------------------------------------------------------------------

    def begin(self, future: Capture) -> None:
        """Start a capture into `future`, replacing the one running (which returns None)."""
        if not future.set_running_or_notify_cancel():
            return  # its caller gave up before it began
        if self._failure is not None:
            future.set_exception(MicrophoneError(self._failure))
            return
        self._settle(None)
        self._abort_verification()  # the speaker must not stay paused: the capture has the floor
        recording = self._recording = _Recording(future, ordered_at=self._vad_end)
        if self._on_barge_in is None:
            return  # push-to-talk: what came before was the narration (see the class docstring)
        last_speech = self._last_speech
        if self._onset is not None and last_speech is not None and self._vad_end - last_speech < self._end_silence:
            self._record(recording, self._onset, last_speech)

    def finish(self, target: Capture | None, *, keep: bool) -> None:
        """End the capture `target` (None: whichever is running) now. With `keep`, the speech so
        far is the utterance (None if there was none yet); without, it returns None."""
        recording = self._recording
        if recording is None or (target is not None and recording.future is not target):
            return
        if keep and recording.start is not None:
            self._complete(recording, recording.start, self._history.end)
        else:
            self._settle(None)

    def _advance_capture(self, recording: _Recording, start: int, end: int, speech: bool) -> None:
        first = recording.start
        if first is None:
            if speech:
                self._record(recording, start, end)
            elif end - recording.ordered_at >= self._no_speech:
                self._settle(None)
            return
        self._collect(recording)
        if speech:
            recording.last_speech = end
        if end - recording.last_speech >= self._end_silence:
            self._complete(recording, first, end)
        elif end - first >= self._max_utterance:
            self._complete(recording, first, first + self._max_utterance)

    def _record(self, recording: _Recording, onset: int, last_speech: int) -> None:
        recording.start = recording.collected = max(onset - self._preroll, self._history.start)
        recording.last_speech = last_speech
        self._collect(recording)

    def _collect(self, recording: _Recording) -> None:
        if recording.collected < self._history.end:
            recording.chunks.append(self._history.slice(recording.collected, self._history.end))
            recording.collected = self._history.end

    def _complete(self, recording: _Recording, start: int, end: int) -> None:
        self._collect(recording)
        audio = np.concatenate(recording.chunks)[: end - start]
        _log.debug("captured %.2f s of speech", len(audio) / SAMPLE_RATE)
        self._settle(audio.astype("<i2").tobytes())

    def _settle(self, result: bytes | None) -> None:
        recording, self._recording = self._recording, None
        if recording is not None:
            self._spent_onset = self._onset  # what was captured never fires a barge-in
            recording.future.set_result(result)

    # --- failure -------------------------------------------------------------------------------

    def fail(self, reason: str) -> None:
        """The microphone is unusable: clear a suspicion, fail the capture, report it once."""
        if self._failure is not None:
            return
        self._failure = reason
        self._abort_verification()
        self._fail_recording(reason)
        self._on_failure(reason)

    def close(self) -> None:
        """No more audio: a capture still running fails."""
        self._fail_recording(MIC_OFF)

    def _fail_recording(self, reason: str) -> None:
        recording, self._recording = self._recording, None
        if recording is not None:
            recording.future.set_exception(MicrophoneError(reason))


@dataclass(frozen=True, slots=True)
class _Block:
    near: Pcm  # the microphone's block, at its own rate
    far: Samples | None  # what the speaker played meanwhile (None: no echo reference)


@dataclass(frozen=True, slots=True)
class _Begin:
    future: Capture


@dataclass(frozen=True, slots=True)
class _End:
    target: Capture | None
    keep: bool


@dataclass(frozen=True, slots=True)
class _Failure:
    reason: str


@dataclass(frozen=True, slots=True)
class _Close:
    pass


type _Item = _Block | _Begin | _End | _Failure | _Close


class Listener:
    """The microphone, shared by barge-in detection and utterance capture.

    open() and close() block (model loading, device I/O): call them off the event loop. Every
    other method may be called from the event loop: it only queues an order for the listener's
    thread, which handles audio and orders in the order they came.

    A device that delivered blocks and then delivers none for `stall_s` while the listener is open
    (and none during one more short wait) has stopped without telling: a stream left behind by a
    device switch, a device gone to sleep. It fails as one that stopped by itself does, which
    leaves voice input off for the rest of the run: `stall_s` is as long as the speaker's own limit,
    so a shorter pause (a Bluetooth or CoreAudio hiccup) is waited out. Until its first block the
    device may still be starting, so the watch begins there."""

    def __init__(
        self,
        device: AudioInput,
        *,
        vad: VoiceDetector,
        canceller: EchoCanceller,
        echo: EchoReference | None = None,
        timing: ListenerTiming | None = None,
        output_latency_s: float = 0.1,
        close_timeout_s: float = 2.0,
        stall_s: float = 5.0,  # blocks come every 10 ms, but a hiccup can pause them for seconds
    ) -> None:
        if not stall_s > 0:
            raise ValueError("stall_s must be positive")
        self._device = device
        self._vad = vad
        self._canceller = canceller
        self._echo = echo
        self._tap = None if echo is None else _EchoTap(echo)
        self._timing = timing if timing is not None else ListenerTiming()
        self._output_latency_s = output_latency_s
        self._close_timeout_s = close_timeout_s
        self._stall_s = stall_s
        self._queue: queue.SimpleQueue[_Item] = queue.SimpleQueue()  # put() never blocks
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._accepting = False  # blocks from the device are queued
        self._closed = False
        self._failure: str | None = None
        self._on_failure: Callable[[str], None] | None = None

    @property
    def available(self) -> bool:
        with self._lock:
            return self._thread is not None and not self._closed and self._failure is None

    def open(
        self,
        *,
        on_barge_in: Callable[[BargeIn], None] | None = None,
        on_failure: Callable[[str], None] | None = None,
    ) -> None:
        """Load the VAD and open the device. Barge-in is detected only with `on_barge_in`; both
        callbacks run in the listener's thread. Raises MicrophoneError when the device cannot be
        used (capture() then raises it too); a later failure goes to `on_failure`."""
        with self._lock:
            if self._thread is not None or self._closed:
                raise RuntimeError("a Listener opens once")
        self._vad.load()
        self._vad.reset()
        self._on_failure = on_failure
        self._accepting = True
        try:
            self._device.open(self._queue_block, self._device_stopped)
        except MicrophoneError as exc:
            self._accepting = False
            with self._lock:
                self._failure = str(exc)
            raise
        try:
            self._canceller.set_delay_ms(round((self._device.latency_s + self._output_latency_s) * 1000))
            engine = ListenerEngine(
                input_rate=self._device.sample_rate,
                vad=self._vad,
                canceller=self._canceller,
                far_rate=None if self._echo is None else self._echo.sample_rate,
                timing=self._timing,
                on_barge_in=None if on_barge_in is None else _guarded(on_barge_in),
                on_failure=self._failed,
            )
        except Exception:
            self._accepting = False
            self._device.close()
            raise
        thread = threading.Thread(target=self._run, args=(engine,), name="ready-listener", daemon=True)
        with self._lock:
            closed = self._closed
            if not closed:
                self._thread = thread
        if closed:  # close() ran while the device was opening, and found nothing to close
            self._accepting = False
            self._device.close()
            raise MicrophoneError(MIC_OFF)
        thread.start()

    async def capture(self) -> bytes | None:
        """Record one utterance: 16-bit little-endian mono PCM at 16 kHz, or None if nobody spoke
        in time, or if a newer capture or cancel_capture() ended it. Raises MicrophoneError at
        once when the microphone is unavailable."""
        future: Capture = concurrent.futures.Future()
        with self._lock:
            if self._thread is None or self._closed or self._failure is not None:
                raise MicrophoneError(self._failure or MIC_OFF)
            self._queue.put(_Begin(future))
        try:
            return await asyncio.wrap_future(future)
        finally:
            if not future.done():  # the caller was cancelled: free the microphone
                self._post(_End(future, keep=False))

    def end_capture(self) -> None:
        """End the running capture now; the speech so far is the utterance."""
        self._post(_End(None, keep=True))

    def cancel_capture(self) -> None:
        """End the running capture now; it returns None."""
        self._post(_End(None, keep=False))

    def close(self) -> None:
        """Close the device and stop the thread; a capture still running fails."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            thread = self._thread
        self._accepting = False
        self._device.close()
        if thread is None:
            return
        self._queue.put(_Close())
        thread.join(self._close_timeout_s)
        if thread.is_alive():
            _log.warning("the listener thread did not stop within %s s", self._close_timeout_s)

    def _post(self, item: _Item) -> None:
        with self._lock:
            if self._thread is not None and not self._closed:
                self._queue.put(item)

    def _queue_block(self, block: Pcm) -> None:  # PortAudio's thread
        if self._accepting:
            far = None if self._tap is None else self._tap.take(len(block), self._device.sample_rate)
            self._queue.put(_Block(block, far))

    def _device_stopped(self) -> None:  # PortAudio's thread
        if self._accepting:
            self._queue.put(_Failure(MIC_STOPPED))

    def _failed(self, reason: str) -> None:  # the listener's thread
        self._accepting = False
        with self._lock:
            self._failure = reason
        _log.warning("microphone unavailable: %s", reason)
        if self._on_failure is not None:
            _guarded(self._on_failure)(reason)

    def _run(self, engine: ListenerEngine) -> None:
        heard_at: float | None = None  # when the last block came (monotonic), None before the first
        doubted = False  # the last wait reached the stall limit with no block: one more to confirm it
        while True:
            try:
                item = self._queue.get(timeout=self._patience(heard_at, doubted=doubted))
            except queue.Empty:
                stalled = self._accepting and heard_at is not None and time.monotonic() - heard_at >= self._stall_s
                if stalled and doubted:
                    _log.warning("the microphone delivered no audio for %g s", self._stall_s)
                    engine.fail(MIC_STOPPED)
                doubted = stalled
                continue
            try:
                match item:
                    case _Close():
                        engine.close()
                        return
                    case _Begin(future):
                        engine.begin(future)
                    case _End(target, keep):
                        engine.finish(target, keep=keep)
                    case _Failure(reason):
                        engine.fail(reason)
                    case _Block(near, far):
                        heard_at, doubted = time.monotonic(), False
                        engine.audio(near, far)
            except Exception as exc:  # noqa: BLE001 - logged, and reported as a microphone failure
                _log.exception("the listener failed")
                engine.fail(f"Microphone error: {exc}")

    def _patience(self, heard_at: float | None, *, doubted: bool) -> float | None:
        """How long the listener's thread waits for its next item: what is left of `stall_s` since
        the last block (or the confirming wait), or for ever before the first block and once no
        block is expected (closed, or failed)."""
        if heard_at is None or not self._accepting:
            return None
        if doubted:
            return _STALL_RECHECK_S
        return max(0.0, heard_at + self._stall_s - time.monotonic())


def _guarded[T](callback: Callable[[T], None]) -> Callable[[T], None]:
    """A callback of the listener's thread whose failure is logged: it must not stop the thread."""

    def call(arg: T) -> None:
        try:
            callback(arg)
        except Exception:  # noqa: BLE001 - logged: a caller's bug must not stop the microphone
            _log.exception("a listener callback failed")

    return call
