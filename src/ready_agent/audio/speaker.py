"""The speaker: speech synthesised ahead of time and played on one output stream, one order at a time.

Three threads meet here. The event loop takes the orders and owns the queue; one synthesis thread
runs the model, in order; the output device's thread asks for audio block by block. The device
thread touches only the track at the head of the queue and the narration cursors, under a lock,
and reports back to the loop with call_soon_threadsafe."""

import asyncio
import logging
import threading
from collections import OrderedDict, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Final, Protocol

import numpy as np
import numpy.typing as npt
import sounddevice as sd
from sentencex import segment  # ty: ignore[missing-module-member]  (a native module re-exported by *)

from ready_agent.audio.echo import EchoReference
from ready_agent.audio.tts import Samples, Synthesizer

logger = logging.getLogger(__name__)

SPEAKER_SAMPLE_RATE: Final = 24_000  # Kokoro's
BLOCK_S: Final = 0.02  # a stop or a pause takes effect within one block
_LANGUAGE: Final = "en"


class SpeakerError(RuntimeError):
    """Speech could not be synthesised or played."""


class OutputDevice(Protocol):
    """A callback stream of mono float32 audio. open() and close() block: call them in a thread."""

    @property
    def sample_rate(self) -> int: ...

    def open(self, render: Callable[[Samples], None], on_failure: Callable[[str], None]) -> None:
        """Start the stream: until close(), the device's thread calls `render(block)` to fill each
        block in place, and `on_failure(reason)` if the stream stops on its own."""

    def close(self) -> None: ...


class SoundDeviceOutput:
    """The system's output device through PortAudio. `device` is an index ("3") or a part of the
    device's name; None is the system default."""

    def __init__(
        self, device: str | None = None, *, sample_rate: int = SPEAKER_SAMPLE_RATE, block_s: float = BLOCK_S
    ) -> None:
        self.sample_rate = sample_rate
        self._device: int | str | None = int(device) if device is not None and device.isdigit() else device
        self._block_frames = max(1, round(sample_rate * block_s))
        self._stream: sd.OutputStream | None = None
        self._closing = False
        self._underflows = 0

    def open(self, render: Callable[[Samples], None], on_failure: Callable[[str], None]) -> None:
        if self._stream is not None:
            raise RuntimeError("the output stream is already open")
        self._closing = False
        try:
            stream = sd.OutputStream(
                samplerate=self.sample_rate,
                blocksize=self._block_frames,
                device=self._device,
                channels=1,
                dtype="float32",
                callback=partial(self._callback, render),
                finished_callback=partial(self._finished, on_failure),
            )
        except (sd.PortAudioError, ValueError) as error:  # ValueError: no device matches the name
            raise _cannot_open(error) from error
        try:
            stream.start()
        except sd.PortAudioError as error:
            stream.close(ignore_errors=True)
            raise _cannot_open(error) from error
        self._stream = stream

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        self._closing = True
        stream.close()  # aborts: the audio still buffered is dropped
        if self._underflows:
            logger.warning("The speaker ran out of audio %d times (the system was too busy)", self._underflows)

    def _callback(
        self,
        render: Callable[[Samples], None],
        outdata: npt.NDArray[np.float32],
        frames: int,
        time: object,
        status: sd.CallbackFlags,
    ) -> None:
        if status.output_underflow:
            self._underflows += 1
        try:
            render(outdata[:, 0])
        except Exception:
            logger.exception("The speaker's audio callback failed")
            raise sd.CallbackAbort from None  # the stream stops and _finished reports it

    def _finished(self, on_failure: Callable[[str], None]) -> None:
        if not self._closing:
            on_failure("the output stream stopped")


def _cannot_open(error: Exception) -> SpeakerError:
    return SpeakerError(f"Cannot open the speaker ({error}). Check READY_OUTPUT_DEVICE or the system sound settings.")


def split_sentences(text: str) -> list[str]:
    """The sentences of `text` (at least one), so that a long answer starts after its first."""
    sentences = (" ".join(part.split()) for part in segment(_LANGUAGE, text))
    return [sentence for sentence in sentences if sentence] or [text]


class Playback:
    """One order at the speaker, for its caller to await.

    started() is True once its audio reaches the device, finished() once all of it has. Both are
    False when the order was stopped first, or dropped because its turn was stopped already;
    finished() raises SpeakerError when synthesis or the device failed. The rest is the speaker's:
    `paused` is guarded by its lock, the futures belong to its event loop."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        turn: str,
        parts: Sequence[asyncio.Future[Samples]],
        *,
        sentence: int | None,
        pausable: bool,
        owns_parts: bool,
    ) -> None:
        self.turn = turn
        self.sentence = sentence  # the narration sentence it plays; None for answers and prompts
        self.pausable = pausable
        self.paused = False
        self._parts = parts  # syntheses, in playing order
        self._owns_parts = owns_parts  # not shared with the cache: cancelled when it ends early
        self._started: asyncio.Future[bool] = loop.create_future()
        self._ended: asyncio.Future[bool] = loop.create_future()

    async def started(self) -> bool:
        return await asyncio.shield(self._started)  # a cancelled caller must not cancel the playback

    async def finished(self) -> bool:
        return await asyncio.shield(self._ended)

    def _mark_started(self) -> None:
        if not self._started.done():
            self._started.set_result(True)

    def _mark_finished(self) -> None:
        self._mark_started()
        if not self._ended.done():
            self._ended.set_result(True)

    def _end(self, error: SpeakerError | None = None) -> None:
        """Stopped (no error) or failed, unless it has already ended."""
        if not self._started.done():
            self._started.set_result(False)
        if not self._ended.done():
            if error is None:
                self._ended.set_result(False)
            else:
                self._ended.set_exception(error)
        if self._owns_parts:
            for part in self._parts:
                part.cancel()  # a synthesis not yet running is skipped


class _Track:
    """The audio of the playback at the head of the queue, consumed block by block in the device's
    thread. Guarded by the speaker's lock."""

    def __init__(self, playback: Playback) -> None:
        self.playback = playback
        self.segments: deque[Samples] = deque()
        self.offset = 0  # samples of segments[0] already played
        self.complete = False  # every segment has been added
        self.started = False

    @property
    def drained(self) -> bool:
        return self.complete and not self.segments

    def add(self, lead_in: Samples, samples: Samples, *, last: bool) -> None:
        self.segments.extend((lead_in, samples))
        self.complete = last

    def read_into(self, out: Samples) -> None:
        filled = 0
        while filled < len(out) and self.segments:
            segment_ = self.segments[0]
            count = min(len(out) - filled, len(segment_) - self.offset)
            out[filled : filled + count] = segment_[self.offset : self.offset + count]
            filled += count
            self.offset += count
            if self.offset == len(segment_):
                self.segments.popleft()
                self.offset = 0


@dataclass(frozen=True, slots=True)
class _Running:
    """What start() acquired."""

    loop: asyncio.AbstractEventLoop
    executor: ThreadPoolExecutor
    synthesizer: Synthesizer
    player: asyncio.Task[None]


class Speaker:
    """Plays narration sentences, answers and prompts on one output stream, one at a time.

    While started, the device's callback always runs: it plays the order at the head of the queue,
    or silence, and copies every block to the echo reference, so the listener's echo canceller
    hears exactly what the loudspeaker plays. Synthesis runs ahead of playback in its own thread:
    a narration sentence starts synthesising the next one at once (kept in a small cache, which
    also makes the sentence interrupted by a barge-in instant to resume), and an answer is
    synthesised sentence by sentence while its first sentence plays.

    Every order belongs to a turn (any string). cancel(turn) silences that turn's playback within
    one block, drops its queued orders and every later one, and returns the turn's narration
    cursor: the narration sentence at the device (playing or paused), else the one after the last
    that finished, else None. Answers and prompts never move it."""

    def __init__(
        self,
        device: OutputDevice,
        echo: EchoReference,
        load_synthesizer: Callable[[], Synthesizer],
        *,
        pause_s: float = 0.2,
        cache_size: int = 16,
        memory: int = 256,
        stall_s: float = 5.0,
    ) -> None:
        if pause_s < 0:
            raise ValueError("pause_s must not be negative")
        if not stall_s > 0:
            raise ValueError("stall_s must be positive")
        if cache_size < 1 or memory < 1:
            raise ValueError("cache_size and memory must be positive")
        self._device = device
        self._echo = echo
        self._load_synthesizer = load_synthesizer
        # Kokoro trims the silence around what it says: without a pause, sentences would run together
        self._lead_in: Samples = np.zeros(round(pause_s * device.sample_rate), dtype=np.float32)
        self._cache_size = cache_size
        self._memory = memory  # turns remembered: stopped ones and narration cursors
        # a device that asks for no block for this long while audio waits has stalled (a Bluetooth
        # speaker gone to sleep, a stream left behind by a device switch): fail, do not hang
        self._stall_s = stall_s
        self._running: _Running | None = None
        self._failure: str | None = None  # why the device stopped; every later order fails with it
        # the event loop's
        self._pending: deque[Playback] = deque()
        self._wakeup = asyncio.Event()
        self._current: Playback | None = None  # being synthesised or played
        self._stopped: OrderedDict[str, None] = OrderedDict()
        self._cache: OrderedDict[str, asyncio.Future[Samples]] = OrderedDict()
        # shared with the device's thread
        self._lock = threading.Lock()
        self._track: _Track | None = None
        self._suspended = False  # a barge-in is being verified: narration and answers wait
        self._cursors: OrderedDict[str, int] = OrderedDict()
        self._blocks = 0  # blocks rendered: the device is alive while it grows

    async def start(self) -> None:
        """Load the synthesizer and open the output stream, both in threads. Raises if either fails."""
        if self._running is not None:
            raise RuntimeError("the speaker is already started")
        loop = asyncio.get_running_loop()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")
        try:
            synthesizer = await loop.run_in_executor(executor, self._load_synthesizer)
            rates = (synthesizer.sample_rate, self._device.sample_rate, self._echo.sample_rate)
            if len(set(rates)) != 1:
                raise ValueError("the synthesizer, the output device and the echo reference use different sample rates")
            self._failure = None
            await self._open_device(loop)
        except BaseException:
            executor.shutdown(wait=False, cancel_futures=True)
            raise
        player = asyncio.create_task(self._play_queue(), name="speaker")
        player.add_done_callback(self._player_ended)
        self._running = _Running(loop, executor, synthesizer, player)

    async def _open_device(self, loop: asyncio.AbstractEventLoop) -> None:
        opening = asyncio.ensure_future(
            asyncio.to_thread(self._device.open, partial(self._render, loop), partial(self._on_failure, loop))
        )
        try:
            await asyncio.shield(opening)
        except asyncio.CancelledError:
            # the open goes on in its thread, and stop() will not know of the stream it opens
            opening.add_done_callback(self._close_if_opened)
            raise

    def _close_if_opened(self, opening: asyncio.Future[None]) -> None:
        if not opening.cancelled() and opening.exception() is None:
            threading.Thread(target=self._device.close, name="speaker-close", daemon=True).start()

    async def stop(self) -> None:
        """End what is playing or queued (as stopped), close the stream and the synthesis thread."""
        running, self._running = self._running, None
        if running is None:
            return
        running.player.cancel()
        await asyncio.wait([running.player])
        for playback in self._take_all():
            playback._end()
        self._cache.clear()
        try:
            await asyncio.to_thread(self._device.close)
        finally:
            await asyncio.to_thread(running.executor.shutdown, wait=True, cancel_futures=True)

    def narrate(self, turn: str, sentence: int, text: str, next_text: str | None = None) -> Playback:
        """Play narration sentence `sentence`, and start synthesising `next_text` at once."""
        playback = self._order(turn, [text], sentence=sentence, pausable=True, cached=True)
        if next_text is not None and not playback._ended.done():
            self._cached(self._require_running(), next_text)
        return playback

    def answer(self, turn: str, text: str) -> Playback:
        """Play an answer, synthesised sentence by sentence while it plays."""
        return self._order(turn, split_sentences(text), sentence=None, pausable=True, cached=False)

    def prompt(self, turn: str, text: str) -> Playback:
        """Play a short prompt; a suspected barge-in does not pause it."""
        return self._order(turn, [text], sentence=None, pausable=False, cached=True)

    def cancel(self, turn: str) -> int | None:
        """Stop `turn` for good and return its narration cursor (see the class docstring)."""
        self._stopped[turn] = None
        self._stopped.move_to_end(turn)
        if len(self._stopped) > self._memory:
            self._stopped.popitem(last=False)
        with self._lock:
            if self._track is not None and self._track.playback.turn == turn:
                self._track = None  # the next block is silence
            cursor = self._cursors.get(turn)
        doomed = [playback for playback in self._in_progress() if playback.turn == turn]
        self._pending = deque(playback for playback in self._pending if playback.turn != turn)
        for playback in doomed:
            playback._end()
        return cursor

    def pause(self) -> None:
        """A barge-in is suspected: hold the narration or answer in progress where it is, and any
        that would start before resume() or release(); a prompt goes on."""
        playback = self._current
        with self._lock:
            self._suspended = True
            if playback is not None and playback.pausable:
                playback.paused = True

    def resume(self) -> None:
        """The suspicion is cleared: go on from where pause() held the playback."""
        playback = self._current
        with self._lock:
            self._suspended = False
            if playback is not None:
                playback.paused = False

    def release(self) -> None:
        """The barge-in is confirmed: what pause() held stays held until its turn is cancelled,
        but nothing that starts from now on waits (the state that hears the user may say nothing)."""
        with self._lock:
            self._suspended = False

    # --- the event loop's side ------------------------------------------------------------------

    def _require_running(self) -> _Running:
        if self._running is None:
            raise RuntimeError("the speaker is not started")
        return self._running

    def _order(self, turn: str, texts: list[str], *, sentence: int | None, pausable: bool, cached: bool) -> Playback:
        running = self._require_running()
        if self._failure is not None or turn in self._stopped:
            playback = Playback(running.loop, turn, (), sentence=sentence, pausable=pausable, owns_parts=False)
            playback._end(None if self._failure is None else SpeakerError(self._failure))
            return playback
        synthesis = self._cached if cached else self._synthesis
        parts = [synthesis(running, text) for text in texts]
        playback = Playback(running.loop, turn, parts, sentence=sentence, pausable=pausable, owns_parts=not cached)
        self._pending.append(playback)
        self._wakeup.set()
        return playback

    def _synthesis(self, running: _Running, text: str) -> asyncio.Future[Samples]:
        future = running.loop.run_in_executor(running.executor, running.synthesizer.synthesize, text)
        future.add_done_callback(_note_failure)
        return future

    def _cached(self, running: _Running, text: str) -> asyncio.Future[Samples]:
        """A synthesis shared by every order of the same text. A failed one is not reused."""
        future = self._cache.get(text)
        if future is None or (future.done() and (future.cancelled() or future.exception() is not None)):
            future = self._cache[text] = self._synthesis(running, text)
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        self._cache.move_to_end(text)
        return future

    async def _play_queue(self) -> None:
        while True:
            while not self._pending:
                self._wakeup.clear()
                await self._wakeup.wait()
            playback = self._current = self._pending.popleft()
            await self._play(playback)
            self._current = None

    async def _play(self, playback: Playback) -> None:
        """Hand the parts to the device as they are synthesised, then wait for the end."""
        track = _Track(playback)
        last = len(playback._parts) - 1
        for number, part in enumerate(playback._parts):
            await asyncio.wait([part, playback._ended], return_when=asyncio.FIRST_COMPLETED)
            if playback._ended.done():
                break  # stopped or failed meanwhile
            if part.cancelled() or part.exception() is not None:
                playback._end(_synthesis_failed(part))
                break
            with self._lock:
                track.add(self._lead_in, part.result(), last=number == last)
                if number == 0:
                    self._track = track
        while not playback._ended.done():
            blocks = self._rendered()
            await asyncio.wait([playback._ended], timeout=self._stall_s)
            if not playback._ended.done() and self._rendered() == blocks:
                self._device_failed(f"the output device asked for no audio for {self._stall_s:g} s")
        with self._lock:
            if self._track is track:
                self._track = None

    def _rendered(self) -> int:
        with self._lock:
            return self._blocks

    def _in_progress(self) -> list[Playback]:
        return [playback for playback in (self._current, *self._pending) if playback is not None]

    def _take_all(self) -> list[Playback]:
        """Empty the speaker: the playbacks in progress or queued, for the caller to end."""
        with self._lock:
            self._track = None
        taken = self._in_progress()
        self._current = None
        self._pending.clear()
        return taken

    def _device_failed(self, reason: str) -> None:
        if self._running is None:
            return  # closing
        logger.error("The speaker stopped: %s", reason)
        self._failure = "The speaker stopped working. Check the output device, then start READy again."
        for playback in self._take_all():
            playback._end(SpeakerError(self._failure))

    def _player_ended(self, player: asyncio.Task[None]) -> None:
        if player.cancelled() or player.exception() is None:
            return
        logger.error("The speaker's player failed", exc_info=player.exception())
        self._failure = "The speaker failed. Start READy again."
        for playback in self._take_all():
            playback._end(SpeakerError(self._failure))

    # --- the device's thread --------------------------------------------------------------------

    def _on_failure(self, loop: asyncio.AbstractEventLoop, reason: str) -> None:
        loop.call_soon_threadsafe(self._device_failed, reason)

    def _render(self, loop: asyncio.AbstractEventLoop, out: Samples) -> None:
        """Fill one block for the device, and copy it to the echo reference."""
        out.fill(0.0)
        notices: list[Callable[[], None]] = []
        with self._lock:
            self._blocks += 1
            track = self._track
            if track is not None and not track.started and self._suspended and track.playback.pausable:
                track.playback.paused = True  # it would start while a barge-in is being verified
            if track is not None and not track.playback.paused:
                playback = track.playback
                if not track.started:
                    track.started = True
                    notices.append(playback._mark_started)
                    if playback.sentence is not None:
                        self._set_cursor(playback.turn, playback.sentence)
                track.read_into(out)
                if track.drained:
                    self._track = None
                    notices.append(playback._mark_finished)
                    if playback.sentence is not None:
                        self._set_cursor(playback.turn, playback.sentence + 1)
        self._echo.write(out)
        for notice in notices:
            loop.call_soon_threadsafe(notice)

    def _set_cursor(self, turn: str, sentence: int) -> None:
        self._cursors[turn] = sentence
        self._cursors.move_to_end(turn)
        if len(self._cursors) > self._memory:
            self._cursors.popitem(last=False)


def _synthesis_failed(part: asyncio.Future[Samples]) -> SpeakerError:
    error = SpeakerError("Speech synthesis failed. See the log for details.")
    if not part.cancelled():
        error.__cause__ = part.exception()
    return error


def _note_failure(future: asyncio.Future[Samples]) -> None:
    """Log a failed synthesis once, even if no order waits for it (a pre-synthesis)."""
    if not future.cancelled() and (error := future.exception()) is not None:
        logger.warning("Speech synthesis failed", exc_info=error)
