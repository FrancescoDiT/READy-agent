"""The far-end signal for echo cancellation: what the speaker is playing, for the listener."""

import threading

import numpy as np
import numpy.typing as npt

type Samples = npt.NDArray[np.float32]


class EchoReference:
    """A first-in first-out buffer of the samples the speaker sends to the output device.

    The speaker's output callback writes every block it plays, silence included, so the buffer
    follows the output clock; the listener reads back the same amount of time, frame by frame,
    as the reference of its echo canceller. Reading more than was written yields zeros (nothing
    was playing), and writing past `capacity_s` drops the oldest samples, so clock drift between
    two devices can never grow the delay without bound. Both sides run in audio threads: every
    method is thread-safe and never blocks for long."""

    def __init__(self, sample_rate: int, *, capacity_s: float = 1.0) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if not capacity_s > 0:
            raise ValueError("capacity_s must be positive")
        self.sample_rate = sample_rate
        self._buffer: Samples = np.zeros(max(1, round(sample_rate * capacity_s)), dtype=np.float32)
        self._start = 0  # index of the oldest sample
        self._size = 0  # samples held
        self._lock = threading.Lock()

    @property
    def capacity(self) -> int:
        return len(self._buffer)

    def __len__(self) -> int:
        with self._lock:
            return self._size

    def write(self, block: npt.ArrayLike) -> None:
        """Append mono float samples (what was just handed to the output device)."""
        samples = np.asarray(block, dtype=np.float32).reshape(-1)
        capacity = len(self._buffer)
        if len(samples) >= capacity:
            samples = samples[-capacity:]
        with self._lock:
            overflow = self._size + len(samples) - capacity
            if overflow > 0:  # drop the oldest
                self._start = (self._start + overflow) % capacity
                self._size -= overflow
            end = (self._start + self._size) % capacity
            first = min(len(samples), capacity - end)
            self._buffer[end : end + first] = samples[:first]
            self._buffer[: len(samples) - first] = samples[first:]
            self._size += len(samples)

    def read(self, frames: int) -> Samples:
        """Take the next `frames` samples, padded with zeros past what was written."""
        if frames < 0:
            raise ValueError("frames must not be negative")
        out = np.zeros(frames, dtype=np.float32)
        capacity = len(self._buffer)
        with self._lock:
            taken = min(frames, self._size)
            first = min(taken, capacity - self._start)
            out[:first] = self._buffer[self._start : self._start + first]
            out[first:taken] = self._buffer[: taken - first]
            self._start = (self._start + taken) % capacity
            self._size -= taken
        return out

    def trim(self, keep: int) -> None:
        """Drop the oldest samples so that at most `keep` remain: a backlog older than the reader
        needs (audio played before it started, or clock drift) only delays the reference."""
        if keep < 0:
            raise ValueError("keep must not be negative")
        with self._lock:
            excess = self._size - keep
            if excess > 0:
                self._start = (self._start + excess) % len(self._buffer)
                self._size = keep

    def clear(self) -> None:
        with self._lock:
            self._start = 0
            self._size = 0
