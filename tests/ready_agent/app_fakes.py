"""Fakes of what READy's composition root reaches beyond the process (sound devices, models, the
network, a front-end), so the whole agent runs with its real workers and components in a test."""

import asyncio
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Final

import numpy as np

from ready_agent.app import Parts
from ready_agent.audio.speaker import SPEAKER_SAMPLE_RATE
from ready_agent.audio.tts import Samples
from ready_agent.llm.service import ChatMessage, Completion
from ready_agent.rag.retrieval import Vectors
from ready_agent.session import CaptureMode
from ready_agent.settings import Settings
from ready_agent.ui.frontend import Controls
from ready_agent.ui.screen import Screen
from tests.ready_agent.test_listener_fakes import FakeMicrophone, LoudnessVad, PassThroughCanceller

BLOCK: Final = 480  # 20 ms at 24 kHz, as the real device
BOOK_TEXT: Final = "# Intro\n\nThe first sentence is short. The second one ends the book.\n"


class FakeOutput:
    """An OutputDevice whose own thread asks for blocks as fast as they are filled; open() can fail."""

    sample_rate = SPEAKER_SAMPLE_RATE

    def __init__(self, *, open_error: Exception | None = None) -> None:
        self.open_error = open_error
        self.played = 0  # blocks
        self.closed = threading.Event()
        self._thread: threading.Thread | None = None

    def open(self, render: Callable[[Samples], None], on_failure: Callable[[str], None]) -> None:
        if self.open_error is not None:
            raise self.open_error
        self._thread = threading.Thread(target=self._play, args=(render,), daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.closed.set()
        if self._thread is not None:
            self._thread.join()

    def _play(self, render: Callable[[Samples], None]) -> None:
        while not self.closed.wait(0.001):
            render(np.zeros(BLOCK, dtype=np.float32))
            self.played += 1


class FakeSynthesizer:
    sample_rate = SPEAKER_SAMPLE_RATE

    def synthesize(self, text: str) -> Samples:
        return np.full(240 * len(text.split()), 0.1, dtype=np.float32)


class FakeTranscriber:
    def __init__(self) -> None:
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def transcribe(self, audio: bytes, sample_rate: int) -> str:
        return ""


class FakeEmbedder:
    def embed(self, texts: list[str]) -> Vectors:
        return np.ones((len(texts), 4), dtype=np.float32)


class FakeLLM:
    def __init__(self) -> None:
        self.closed = False

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        raise AssertionError("nobody asked a question")

    async def aclose(self) -> None:
        self.closed = True


class FakeFrontEnd:
    """Keeps every Screen; runs until cancelled, like the real front-ends."""

    def __init__(self) -> None:
        self.controls: Controls | None = None
        self.screens: list[Screen] = []
        self.running = threading.Event()
        self.closed = threading.Event()

    def bind(self, controls: Controls) -> None:
        self.controls = controls

    async def run(self) -> None:
        self.running.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.closed.set()

    def render(self, screen: Screen) -> None:
        self.screens.append(screen)

    @property
    def states(self) -> list[str]:
        """The states shown, without repeats."""
        return [s.state for i, s in enumerate(self.screens) if i == 0 or self.screens[i - 1].state != s.state]


class FakeParts:
    """Parts on fakes, with a handle on each fake."""

    def __init__(self, *, output_error: Exception | None = None) -> None:
        self.output = FakeOutput(open_error=output_error)
        self.microphone = FakeMicrophone()
        self.transcriber = FakeTranscriber()
        self.llm = FakeLLM()
        self.parts = Parts(
            output=self.output,
            microphone=self.microphone,
            load_synthesizer=FakeSynthesizer,
            transcriber=self.transcriber,
            embedder_factory=FakeEmbedder,
            llm=self.llm,
            vad=LoudnessVad(),
            canceller=PassThroughCanceller(),
        )


def settings_for(cache_dir: Path) -> Settings:
    return Settings(cache_dir=cache_dir, capture_mode=CaptureMode.PUSH_TO_TALK, turn_timeout_s=60.0)


def write_book(directory: Path) -> Path:
    path = directory / "book.md"
    path.write_text(BOOK_TEXT, encoding="utf-8")
    return path
