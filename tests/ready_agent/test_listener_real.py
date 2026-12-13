"""Opt-in checks with real models and devices: READY_AUDIO_TESTS=1. They use only what is already
on this machine (Kokoro in ~/.cache/ready-agent/kokoro, Whisper small.en in the Hugging Face
cache) and never download: a missing model skips them."""

import concurrent.futures
import io
import os
import re
import threading
import unittest
import wave
from functools import partial
from pathlib import Path
from typing import Final

import numpy as np
from livekit import rtc

from ready_agent.audio.listener import (
    FRAME,
    ListenerEngine,
    ListenerTiming,
    LiveKitEchoCanceller,
    MicrophoneError,
    Pcm,
    SoundDeviceInput,
)
from ready_agent.audio.transcriber import WhisperTranscriber
from ready_agent.audio.vad import SAMPLE_RATE, WINDOW, SileroVad
from ready_agent.models import ensure_whisper
from ready_agent.settings import default_cache_dir
from tests.ready_agent.test_models import refuse

ENABLED: Final = os.environ.get("READY_AUDIO_TESTS") == "1"
KOKORO: Final = Path.home() / ".cache" / "ready-agent" / "kokoro"
SENTENCE: Final = "The quick brown fox jumps over the lazy dog."


def words(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def speak(text: str) -> Pcm:
    """Kokoro reads `text`; the speech goes through a WAV file in memory and comes back at 16 kHz."""
    from kokoro_onnx import Kokoro  # only the opt-in run needs it (and its phonemizer)

    model, voices = KOKORO / "kokoro-v1.0.fp16.onnx", KOKORO / "voices-v1.0.bin"
    if not (model.is_file() and voices.is_file()):
        raise unittest.SkipTest("Kokoro is not in ~/.cache/ready-agent/kokoro")
    samples, rate = Kokoro(str(model), str(voices)).create(text, voice="af_heart", speed=1.0, lang="en-us")
    wav = io.BytesIO()
    with wave.open(wav, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(samples, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    wav.seek(0)
    with wave.open(wav, "rb") as back:
        pcm = np.frombuffer(back.readframes(back.getnframes()), dtype="<i2")
    resampler = rtc.AudioResampler(rate, SAMPLE_RATE, num_channels=1, quality=rtc.AudioResamplerQuality.HIGH)
    frames = [*resampler.push(rtc.AudioFrame(pcm.tobytes(), rate, 1, len(pcm))), *resampler.flush()]
    return np.concatenate([np.frombuffer(frame.data, dtype=np.int16) for frame in frames])


def room(seconds: float, seed: int) -> Pcm:
    """A quiet room: low noise, never digital silence."""
    return np.random.default_rng(seed).normal(0, 30, round(seconds * SAMPLE_RATE)).astype(np.int16)


@unittest.skipUnless(ENABLED, "real models: set READY_AUDIO_TESTS=1")
class RealSpeechTests(unittest.TestCase):
    speech: Pcm

    @classmethod
    def setUpClass(cls) -> None:
        cls.speech = speak(SENTENCE)

    def test_silero_finds_the_speech_and_not_the_room(self) -> None:
        vad = SileroVad(0.5)
        audio = np.concatenate((room(1.0, 1), self.speech, room(1.0, 2))).astype(np.float32) / 32768
        probabilities = [vad.process(audio[at : at + WINDOW]) for at in range(0, len(audio) - WINDOW + 1, WINDOW)]
        lead = SAMPLE_RATE // WINDOW  # the first second
        self.assertLess(max(probabilities[: lead - 2]), vad.threshold)
        self.assertGreater(max(probabilities[lead:-lead]), 0.9)

    def test_the_listener_captures_it_and_whisper_writes_it_back(self) -> None:
        failures: list[str] = []
        engine = ListenerEngine(
            input_rate=SAMPLE_RATE,
            vad=SileroVad(0.5),
            canceller=LiveKitEchoCanceller(),
            far_rate=None,
            timing=ListenerTiming(),
            on_barge_in=None,
            on_failure=failures.append,
        )
        capture: concurrent.futures.Future[bytes | None] = concurrent.futures.Future()
        engine.begin(capture)
        audio = np.concatenate((room(1.0, 3), self.speech, room(2.0, 4)))
        for at in range(0, len(audio) - FRAME + 1, FRAME):
            engine.audio(audio[at : at + FRAME])
        utterance = capture.result(0)
        self.assertEqual(failures, [])
        assert utterance is not None
        seconds = len(utterance) / 2 / SAMPLE_RATE
        self.assertGreater(seconds, len(self.speech) / SAMPLE_RATE)
        self.assertLess(seconds, len(self.speech) / SAMPLE_RATE + 1.5)  # pre-roll and end silence
        transcriber = WhisperTranscriber(partial(ensure_whisper, default_cache_dir(), "small.en", fetch=refuse))
        transcriber.load()
        self.assertEqual(words(transcriber.transcribe(utterance, SAMPLE_RATE)), words(SENTENCE))


@unittest.skipUnless(ENABLED, "real devices: set READY_AUDIO_TESTS=1")
class RealMicrophoneTests(unittest.TestCase):
    def test_the_default_microphone_delivers_10_ms_blocks(self) -> None:
        blocks: list[Pcm] = []
        enough, opened = threading.Event(), threading.Event()
        errors: list[MicrophoneError] = []

        def received(block: Pcm) -> None:
            blocks.append(block)
            if len(blocks) >= 20:
                enough.set()

        def open_microphone() -> None:  # macOS may hold it until someone answers its permission prompt
            try:
                mic.open(received, lambda: None)
            except MicrophoneError as exc:
                errors.append(exc)
            finally:
                opened.set()

        mic = SoundDeviceInput()
        threading.Thread(target=open_microphone, daemon=True).start()
        if not opened.wait(10.0):
            self.skipTest("the microphone did not open within 10 s: is macOS asking for permission?")
        if errors:
            self.skipTest(str(errors[0]))
        try:
            self.assertTrue(enough.wait(5.0), "no audio from the microphone")
        finally:
            mic.close()
        self.assertEqual(len(blocks[0]), mic.sample_rate // 100)


if __name__ == "__main__":
    unittest.main()
