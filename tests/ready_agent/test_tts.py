"""Kokoro text to speech. The model tests are opt-in: they load the cached model files."""

import os
import unittest
from contextlib import AbstractContextManager
from pathlib import Path

import numpy as np

from ready_agent.audio.models import Stream
from ready_agent.audio.tts import KOKORO_SAMPLE_RATE, KokoroSynthesizer, load_kokoro
from ready_agent.settings import default_cache_dir

REAL = os.environ.get("READY_AUDIO_TESTS") == "1"


def refuse(url: str) -> AbstractContextManager[Stream]:
    raise AssertionError(f"tests never download: {url}")


class KokoroSynthesizerTests(unittest.TestCase):
    def test_a_speed_out_of_range_is_refused_before_loading(self) -> None:
        with self.assertRaisesRegex(ValueError, "speed"):
            KokoroSynthesizer(Path("/nonexistent.onnx"), Path("/nonexistent.bin"), "af_heart", 3.0)


@unittest.skipUnless(REAL, "set READY_AUDIO_TESTS=1 to run Kokoro from the cached model files")
class RealKokoroTests(unittest.TestCase):
    synthesizer: KokoroSynthesizer

    @classmethod
    def setUpClass(cls) -> None:
        cls.synthesizer = load_kokoro(default_cache_dir(), "fp16", "af_heart", 1.0, fetch=refuse)

    def test_a_sentence_becomes_24_khz_mono_float_samples(self) -> None:
        samples = self.synthesizer.synthesize("Hello there, this is a test.")
        self.assertEqual(self.synthesizer.sample_rate, KOKORO_SAMPLE_RATE)
        self.assertEqual((samples.dtype, samples.ndim), (np.float32, 1))
        self.assertGreater(len(samples), KOKORO_SAMPLE_RATE // 2)
        self.assertGreater(float(np.abs(samples).max()), 0.01)

    def test_text_with_nothing_to_say_is_silence(self) -> None:
        self.assertEqual(len(self.synthesizer.synthesize("   ")), 0)

    def test_an_unknown_voice_is_refused(self) -> None:
        with self.assertRaisesRegex(ValueError, "READY_VOICE"):
            load_kokoro(default_cache_dir(), "fp16", "no_such_voice", 1.0, fetch=refuse)


if __name__ == "__main__":
    unittest.main()
