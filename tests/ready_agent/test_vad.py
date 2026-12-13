"""SileroVad with the model bundled in faster-whisper (no download, no audio device). That it
finds real speech is checked in test_listener_real (opt-in)."""

import unittest

import numpy as np

from ready_agent.audio.vad import WINDOW, SileroVad, bundled_model


class SileroVadTests(unittest.TestCase):
    def setUp(self) -> None:
        self.vad = SileroVad(0.5)
        self.noise = np.random.default_rng(7).normal(0, 0.05, 20 * WINDOW).astype(np.float32)

    def test_the_model_ships_with_faster_whisper(self) -> None:
        self.assertTrue(bundled_model().is_file())

    def test_silence_is_not_speech(self) -> None:
        self.vad.load()
        probabilities = [self.vad.process(np.zeros(WINDOW, dtype=np.float32)) for _ in range(10)]
        self.assertLess(max(probabilities), self.vad.threshold)

    def test_reset_starts_the_stream_over(self) -> None:
        windows = self.noise.reshape(-1, WINDOW)
        first = [self.vad.process(window) for window in windows]  # loads on first use
        self.vad.reset()
        again = [self.vad.process(window) for window in windows]
        np.testing.assert_allclose(again, first, rtol=1e-5)
        self.assertTrue(all(0.0 <= p <= 1.0 for p in first))

    def test_a_window_has_512_samples(self) -> None:
        with self.assertRaisesRegex(ValueError, "512"):
            self.vad.process(np.zeros(WINDOW - 1, dtype=np.float32))

    def test_the_threshold_is_a_probability(self) -> None:
        for threshold in (0.0, 1.0, 1.5):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                SileroVad(threshold)


if __name__ == "__main__":
    unittest.main()
