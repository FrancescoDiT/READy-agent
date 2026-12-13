"""WhisperTranscriber with faster-whisper's model replaced (no model is loaded or downloaded). The
real model is checked in test_listener_real (opt-in)."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from ready_agent.audio.transcriber import WhisperTranscriber

MODEL_DIR = Path("/cache/whisper/small.en")


def located() -> Path:
    return MODEL_DIR


class WhisperTranscriberTests(unittest.TestCase):
    def setUp(self) -> None:
        patcher = patch("ready_agent.audio.transcriber.WhisperModel")
        self.model_class: MagicMock = patcher.start()
        self.addCleanup(patcher.stop)
        self.model = self.model_class.return_value
        segments = [SimpleNamespace(text=" What is"), SimpleNamespace(text=" a monad? ")]
        self.model.transcribe.return_value = (iter(segments), SimpleNamespace(language="en"))

    def test_loads_the_model_once_and_decodes_greedily_in_english(self) -> None:
        transcriber = WhisperTranscriber(located)
        transcriber.load()
        pcm = np.array([16384, -32768, 0], dtype="<i2").tobytes()
        self.assertEqual(transcriber.transcribe(pcm, 16_000), "What is a monad?")
        self.model_class.assert_called_once_with(
            str(MODEL_DIR), device="cpu", compute_type="int8", local_files_only=True
        )
        (samples,), options = self.model.transcribe.call_args
        np.testing.assert_array_equal(samples, np.array([0.5, -1.0, 0.0], dtype=np.float32))
        self.assertEqual(
            options, {"language": "en", "beam_size": 1, "vad_filter": False, "condition_on_previous_text": False}
        )

    def test_transcribing_loads_the_model_if_needed_and_locates_it_once(self) -> None:
        locate = MagicMock(return_value=MODEL_DIR)
        transcriber = WhisperTranscriber(locate, compute_type="float32")
        transcriber.transcribe(b"\x01\x00", 16_000)
        transcriber.transcribe(b"\x01\x00", 16_000)
        locate.assert_called_once_with()
        self.model_class.assert_called_once_with(
            str(MODEL_DIR), device="cpu", compute_type="float32", local_files_only=True
        )

    def test_other_rates_are_resampled_to_16_khz(self) -> None:
        tone = (np.sin(np.arange(8_000) / 3) * 8_000).astype("<i2")  # one second at 8 kHz
        WhisperTranscriber(located).transcribe(tone.tobytes(), 8_000)
        (samples,), _ = self.model.transcribe.call_args
        self.assertAlmostEqual(len(samples), 16_000, delta=160)

    def test_no_audio_is_no_words_without_the_model(self) -> None:
        self.assertEqual(WhisperTranscriber(located).transcribe(b"", 16_000), "")
        self.model_class.assert_not_called()

    def test_malformed_audio_is_refused(self) -> None:
        transcriber = WhisperTranscriber(located)
        with self.assertRaisesRegex(ValueError, "even number"):
            transcriber.transcribe(b"\x01", 16_000)
        with self.assertRaisesRegex(ValueError, "sample_rate"):
            transcriber.transcribe(b"\x01\x00", 0)


if __name__ == "__main__":
    unittest.main()
