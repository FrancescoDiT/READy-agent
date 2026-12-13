"""The echo reference shared by the speaker and the listener."""

import threading
import unittest

import numpy as np

from ready_agent.audio.echo import EchoReference


class EchoReferenceTests(unittest.TestCase):
    def test_samples_come_back_in_order(self) -> None:
        echo = EchoReference(100)
        echo.write(np.arange(5))
        echo.write(np.arange(5, 8))
        np.testing.assert_array_equal(echo.read(6), np.arange(6, dtype=np.float32))
        self.assertEqual(len(echo), 2)

    def test_reading_past_the_written_audio_gives_silence(self) -> None:
        echo = EchoReference(100)
        echo.write([0.5, 0.25])
        np.testing.assert_array_equal(echo.read(4), np.array([0.5, 0.25, 0, 0], dtype=np.float32))
        np.testing.assert_array_equal(echo.read(3), np.zeros(3, dtype=np.float32))

    def test_the_oldest_samples_are_dropped_when_full(self) -> None:
        echo = EchoReference(10, capacity_s=1.0)
        echo.write(np.arange(7))
        echo.read(4)  # 4, 5, 6 remain, and the next writes wrap around the buffer
        echo.write(np.arange(10, 18))
        self.assertEqual(len(echo), echo.capacity)
        np.testing.assert_array_equal(echo.read(10), np.array([5, 6, *range(10, 18)], dtype=np.float32))

    def test_a_block_longer_than_the_buffer_keeps_its_end(self) -> None:
        echo = EchoReference(4, capacity_s=1.0)
        echo.write(np.arange(10))
        np.testing.assert_array_equal(echo.read(4), np.arange(6, 10, dtype=np.float32))

    def test_clear_forgets_everything(self) -> None:
        echo = EchoReference(10)
        echo.write(np.ones(5))
        echo.clear()
        self.assertEqual(len(echo), 0)
        np.testing.assert_array_equal(echo.read(2), np.zeros(2, dtype=np.float32))

    def test_invalid_arguments(self) -> None:
        for kwargs in ({"sample_rate": 0}, {"sample_rate": 10, "capacity_s": 0.0}):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                EchoReference(**kwargs)  # ty: ignore[invalid-argument-type]
        with self.assertRaises(ValueError):
            EchoReference(10).read(-1)

    def test_a_writer_and_a_reader_in_two_threads_lose_nothing(self) -> None:
        echo = EchoReference(48_000, capacity_s=1.0)
        total, block = 20_000, 160
        received: list[np.ndarray] = []

        def write() -> None:
            for start in range(0, total, block):
                echo.write(np.arange(start, start + block, dtype=np.float32))

        writer = threading.Thread(target=write)
        writer.start()
        taken = 0
        while taken < total:
            available = len(echo)
            if available:
                received.append(echo.read(available))
                taken += available
        writer.join()
        np.testing.assert_array_equal(np.concatenate(received), np.arange(total, dtype=np.float32))


if __name__ == "__main__":
    unittest.main()
