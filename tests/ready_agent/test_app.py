"""The composition root: the whole agent, with its real workers, components and state machine, on
fakes of the sound devices, the models and the network."""

import asyncio
import logging
import tempfile
import unittest
from pathlib import Path
from typing import Final

from base_agent.runtime import EXIT_FAILED, EXIT_OK
from ready_agent.app import build_agent
from ready_agent.audio.speaker import SpeakerError
from ready_agent.ui.screen import IDLE, Action
from tests.ready_agent.app_fakes import FakeFrontEnd, FakeParts, settings_for, write_book
from tests.support import TIMEOUT, until

RUN_TIMEOUT: Final = 6 * TIMEOUT  # the whole run: starts, a short book, stops


class AppTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = settings_for(self.dir / "cache")
        self.frontend = FakeFrontEnd()

    async def test_a_command_line_book_is_read_to_the_end_and_everything_is_released(self) -> None:
        fakes = FakeParts()
        book = write_book(self.dir)
        agent = build_agent(self.settings, self.frontend, files=(book,), parts=fakes.parts)
        with self.assertLogs("ready_agent.run", logging.INFO) as logs:
            code = await asyncio.wait_for(agent.runtime.run(), RUN_TIMEOUT)
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(self.frontend.states[:3], [IDLE, "INGESTING", "READING"])
        self.assertEqual(self.frontend.states[-1], IDLE)
        spoken = [s.live.index for s in self.frontend.screens if s.live is not None]
        self.assertEqual(sorted(set(spoken)), [0, 1, 2])  # the heading and the two sentences
        self.assertTrue(self.frontend.closed.is_set())
        self.assertTrue(fakes.output.closed.is_set())
        self.assertGreater(fakes.output.played, 0)
        self.assertEqual(fakes.microphone.opened, 1)
        self.assertEqual(fakes.microphone.closed, 1)
        self.assertTrue(fakes.transcriber.loaded)
        self.assertTrue(fakes.llm.closed)
        self.assertTrue(agent.outcome.started)
        self.assertIsNone(agent.outcome.start_failure)
        lines = "\n".join(logs.output)
        self.assertIn("state (start) -> IDLE", lines)
        self.assertIn("state READING -> IDLE", lines)
        self.assertIn("book of 3 sentences", lines)

    async def test_a_speaker_that_cannot_open_stops_the_run_before_it_starts(self) -> None:
        fakes = FakeParts(output_error=SpeakerError("Cannot open the speaker (no device)."))
        agent = build_agent(self.settings, self.frontend, files=(write_book(self.dir),), parts=fakes.parts)
        with self.assertLogs("ready_agent.run", logging.ERROR):
            code = await asyncio.wait_for(agent.runtime.run(), RUN_TIMEOUT)
        self.assertEqual(code, EXIT_FAILED)
        self.assertFalse(agent.outcome.started)
        self.assertEqual(agent.outcome.start_failure, "Cannot open the speaker (no device).")
        self.assertFalse(self.frontend.running.is_set())  # no front-end over a run that never started
        self.assertFalse(fakes.transcriber.loaded)  # the workers after the speaker never started
        self.assertTrue(fakes.llm.closed)  # the model worker started first: its stop() ran

    async def test_a_window_run_waits_for_a_file_and_quits_when_asked(self) -> None:
        fakes = FakeParts()
        started = asyncio.Event()
        closed_when_called: list[bool] = []
        agent = build_agent(
            self.settings,
            self.frontend,
            parts=fakes.parts,
            on_started=started.set,
            on_closed=lambda: closed_when_called.append(self.frontend.closed.is_set()),
        )
        run = asyncio.create_task(agent.runtime.run())
        await asyncio.wait_for(started.wait(), RUN_TIMEOUT)
        await until(self.frontend.running.is_set)
        assert self.frontend.controls is not None
        self.frontend.controls.act(Action.QUIT)
        self.assertEqual(await asyncio.wait_for(run, RUN_TIMEOUT), EXIT_OK)
        self.assertNotIn("INGESTING", self.frontend.states)
        self.assertEqual(closed_when_called, [True])  # once, after the front-end closed


if __name__ == "__main__":
    unittest.main()
