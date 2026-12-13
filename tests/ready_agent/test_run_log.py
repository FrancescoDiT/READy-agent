"""The run's private log and what the command line tells the user afterwards: two observers."""

import logging
import unittest

from base_agent.agent.messages import StateTransition, Trajectory
from base_agent.bus import ErrorMessage
from base_agent.runtime import attach
from ready_agent.messages import NotifyErrorCmd, ShowAnswerBoxCmd, ShowTranscriptCmd, Understood
from ready_agent.workers.act.ui_input import FrontEndClosedError
from ready_agent.workers.react.outcome import RunOutcome
from ready_agent.workers.react.run_log import RunLogWorker
from tests.support import BusTestCase


class RunLogTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.worker = RunLogWorker()
        attach(self.bus, self.worker)
        self.run_bus()

    async def test_words_questions_answers_and_costs_are_logged_inert(self) -> None:
        with self.assertLogs("ready_agent.run", logging.INFO) as logs:
            self.bus.publish_nowait(ShowTranscriptCmd(text="what\x1b[2J is\nthis?", understood=Understood.QUESTION))
            self.bus.publish_nowait(ShowAnswerBoxCmd(question="what is this?", answer="A test."))
            for cost in (0.25, None):
                self.bus.publish_nowait(
                    Trajectory(step=1, model="gpt-x", sent_messages=2, latency_s=0.5, cost_usd=cost, request_id="t")
                )
            await self.settle()
            await self.worker.stop()
        lines = [record.getMessage() for record in logs.records]
        self.assertIn("heard (question): what\\x1b[2J is this?", lines)
        self.assertIn("question: what is this?", lines)
        self.assertIn("answer: A test.", lines)
        self.assertEqual(lines[-1], "model calls: 2, cost $0.250000 (1 of unknown cost)")

    async def test_an_error_is_logged_with_its_source(self) -> None:
        with self.assertLogs("ready_agent.run", logging.ERROR) as logs:
            self.bus.publish_nowait(ErrorMessage(source="SpeakerWorker._speak", error=RuntimeError("device gone")))
            await self.settle()
        self.assertEqual(logs.records[0].getMessage(), "SpeakerWorker._speak failed on -: RuntimeError: device gone")


class RunOutcomeTests(BusTestCase):
    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.started = 0
        self.outcome = RunOutcome(on_started=self._started)
        attach(self.bus, self.outcome)
        self.run_bus()

    def _started(self) -> None:
        self.started += 1

    async def test_a_failure_before_the_first_state_is_a_start_failure(self) -> None:
        self.bus.publish_nowait(ErrorMessage(source="SpeakerWorker.start", error=RuntimeError("no\x1b[31m speaker")))
        await self.settle()
        self.assertEqual(self.outcome.start_failure, "no\\x1b[31m speaker")
        self.assertFalse(self.outcome.started)
        self.assertEqual(self.started, 0)

    async def test_failures_after_the_start_are_not_and_the_last_error_shown_is_kept(self) -> None:
        for to_state in ("IDLE", "INGESTING"):
            self.bus.publish_nowait(StateTransition(from_state=None, to_state=to_state))
        await self.settle()
        self.bus.publish_nowait(ErrorMessage(source="RagToolWorker._ingest", error=RuntimeError("bad")))
        self.bus.publish_nowait(NotifyErrorCmd(message="first"))
        self.bus.publish_nowait(NotifyErrorCmd(message="Could not prepare the files."))
        await self.settle()
        self.assertTrue(self.outcome.started)
        self.assertEqual(self.started, 1)
        self.assertIsNone(self.outcome.start_failure)
        self.assertEqual(self.outcome.last_error, "Could not prepare the files.")

    async def test_an_active_workers_failure_after_a_recovered_error_is_what_ended_the_run(self) -> None:
        self.bus.publish_nowait(StateTransition(from_state=None, to_state="IDLE"))
        await self.settle()
        # one at a time: an ErrorMessage overtakes what is queued, and the order is the point here
        for msg in (
            NotifyErrorCmd(message="Could not ask aloud: the device was busy"),
            ErrorMessage(
                source="UiInputWorker.run", error=FrontEndClosedError("the front-end closed\x1b[2J by itself")
            ),
            ErrorMessage(source="SpeakerWorker._speak", error=RuntimeError("a reaction"), trigger=NotifyErrorCmd),
            ErrorMessage(source="StateMachine IDLE -> READING", error=RuntimeError("a transition")),
        ):
            self.bus.publish_nowait(msg)
            await self.settle()
        self.assertEqual(
            self.outcome.last_error, "READy stopped after an error: the front-end closed\\x1b[2J by itself"
        )
        self.bus.publish_nowait(NotifyErrorCmd(message="shown last"))
        self.bus.publish_nowait(ErrorMessage(source="BargeInWorker.run", error=RuntimeError("cancelled badly")))
        await self.settle()
        # what ended the run stays the reason told
        self.assertEqual(
            self.outcome.last_error, "READy stopped after an error: the front-end closed\\x1b[2J by itself"
        )


if __name__ == "__main__":
    unittest.main()
