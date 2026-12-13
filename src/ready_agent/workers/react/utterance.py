"""UtteranceWorker: CaptureUtteranceCmd -> UtteranceCaptured or EmptyTranscript."""

from dataclasses import dataclass

from base_agent.bus import Outbox, on
from base_agent.workers import ReactiveWorker
from ready_agent.audio.listener import Listener
from ready_agent.audio.vad import SAMPLE_RATE
from ready_agent.messages import (
    BargeInDetected,
    CaptureUtteranceCmd,
    EmptyTranscript,
    StopCaptureCmd,
    UtteranceCaptured,
)
from ready_agent.session import CaptureMode


@dataclass(eq=False)
class _Turn:
    request_id: str
    dropped: bool = False  # replaced by a newer capture, or stopped by its turn: nothing to say


class UtteranceWorker(ReactiveWorker):
    """Records the user's utterances with the Listener the BargeInWorker opened.

    One capture runs at a time: a new CaptureUtteranceCmd replaces the one running, and a replaced
    capture publishes nothing, nor does one ended by its turn's StopCaptureCmd. In push-to-talk
    mode a BargeInDetected during a capture is the second Space: the capture ends there, and the
    speech so far is the utterance. With no microphone, a capture fails at once."""

    publishes = (UtteranceCaptured, EmptyTranscript)

    def __init__(self, listener: Listener, *, capture_mode: CaptureMode) -> None:
        self._listener = listener
        self._push_to_talk = capture_mode is CaptureMode.PUSH_TO_TALK
        self._turn: _Turn | None = None

    @on(CaptureUtteranceCmd)
    async def _capture(self, msg: CaptureUtteranceCmd, out: Outbox) -> None:
        turn = _Turn(msg.request_id)
        if self._turn is not None:
            self._turn.dropped = True
        self._turn = turn
        try:
            audio = await self._listener.capture()
        finally:
            if self._turn is turn:
                self._turn = None
        if turn.dropped:
            return
        if audio is None:
            await out.publish(EmptyTranscript(request_id=msg.request_id))
        else:
            await out.publish(UtteranceCaptured(audio=audio, sample_rate=SAMPLE_RATE, request_id=msg.request_id))

    @on(StopCaptureCmd)
    async def _stop(self, msg: StopCaptureCmd, out: Outbox) -> None:
        turn = self._turn
        if turn is not None and turn.request_id == msg.request_id:  # another turn's capture goes on
            turn.dropped = True
            self._listener.cancel_capture()

    @on(BargeInDetected)
    async def _second_space(self, msg: BargeInDetected, out: Outbox) -> None:
        if self._push_to_talk and self._turn is not None:
            self._listener.end_capture()
