"""TranscriberWorker: TranscribeCmd -> TranscriptReady or EmptyTranscript."""

import asyncio
import logging

from base_agent.bus import Outbox, on
from base_agent.workers import ReactiveWorker
from ready_agent.audio.transcriber import Transcriber
from ready_agent.messages import EmptyTranscript, TranscribeCmd, TranscriptReady

_log = logging.getLogger(__name__)


class TranscriberWorker(ReactiveWorker):
    """Turns a captured utterance into text, in a thread. A result with no letter or digit (empty,
    or Whisper's "." for a breath) is EmptyTranscript: nothing was said."""

    publishes = (TranscriptReady, EmptyTranscript)

    def __init__(self, transcriber: Transcriber) -> None:
        self._transcriber = transcriber

    async def start(self) -> None:
        await asyncio.to_thread(self._transcriber.load)

    @on(TranscribeCmd)
    async def _transcribe(self, msg: TranscribeCmd, out: Outbox) -> None:
        text = await asyncio.to_thread(self._transcriber.transcribe, msg.audio, msg.sample_rate)
        _log.debug("transcribed %d bytes of audio into %d characters", len(msg.audio), len(text))
        if any(char.isalnum() for char in text):
            await out.publish(TranscriptReady(text=text, request_id=msg.request_id))
        else:
            await out.publish(EmptyTranscript(request_id=msg.request_id))
