"""SpeakerWorker: the speech-out orders of the states, carried out by the Speaker."""

from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker
from ready_agent.audio.speaker import Speaker
from ready_agent.messages import (
    AnswerFinished,
    BargeInCleared,
    BargeInDetected,
    BargeInSuspected,
    PlaybackResumed,
    PromptSpoken,
    ResumeFromCmd,
    SentencePlayed,
    SpeakAnswerCmd,
    SpeakPromptCmd,
    SpeakSentenceCmd,
    Stopped,
    StopTTSCmd,
)


class SpeakerWorker(ReactiveWorker):
    """Translates the speech orders into Speaker calls; the turn of an order is its request_id.

    Each handler waits for its own audio, so handlers overlap (a stop arrives while a sentence
    plays): the Speaker plays one order at a time. An order that was stopped, or dropped because
    its turn was stopped already, publishes nothing; a failure raises, which ends its turn."""

    def __init__(self, speaker: Speaker) -> None:
        self._speaker = speaker

    async def start(self) -> None:
        await self._speaker.start()

    async def stop(self) -> None:
        await self._speaker.stop()

    @on(SpeakSentenceCmd)
    async def _speak_sentence(self, msg: SpeakSentenceCmd, out: Outbox) -> None:
        playback = self._speaker.narrate(msg.request_id, msg.index, msg.text, msg.next_text)
        if await playback.finished():
            await out.publish(SentencePlayed(index=msg.index, request_id=msg.request_id))

    @on(ResumeFromCmd)
    async def _resume_from(self, msg: ResumeFromCmd, out: Outbox) -> None:
        playback = self._speaker.narrate(msg.request_id, msg.index, msg.text, msg.next_text)
        if await playback.started():
            await out.publish(PlaybackResumed(index=msg.index, request_id=msg.request_id))
        if await playback.finished():
            await out.publish(SentencePlayed(index=msg.index, request_id=msg.request_id))

    @on(SpeakAnswerCmd)
    async def _speak_answer(self, msg: SpeakAnswerCmd, out: Outbox) -> None:
        if await self._speaker.answer(msg.request_id, msg.answer).finished():
            await out.publish(AnswerFinished(request_id=msg.request_id))

    @on(SpeakPromptCmd)
    async def _speak_prompt(self, msg: SpeakPromptCmd, out: Outbox) -> None:
        if await self._speaker.prompt(msg.request_id, msg.text).finished():
            await out.publish(PromptSpoken(request_id=msg.request_id))

    @on(StopTTSCmd)
    async def _stop(self, msg: StopTTSCmd, out: Outbox) -> None:
        last_sentence = self._speaker.cancel(msg.cancels)
        await out.publish(Stopped(last_sentence=last_sentence, request_id=msg.request_id))

    @on(BargeInSuspected)
    async def _suspected(self, msg: BargeInSuspected, out: Outbox) -> None:
        self._speaker.pause()

    @on(BargeInCleared)
    async def _cleared(self, msg: BargeInCleared, out: Outbox) -> None:
        self._speaker.resume()

    @on(BargeInDetected)
    async def _detected(self, msg: BargeInDetected, out: Outbox) -> None:
        self._speaker.release()  # the state that hears it stops what is held
