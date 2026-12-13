"""Test doubles of READy's workers, and small books, to run the agent without files, audio or a
model. Every fake records what it was asked, and answers at once."""

import asyncio
from collections.abc import Iterable
from pathlib import Path

from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.active_worker import ActiveWorker
from base_agent.workers.reactive_worker import ReactiveWorker
from ready_agent.messages import (
    AnswerFinished,
    AnswerReady,
    BargeInDetected,
    CaptureUtteranceCmd,
    ChunksIndexed,
    ChunksRetrieved,
    ConvertDocCmd,
    DocumentSubmitted,
    EmptyTranscript,
    GenerateAnswerCmd,
    IngestCmd,
    MarkdownReady,
    PlaybackResumed,
    PromptSpoken,
    QueryRAGCmd,
    QuitRequested,
    ResumeFromCmd,
    RetrievedPassage,
    SentencePlayed,
    SpeakAnswerCmd,
    SpeakPromptCmd,
    SpeakSentenceCmd,
    StopCaptureCmd,
    Stopped,
    StopTTSCmd,
    TranscribeCmd,
    TranscriptReady,
    UtteranceCaptured,
)
from ready_agent.text.book import Book, Document, Sentence, SentenceKind

SAMPLE_RATE = 16_000


def make_book(*paragraphs: Iterable[str], doc_id: str = "doc", heading: str = "Intro") -> Book:
    """A one-document book: each argument is a paragraph, each string one sentence."""
    sentences: list[Sentence] = []
    blocks: list[str] = []
    for block, paragraph in enumerate(paragraphs):
        texts = list(paragraph)
        blocks.append(" ".join(texts))
        for text in texts:
            sentences.append(
                Sentence(
                    index=len(sentences),
                    text=text,
                    display=text,
                    doc_id=doc_id,
                    heading_path=(heading,),
                    kind=SentenceKind.PROSE,
                    block=block,
                )
            )
    document = Document(doc_id=doc_id, title=heading, markdown=f"# {heading}\n\n" + "\n\n".join(blocks))
    return Book(documents=(document,), sentences=tuple(sentences))


BOOK = make_book(("One.", "Two."), ("Three.", "Four."))


class FakeDocuments(ReactiveWorker):
    """DocumentWorker: every submission becomes `book`."""

    def __init__(self, book: Book) -> None:
        self.book = book
        self.converted: list[tuple[Path, ...]] = []

    @on(ConvertDocCmd)
    async def _convert(self, msg: ConvertDocCmd, out: Outbox) -> None:
        self.converted.append(msg.files)
        await out.publish(MarkdownReady(book=self.book, request_id=msg.request_id))


class FakeRag(ReactiveWorker):
    """RagToolWorker: indexes nothing, retrieves one passage."""

    def __init__(self) -> None:
        self.queries: list[QueryRAGCmd] = []

    @on(IngestCmd)
    async def _ingest(self, msg: IngestCmd, out: Outbox) -> None:
        await out.publish(ChunksIndexed(sentence_count=len(msg.book), chunk_count=1, request_id=msg.request_id))

    @on(QueryRAGCmd)
    async def _query(self, msg: QueryRAGCmd, out: Outbox) -> None:
        self.queries.append(msg)
        passage = RetrievedPassage(chunk_id="c0", doc_id="doc", title="Intro", text="One. Two.")
        await out.publish(ChunksRetrieved(top_k=(passage,), request_id=msg.request_id))


class FakeSpeaker(ReactiveWorker):
    """SpeakerWorker: plays everything instantly. When it is asked to speak a sentence listed in
    `barge_in_at`, the user talks over it (once): it keeps "playing" and reports a barge-in."""

    def __init__(self, *, barge_in_at: Iterable[int] = ()) -> None:
        self.spoken: list[int] = []  # narration sentences, in order (resumed ones included)
        self.answers: list[str] = []
        self.prompts: list[str] = []
        self.stops: list[StopTTSCmd] = []
        self._barge_in_at = set(barge_in_at)
        self._playing: tuple[str, int] | None = None  # (turn, sentence) still "playing"

    @on(SpeakSentenceCmd)
    async def _speak(self, msg: SpeakSentenceCmd, out: Outbox) -> None:
        self.spoken.append(msg.index)
        if msg.index in self._barge_in_at:
            self._barge_in_at.discard(msg.index)
            self._playing = (msg.request_id, msg.index)
            await out.publish(BargeInDetected())
            return
        await out.publish(SentencePlayed(index=msg.index, request_id=msg.request_id))

    @on(ResumeFromCmd)
    async def _resume(self, msg: ResumeFromCmd, out: Outbox) -> None:
        self.spoken.append(msg.index)
        await out.publish(PlaybackResumed(index=msg.index, request_id=msg.request_id))
        await out.publish(SentencePlayed(index=msg.index, request_id=msg.request_id))

    @on(SpeakAnswerCmd)
    async def _answer(self, msg: SpeakAnswerCmd, out: Outbox) -> None:
        self.answers.append(msg.answer)
        await out.publish(AnswerFinished(request_id=msg.request_id))

    @on(SpeakPromptCmd)
    async def _prompt(self, msg: SpeakPromptCmd, out: Outbox) -> None:
        self.prompts.append(msg.text)
        await out.publish(PromptSpoken(request_id=msg.request_id))

    @on(StopTTSCmd)
    async def _stop(self, msg: StopTTSCmd, out: Outbox) -> None:
        self.stops.append(msg)
        stopped = None
        if self._playing is not None and self._playing[0] == msg.cancels:
            stopped, self._playing = self._playing[1], None
        await out.publish(Stopped(last_sentence=stopped, request_id=msg.request_id))


class FakeEars(ReactiveWorker):
    """UtteranceWorker + TranscriberWorker: the user says the next line of `script` each time
    the agent listens ("" is silence). The utterance travels as its text, encoded."""

    def __init__(self, script: Iterable[str]) -> None:
        self.script = list(script)
        self.heard: list[str] = []
        self.stopped: list[str] = []  # the turns whose capture was ended early

    @on(CaptureUtteranceCmd)
    async def _capture(self, msg: CaptureUtteranceCmd, out: Outbox) -> None:
        if not self.script:
            raise AssertionError("the agent listened more times than the test scripted")
        said = self.script.pop(0)
        if not said:
            await out.publish(EmptyTranscript(request_id=msg.request_id))
            return
        await out.publish(UtteranceCaptured(audio=said.encode(), sample_rate=SAMPLE_RATE, request_id=msg.request_id))

    @on(StopCaptureCmd)
    async def _stop(self, msg: StopCaptureCmd, out: Outbox) -> None:
        self.stopped.append(msg.request_id)

    @on(TranscribeCmd)
    async def _transcribe(self, msg: TranscribeCmd, out: Outbox) -> None:
        text = msg.audio.decode()
        self.heard.append(text)
        await out.publish(TranscriptReady(text=text, request_id=msg.request_id))


class FakeModel(ReactiveWorker):
    """ModelWorker: answers every question the same way."""

    ANSWER = "It is the second sentence."

    def __init__(self) -> None:
        self.asked: list[GenerateAnswerCmd] = []

    @on(GenerateAnswerCmd)
    async def _generate(self, msg: GenerateAnswerCmd, out: Outbox) -> None:
        self.asked.append(msg)
        await out.publish(AnswerReady(answer=self.ANSWER, request_id=msg.request_id))


class FakeCommandLine(ActiveWorker):
    """The CLI: submits its files once, then waits (for Ctrl-C after `quit_after`, if set)."""

    def __init__(self, files: tuple[Path, ...], *, quit_after: asyncio.Event | None = None) -> None:
        self.files = files
        self.quit_after = quit_after

    async def run(self, out: Outbox) -> None:
        await out.publish(DocumentSubmitted(files=self.files))
        if self.quit_after is not None:
            await self.quit_after.wait()
            await out.publish(QuitRequested(interrupted=True))
        await asyncio.Event().wait()  # until the runtime cancels it
