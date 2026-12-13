"""The composition root: the only place where READy's components are built and wired to the bus."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from base_agent.agent.state_machine import StateMachine
from base_agent.bus import EventBus
from base_agent.runtime import AgentRuntime
from ready_agent.audio.echo import EchoReference
from ready_agent.audio.listener import (
    AudioInput,
    EchoCanceller,
    Listener,
    ListenerTiming,
    LiveKitEchoCanceller,
    SoundDeviceInput,
    VoiceDetector,
)
from ready_agent.audio.speaker import SPEAKER_SAMPLE_RATE, OutputDevice, SoundDeviceOutput, Speaker
from ready_agent.audio.transcriber import Transcriber, WhisperTranscriber
from ready_agent.audio.tts import Synthesizer, load_kokoro
from ready_agent.audio.vad import SileroVad
from ready_agent.fsm.idle import IdleState
from ready_agent.llm.service import LLMService, OpenAIService
from ready_agent.models import ensure_embedding_model, ensure_whisper
from ready_agent.rag.index import Indexer
from ready_agent.rag.retrieval import Embedder, FastEmbedEmbedder
from ready_agent.session import ReadingSession, RunMode
from ready_agent.settings import Settings
from ready_agent.text.convert import DocumentConverter
from ready_agent.ui.frontend import FrontEnd
from ready_agent.workers.act.barge_in import BargeInWorker
from ready_agent.workers.act.ui_input import UiInputWorker
from ready_agent.workers.react.documents import DocumentWorker
from ready_agent.workers.react.model import ModelWorker
from ready_agent.workers.react.outcome import RunOutcome
from ready_agent.workers.react.rag import RagToolWorker
from ready_agent.workers.react.run_log import RunLogWorker
from ready_agent.workers.react.speaker import SpeakerWorker
from ready_agent.workers.react.transcriber import TranscriberWorker
from ready_agent.workers.react.ui_view import UiViewWorker
from ready_agent.workers.react.utterance import UtteranceWorker


@dataclass(frozen=True, slots=True)
class Parts:
    """What reaches the hardware, the model files or the network. real_parts() builds the real
    ones; a test passes fakes, so the whole agent runs with no sound device, download or API key."""

    output: OutputDevice
    microphone: AudioInput
    load_synthesizer: Callable[[], Synthesizer]
    transcriber: Transcriber
    embedder_factory: Callable[[], Embedder]
    llm: LLMService
    vad: VoiceDetector
    canceller: EchoCanceller


def real_parts(settings: Settings) -> Parts:
    """The sound devices, Kokoro, Whisper, the embedding model and the OpenAI service. Nothing is
    loaded or opened here: the workers' start() does it, and the models are verified then."""
    cache = settings.cache_dir
    return Parts(
        output=SoundDeviceOutput(settings.output_device, sample_rate=SPEAKER_SAMPLE_RATE),
        microphone=SoundDeviceInput(settings.input_device),
        load_synthesizer=partial(load_kokoro, cache, settings.tts_model, settings.voice, settings.speed),
        transcriber=WhisperTranscriber(partial(ensure_whisper, cache, settings.whisper_model)),
        embedder_factory=partial(
            FastEmbedEmbedder,
            settings.embedding_model,
            partial(ensure_embedding_model, cache, settings.embedding_model),
        ),
        llm=OpenAIService(
            model=settings.model,
            max_completion_tokens=settings.max_completion_tokens,
            call_timeout_s=settings.call_timeout_s,
            max_retries=settings.max_retries,
        ),
        vad=SileroVad(settings.vad_threshold),
        canceller=LiveKitEchoCanceller(),
    )


@dataclass(frozen=True, slots=True)
class Agent:
    """A runtime ready to run once, and what it will have to tell the user afterwards."""

    runtime: AgentRuntime
    outcome: RunOutcome


def build_agent(
    settings: Settings,
    frontend: FrontEnd,
    *,
    files: tuple[Path, ...] = (),
    handle_sigint: bool = False,
    parts: Parts | None = None,
    on_started: Callable[[], None] | None = None,
    on_closed: Callable[[], None] | None = None,
) -> Agent:
    """READy around `frontend`. With `files`, a command-line run: they are read as one book, and the
    run ends with the reading. Without, a window run: files come from the picker, one book at a
    time. `handle_sigint` only when the runtime's event loop runs on the main thread; `on_started`
    is called on that loop once every worker has started (see RunOutcome), and `on_closed` once the
    front-end has closed, when the run may still be finishing (see UiInputWorker).

    Raises ValueError for settings the components refuse (e.g. listener timings that do not fit)."""
    parts = real_parts(settings) if parts is None else parts
    capture_mode = settings.capture_mode
    # one reference for both ends: the listener's echo canceller removes exactly what the speaker
    # plays, and the speaker checks at start that Kokoro, the device and the reference share a rate
    echo = EchoReference(SPEAKER_SAMPLE_RATE)
    listener = Listener(  # one microphone, shared by barge-in detection and utterance capture
        parts.microphone,
        vad=parts.vad,
        canceller=parts.canceller,
        echo=echo,
        timing=ListenerTiming(
            verify_s=settings.barge_in_verify_s,
            preroll_s=settings.preroll_s,
            end_silence_s=settings.end_silence_s,
            max_utterance_s=settings.max_utterance_s,
            no_speech_timeout_s=settings.no_speech_timeout_s,
        ),
    )
    bus = EventBus()
    session = ReadingSession(RunMode.CLI if files else RunMode.WINDOW, capture_mode)
    machine = StateMachine(bus, session, initial=IdleState, turn_timeout=settings.turn_timeout_s)
    outcome = RunOutcome(on_started=on_started)
    # Workers start in this order, reactive before active, and stop in reverse. The model and
    # document workers come first: they have no start() that can fail, so their stop() always
    # runs and releases the model's connections and the parsers' child processes.
    reactive = (
        ModelWorker(
            parts.llm, max_question_chars=settings.max_question_chars, max_passage_chars=settings.max_passage_chars
        ),
        DocumentWorker(DocumentConverter(max_file_mb=settings.max_file_mb, timeout_s=settings.convert_timeout_s)),
        RunLogWorker(),
        outcome,
        UiViewWorker(frontend, capture_mode=capture_mode),
        RagToolWorker(
            Indexer(
                chunker=settings.chunker,
                retriever=settings.retriever,
                embedder_factory=parts.embedder_factory,
                top_k=settings.top_k,
            )
        ),
        SpeakerWorker(Speaker(parts.output, echo, parts.load_synthesizer)),
        TranscriberWorker(parts.transcriber),
        UtteranceWorker(listener, capture_mode=capture_mode),
    )
    active = (
        BargeInWorker(listener, capture_mode=capture_mode),
        UiInputWorker(
            frontend, capture_mode=capture_mode, files=files, handle_sigint=handle_sigint, on_closed=on_closed
        ),
    )
    runtime = AgentRuntime(bus, machine, reactive=reactive, active=active, shutdown_timeout=settings.shutdown_timeout_s)
    return Agent(runtime, outcome)
