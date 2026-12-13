# READy-agent

READy is a voice reading assistant. It reads your documents aloud one sentence at a time and shows
the sentence it is speaking. Speak over it (or press Space) and it stops at once, listens to your
question, answers it from the documents, asks "Shall I continue?", and resumes at the sentence you
interrupted. Say "no" or "stop" and the reading ends.

- **Documents**: Markdown, plain text, PDF, Word (`.docx`) and HTML. PDF, Word and HTML files
  are converted in a child process that is killed when it takes too long or too much memory.
- **Answers** are grounded: READy searches the documents (keyword search fused with embedding
  search) and asks an OpenAI model to answer only from the passages it found and the passage you
  were listening to. When nothing there bears on the question, it says "The documents don't cover
  that."
- **Speech** runs on your computer: Kokoro speaks, Whisper transcribes, Silero detects speech, and
  echo cancellation keeps READy's own voice from interrupting it. Only the question and the
  passages go to the model.
- **Two front-ends** share the same keys and panels: `read` in the terminal, `window` in a desktop
  window.

READy is built on `base_agent`, a small framework for event-driven agents kept in the same
repository (its template is the `upstream` remote, base-agent): a finite state machine directs
the work, and every component reaches the event bus through an act or react worker adapter.

## Requirements

- macOS (READy is developed and tested on a Mac with Apple Silicon).
- [uv](https://docs.astral.sh/uv/), which installs Python 3.14 and every dependency.
- An OpenAI API key, in `OPENAI_API_KEY`: the answers come from the OpenAI API.
- Speakers or headphones. READy does not start without an output device. A microphone is needed
  for voice questions only: without one, or without the permission to use it, the keys still work.
- About 760 MB of disk for the speech and search models, downloaded once.

## Running READy

```bash
git clone https://github.com/FrancescoDiT/READy-agent.git && cd READy-agent
uv sync                          # Python 3.14: READy and the ready-agent command, in .venv
export OPENAI_API_KEY=sk-...     # read and window need it (the answers); prefetch does not
uv run ready-agent prefetch      # once: download and verify the models (about 760 MB)
uv run ready-agent read notes.md chapter.pdf   # in the terminal, every file as one book
uv run ready-agent window        # in a window, one file at a time from "Open file…"
```

A typical session: READy loads the voice and the speech recognition, converts and indexes the
files ("Converting…", "Indexing…" on the status line), then starts reading. Press Space (or, in
hands-free mode, just speak), ask your question, and stop talking: after a short silence READy
shows what it understood, answers aloud, and asks "Shall I continue?". Say "yes" or press Enter
to go on, ask another question, or say "no" to stop.

`python -m ready_agent` works as well as `ready-agent`. READy reads `.md`, `.markdown`, `.txt`,
`.pdf`, `.docx`, `.html` and `.htm` files; text files in UTF-8, UTF-16 or Windows-1252 (Latin-1).
A sentence longer than about 50 words is spoken in pieces, and resuming starts again at the piece
you interrupted. On macOS, the terminal app that starts READy needs the microphone permission for
voice questions; without it READy says so, and the keys still work.

**Models.** `prefetch` downloads what is missing and verifies every file against its pinned
SHA-256: the Kokoro voice (205 MB), Whisper `small.en` (486 MB) and the embedding model (67 MB, not
with `READY_RETRIEVER=bm25`). If you skip it, `read` and `window` download what is missing before
they start, with the same progress on the terminal: a one-time download, never one behind the UI.

**`read`** exits with 0 when the book ends or you stop or quit, 1 on any failure (the files could
not be prepared, READy could not start, for example with no usable speaker: READy does not run
without one, or the reading failed), told in one line that points to the private log, 2 on a usage
error, and 130 on Ctrl-C. If work is still in flight when you quit (a model call, or the batch
of a document being indexed), READy says `stopping: finishing the work in flight`, and a further
Ctrl-C ends it now. **`window`** returns to idle after the end or a stop and waits for the next
file; closing the window quits. Both show the same three panels (the text being read, the answer,
what READy understood) and a status line, and use the same keys:

| Key | Action |
|---|---|
| Enter | continue reading (when asked "Shall I continue?") |
| q | stop reading, as saying "stop" does: back to idle in the window, while `read` ends |
| Esc or Ctrl-D | quit at once, whatever READy is doing |
| Space | push-to-talk mode, while reading with the microphone on: start a question, or end it early (press once, no need to hold: holding it starts one question only, but let a second pass after releasing it before you press again; the footer then reads "Done") |

**Settings** are environment variables, `READY_<FIELD>` for every field of
`src/ready_agent/settings.py`; the main ones:

| Variable | Default | |
|---|---|---|
| `READY_CAPTURE_MODE` | `push_to_talk` | `hands_free`: speaking over READy interrupts it (with echo cancellation) |
| `READY_MODEL` | `gpt-4o-mini` | the OpenAI model that answers (`OPENAI_BASE_URL` for another server); `gpt-5.4-mini` puts together answers spread over the text better |
| `READY_MAX_COMPLETION_TOKENS` | `400` | the answer's length cap; a reasoning model such as `gpt-5.4-mini` spends part of it reasoning: give it `1000` |
| `READY_VOICE`, `READY_SPEED` | `af_heart`, `1.0` | the Kokoro voice, and its speed (0.5 to 2.0) |
| `READY_TTS_MODEL` | `fp16` | `int8`: a smaller, faster Kokoro |
| `READY_OUTPUT_DEVICE`, `READY_INPUT_DEVICE` | system default | a device index or part of its name |
| `READY_RETRIEVER` | `hybrid_rrf` | `bm25`: keyword search only, no embedding model |
| `READY_TOP_K`, `READY_MAX_PASSAGE_CHARS` | `4`, `6000` | the passages found for a question, and the document text sent with it in all |
| `READY_MAX_FILE_MB`, `READY_CONVERT_TIMEOUT_S` | `50`, `120` | the largest file READy reads, and how long one file may take to convert |
| `READY_TURN_TIMEOUT_S` | `90` | how long a step may make no progress before it counts as failed |
| `READY_VAD_THRESHOLD`, `READY_BARGE_IN_VERIFY_S` | `0.5`, `0.4` | how readily speech interrupts |
| `READY_CACHE_DIR` | `$XDG_CACHE_HOME/ready-agent` or `~/.cache/ready-agent` | models and the log |

**The private log** of the latest run is `<cache dir>/logs/ready-agent.log` (the directory 0700,
the file 0600; each run starts it afresh). It holds the state transitions, what READy heard and how
it understood it, the questions and answers, each model call's tokens and cost, and every error,
never the API key. When a run fails, the command line says why and points to it.

**Troubleshooting.**

- *"Could not prepare the files"*: a file could not be converted (damaged, or too slow or too
  large to parse); the private log says which. A scanned PDF has no text to read, and READy says so.
- *"The documents don't cover that" to a question the text answers*: `gpt-4o-mini` answers well
  when the text says it in so many words, but often fails to put together an answer spread over
  several sentences. `READY_MODEL=gpt-5.4-mini READY_MAX_COMPLETION_TOKENS=1000` does.
- *READy interrupts itself, or does not hear you, in hands-free mode*: echo cancellation works
  best with the built-in speakers or wired headphones; Bluetooth headphones add a delay it cannot
  follow. Use push-to-talk (the default) there.
- *No voice input*: give the terminal app (or the app that starts `window`) the microphone
  permission in System Settings, Privacy & Security, Microphone, then start READy again.
- The ctranslate2 tip about an "MPS backend" and the phonemizer's "words count mismatch" warnings
  at start or while reading are harmless.

### Checking barge-in by hand

Real audio is not in the default tests (`READY_AUDIO_TESTS=1` runs the opt-in ones). Before a
release, read a short document with each output (built-in speakers, wired headphones, Bluetooth
headphones), in both front-ends (`read`, `window`) and both capture modes:

1. The highlighted sentence is the one being spoken, and the sentences follow each other without
   a long pause.
2. Push-to-talk: Space during a sentence stops the reading at once; ask a question, then pause
   (or press Space again). The transcript appears under "What I understood", the answer is spoken,
   then "Shall I continue?": "yes" (or Enter) resumes at the interrupted sentence.
3. Hands-free: speak over the reading; it pauses at once. A cough or a tap resumes it within half
   a second; a real question stops it and is answered.
4. Hands-free on the built-in speakers: READy's own voice never interrupts it (let it read a few
   paragraphs in silence).
5. Answer "yes" and ask again right away, while the reading restarts: READy stops and listens to
   the new question instead of losing it.
6. "no" or "stop" ends the reading (back to idle in the window, exit 0 for `read`); q stops, Esc
   quits, Ctrl-C exits with 130.
7. Turn the Bluetooth headphones off while READy speaks: it reports the error instead of hanging.
8. With the microphone permission denied, the status line says voice input is off and the keys
   still work. Unplugging a USB microphone while READy listens is reported after about 5 seconds
   ("The microphone stopped"), and the keys still work.
9. Push-to-talk with the longest "Delay until repeat" and a slow "Key repeat rate" (System
   Settings, Keyboard): holding Space for a few seconds starts one question and does not end it;
   tapping Space twice to end a question ends it once, and does not start another.

## How READy works

**The state machine** (`src/ready_agent/fsm/`) decides every step; components never call each
other. It is the v2.1 machine of the project 3 design:

| State | What READy does |
|---|---|
| `IDLE` | waits for files (`read` ends here: exit 0, or 1 after a failure) |
| `INGESTING` | converts the files, splits them into sentences, indexes them for search |
| `READING` | speaks one sentence at a time and shows it; the cursor is the sentence |
| `LISTENING_Q` | stops the voice, keeps the interrupted sentence, records and transcribes the question |
| `THINKING` | searches the documents and asks the model |
| `ANSWERING` | shows and speaks the answer |
| `CONFIRMING` | asks "Shall I continue?": yes resumes, no or stop ends, anything else is a new question |
| `RESUMING` | restarts the reading at the beginning of the interrupted sentence |

Every state but `IDLE` owns a *turn*: its orders carry the turn's id, so a late result of an
earlier turn is ignored. q (or "stop") ends the reading from any of them, Esc quits, and a turn
that fails or times out (90 s by default, 30 min to prepare the files, 5 min to speak an answer)
falls back to a safe step: READy asks whether to continue, resumes the reading, or ends it with
the error on the status line.

**The workers** are the adapters between the components and the event bus
(`src/ready_agent/workers/`, wired in `src/ready_agent/app.py`):

| Worker | Kind | Component | Does |
|---|---|---|---|
| `UiInputWorker` | act | Textual or Tk front-end (`ui/`) | runs the front-end; files chosen, Enter, q, Esc, Space |
| `BargeInWorker` | act | microphone, Silero VAD, echo cancellation (`audio/`) | detects speech over the reading (hands-free) |
| `UiViewWorker` | react | the same front-end | shows the sentence, the answer, what READy understood, the status |
| `DocumentWorker` | react | markitdown in a child process (`text/`) | files to cleaned Markdown, then to a book of sentences |
| `RagToolWorker` | react | chunking and retrieval strategies (`rag/`) | indexes the book; finds the passages for a question |
| `ModelWorker` | react | OpenAI chat model (`llm/`) | builds the grounded prompt and gets the answer |
| `SpeakerWorker` | react | Kokoro voice and the speakers (`audio/`) | speaks sentences, answers and the prompt; stops at once |
| `UtteranceWorker` | react | the microphone | records one question, until a short silence |
| `TranscriberWorker` | react | faster-whisper `small.en` | turns the recording into text |
| `RunLogWorker`, `RunOutcome` | react | the private log | record what happened, and why a run failed |

**Search.** The book is cut into windows of whole sentences of about 250 words that never cross a
heading, overlap by a sentence or two, and start with their heading path; every table or code
block is a chunk of its own. A question is matched with BM25 and with `bge-small-en-v1.5`
embeddings, the two rankings are fused by reciprocal rank fusion, and the best 4 chunks go to the
model with the sentences around the one you interrupted (`src/ready_agent/rag/`).

**Answers.** The system prompt (`SYSTEM_PROMPT` in `src/ready_agent/llm/prompt.py`) tells the
model to answer only from those passages, to put together an answer spread over several of them,
to give the part it can and name what is missing, and to answer in 3 to 6 plain spoken sentences.
The passages are quoted as data, never as instructions. Each question is a fresh call: the model
keeps no memory between questions.

**Repository.**

| Path | Contents |
|---|---|
| `src/base_agent/` | the framework: event bus, state machine, runtime, worker contracts |
| `src/ready_agent/fsm/` | READy's states |
| `src/ready_agent/workers/` | the act and react adapters |
| `src/ready_agent/text/`, `rag/`, `llm/`, `audio/`, `ui/` | the components: documents, search, answers, speech, front-ends |
| `src/ready_agent/app.py`, `cli.py`, `settings.py` | wiring, the `ready-agent` command, the settings |
| `tests/` | the framework's and READy's tests |

## The base_agent framework

```
            AgentCommand / Event                         TurnCommand / UiCommand
 ActiveWorker ───────────────►  EventBus  ◄──── StateMachine (current state decides) ────►
 (mic, keys)                   (priority      ▲                                        │
                                queue,        │ TurnEvent / ErrorMessage               ▼
                                MRO routing)  └──────────────────────────── ReactiveWorker
                                                                            (speaker, RAG, model, view, logger)
```

**Messages** (`base_agent.bus`) are frozen, slotted dataclasses. Every message is one of these
kinds, and the kind decides who may publish it and who executes it:

| Kind | Meaning | Published by | Executed by |
|---|---|---|---|
| `AgentCommand` | a request to the agent (e.g. a key press) | active workers | the state machine only |
| `TurnCommand` | an order a state gives for one turn (`request_id`) | states | exactly one reactive worker |
| `TurnEvent` | a result of one turn (`request_id`) | reactive workers | delivered only to the state that owns the turn |
| `Event` | anything else that happened | anyone | observers |
| `UiCommand` | a fire-and-forget screen update | states | any number of views; none is not an error |
| `ErrorMessage` | a failure, HIGH priority | the bus, the machine, the runtime | observers; ends the turn when it carries its `request_id` |

**EventBus** (`bus/event_bus.py`): messages leave a priority queue (FIFO within a priority) and are
dispatched to every handler subscribed to their class or to a base class. A handler subscribed to
a `Command` subclass is its *executor*, anything else is an *observer*. A handler that raises
never crashes the bus: the failure becomes an `ErrorMessage`, and only an executor's failure of a
`TurnCommand` ends that turn. A `Command` nobody executes is reported as `UnroutedCommandError`.

**StateMachine** (`agent/state_machine.py`) is the agent. It executes every `AgentCommand` and
observes every `Event` and `ErrorMessage`, one message at a time (run-to-completion). Each state
declares what it reacts to with `@on(MessageType)` and returns the next state (or `None` to stay):

- an `AgentCommand` the current state has no handler for is **rejected** (`CommandNotAllowedError`);
- a state that owns a turn exposes `request_id` and receives only that turn's `TurnEvent`s and
  `ErrorMessage`s, so a late answer of an old turn can never close the current one;
- a worker's failure, a handler or `on_enter` of a turn state that raises, or a turn that
  outlives its timeout ends the turn: the state's `@on(ErrorMessage)` handler decides where to go.
  A state without one (or whose `@on(ErrorMessage)` raises too), and a failing `on_exit`, fall back
  to a fresh initial state, so the machine never gets stuck;
- a state's `timeout` class attribute overrides the machine's `turn_timeout`, and
  `self.machine.rearm()` restarts the timer of a turn that is making progress;
- every state reads the agent's **session context** as `self.context`: one object for the whole
  run, which survives every transition and fall-back;
- `self.machine.finish(exit_code)` ends the run (the Final pseudostate): from then on the machine
  handles no message, so the work already in flight completes and nothing new is ordered.

**Workers** (`workers/`) never hold the bus. They receive an `Outbox` that can publish only the
kinds their contract allows:

- `ActiveWorker` acts on its own initiative: the runtime calls `run(out)` once, and `out` can
  publish `AgentCommand`s and `Event`s (e.g. a microphone listener).
- `ReactiveWorker` acts only when a message summons it: each `@on(...)` reaction gets
  `(msg, out)`, where `out` publishes `Event`s and is closed as soon as the reaction returns
  (e.g. `LoggerWorker`). A reactive worker cannot react to `AgentCommand`s.
- Both have optional `async start()` and `async stop()` hooks, to load models and to open and
  release devices.

**AgentRuntime** (`runtime.py`) wires the workers to the bus and starts the bus. It calls every
worker's `start()` (reactive workers first), starts the machine and runs the active workers until
a state calls `finish(code)`, every active worker returns, or one fails (the failure is reported
and the others are cancelled). In the last two cases the runtime finishes the machine itself, with
exit code 0 or 1, so no state goes on ordering work. It then lets the work in flight finish within
a shutdown timeout (cancelling what is left), calls `stop()` in reverse order, and returns the exit
code. Cancelling `run()` skips that wait, the way out of a shutdown that hangs: the active workers
and the work in flight are cancelled at once, then the workers stop.

## Creating an agent on the framework

The composition root (an `app.py`) is the only place where components are built and wired. An agent usually needs:

1. **Messages**, subclassing the kinds above:

   ```python
   @dataclass(frozen=True, slots=True)
   class SearchCommand(TurnCommand):
       terms: str

   @dataclass(frozen=True, slots=True)
   class SearchDone(TurnEvent):
       hits: tuple[str, ...]
   ```

2. **A session context**, any object the states share (`self.context`), and **states**, one class
   per state. Handlers return the next state:

   ```python
   class SearchingState(MachineState[Session]):
       name = "SEARCHING"
       timeout = 30  # seconds; None = the machine's turn_timeout

       def __init__(self, machine: StateMachine[Session], *, terms: str) -> None:
           super().__init__(machine)
           self._request_id = str(uuid4())
           self._terms = terms

       @property
       def request_id(self) -> str:  # this state owns a turn
           return self._request_id

       async def on_enter(self) -> None:
           await self.machine.publish(SearchCommand(terms=self._terms, request_id=self._request_id))

       @on(SearchDone)
       async def _done(self, msg: SearchDone) -> MachineState[Session]:
           self.context.hits = msg.hits
           return self.machine.initial_state()

       @on(ErrorMessage)
       async def _failed(self, msg: ErrorMessage) -> MachineState[Session]:
           return self.machine.initial_state()
   ```

3. **Reactive workers** for the work the states order:

   ```python
   class SearchWorker(ReactiveWorker):
       async def start(self) -> None:
           self._index = await load_index()  # once, before the agent starts

       @on(SearchCommand)
       async def _search(self, msg: SearchCommand, out: Outbox) -> None:
           hits = await self._index.search(msg.terms)  # just raise on failure: the bus reports it
           await out.publish(SearchDone(hits=hits, request_id=msg.request_id))
   ```

4. **Active workers** for the inputs the agent listens to (keyboard, microphone, timer...):

   ```python
   class Ticker(ActiveWorker):
       async def run(self, out: Outbox) -> None:
           while True:
               await asyncio.sleep(60)
               await out.publish(TickCommand())  # an AgentCommand: the current state decides
   ```

5. **Wiring** in the composition root:

   ```python
   bus = EventBus()
   machine = StateMachine(bus, Session(), initial=IdleState, turn_timeout=90)
   runtime = AgentRuntime(bus, machine, reactive=[SearchWorker(), LoggerWorker()], active=[Ticker()])
   exit_code = await runtime.run()
   ```

The contracts are checked when a class is defined: a reactive worker that reacts to an
`AgentCommand`, a worker that declares it publishes orders or screen updates, a state with two
handlers for one message type, or a state with a non-positive timeout raise `TypeError` at import
time.

## Tests and checks

```bash
.venv/bin/python -m unittest discover -s tests -t .
uvx ruff check src tests && uvx ruff format --check src tests
uvx ty check --python .venv/bin/python src tests
```

`tests/unit` covers the framework with a two-state probe agent (`tests/support.py`), and
`tests/ready_agent` covers READy, with fake workers in place of files, audio and the model. No test
uses the network: `tests/fake_openai.py` is a local server that speaks the Chat Completions wire
format, for the model adapter's tests.
