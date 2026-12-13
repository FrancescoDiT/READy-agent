# READy-agent

READy reads your documents aloud one sentence at a time. Speak (or press Space) and it stops,
answers your question from the documents, asks "Shall I continue?", and resumes at the sentence you
interrupted. It is built on `base_agent`, a small framework for event-driven agents kept in the
same repository (its template is the `upstream` remote, base-agent).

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
- `self.machine.finish(exit_code)` ends the run (the Final pseudostate).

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
and the others are cancelled). It then lets the work in flight finish within a shutdown timeout
(cancelling what is left), calls `stop()` in reverse order, and returns the exit code; a
`finish(code)` reached while the work in flight finishes still sets it. Cancelling `run()` shuts
down the same way.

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
