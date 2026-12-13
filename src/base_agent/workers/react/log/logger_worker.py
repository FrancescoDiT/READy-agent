import time
import unicodedata
from functools import singledispatchmethod
from itertools import count
from typing import Final, TextIO

from base_agent.agent.messages import StateTransition, Trajectory
from base_agent.bus.bus_message import BusMessage, Command, ErrorMessage, Event, UiCommand
from base_agent.bus.handlers import on
from base_agent.bus.outbox import Outbox
from base_agent.workers.reactive_worker import ReactiveWorker

# bidirectional overrides can make printed text read differently from what it is ("Trojan Source")
_BIDI_CONTROLS: Final = frozenset(map(chr, (*range(0x202A, 0x202F), *range(0x2066, 0x206A))))


def safe(text: str, *, keep_newlines: bool = False) -> str:
    """Make untrusted text (model output, user input, error messages) inert on a terminal: control
    characters (escape sequences, C1 codes, carriage returns...) and bidi overrides are shown as
    escapes instead of being interpreted."""
    kept = "\n\t" if keep_newlines else "\t"
    return "".join(
        ch
        if ch in kept or (unicodedata.category(ch) != "Cc" and ch not in _BIDI_CONTROLS)
        else ch.encode("unicode_escape").decode("ascii")
        for ch in text
    )


def clip(text: str, limit: int = 80) -> str:
    text = safe(" ".join(text.split()))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def opt(value: object) -> str:
    return "-" if value is None else str(value)


def row(kind: str, name: str, detail: str = "") -> str:
    return f"{kind:<8} {name:<16} {detail}".rstrip()


class LoggerWorker(ReactiveWorker):
    """Trajectory printer: one line per bus message, on stdout unless another stream is given.

    A single reaction to BusMessage receives every message (the bus walks the MRO), and
    singledispatchmethod then picks the renderer registered for the closest class. An agent adds
    renderers for its own message types in a subclass: a subclass's own `render` (decorated with
    @singledispatchmethod) registers them and hands every other message to `super().render(msg)`,
    where a type without a renderer falls back to the closest registered ancestor (Event, Command,
    UiCommand or BusMessage). The subclass is consulted first, so it should register only its own
    types: a renderer it registers for a framework kind (say TurnEvent) also takes over that kind's
    subclasses (Trajectory). Every externally sourced text must go through safe()/clip() before it
    reaches the terminal."""

    def __init__(self, *, stream: TextIO | None = None) -> None:
        self._stream = stream  # None = sys.stdout at print time
        self._t0 = time.monotonic()
        self._lines = count(1)

    @on(BusMessage)
    async def _log(self, msg: BusMessage, out: Outbox) -> None:
        elapsed = msg.timestamp - self._t0
        print(f"{next(self._lines):>3} +{elapsed:7.3f}s  {self.render(msg)}", file=self._stream, flush=True)

    @singledispatchmethod
    def render(self, msg: BusMessage) -> str:
        return row("MSG", type(msg).__name__, f"prio={msg.priority}")

    @render.register
    def _(self, msg: Event) -> str:
        return row("EVENT", type(msg).__name__)

    @render.register
    def _(self, msg: Command) -> str:
        return row("COMMAND", type(msg).__name__)

    @render.register
    def _(self, msg: UiCommand) -> str:
        return row("UI", type(msg).__name__)

    @render.register
    def _(self, msg: Trajectory) -> str:
        return row(
            "STEP",
            "Trajectory",
            f"#{msg.request_id} step={msg.step} model={clip(msg.model, 40)} messages={msg.sent_messages} "
            f"tokens={opt(msg.prompt_tokens)}(cached {opt(msg.cached_tokens)})->{opt(msg.completion_tokens)} "
            f"finish={clip(opt(msg.finish_reason), 20)} cost={opt(msg.cost_usd)} {msg.latency_s:.3f}s",
        )

    @render.register
    def _(self, msg: StateTransition) -> str:
        return row("STATE", f"{msg.from_state or '(start)'} -> {msg.to_state}")

    @render.register
    def _(self, msg: ErrorMessage) -> str:
        trigger = msg.trigger.__name__ if msg.trigger else "-"
        turn = f"#{msg.request_id} " if msg.request_id else ""
        return row(
            "ERROR",
            clip(msg.source, 60),
            f"{turn}on {trigger}: {type(msg.error).__name__}: {clip(str(msg.error))}",
        )
