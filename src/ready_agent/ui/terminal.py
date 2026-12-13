"""TerminalUI: READy's Textual front-end, run on the agent's own event loop.

It draws what ui/panels.py makes of each Screen, as Content built from plain strings: nothing is
parsed as markup, and panels.plain() has left no character that a terminal would obey (Textual
strips only a few control codes, and lets ESC through)."""

import asyncio
from functools import partial
from typing import ClassVar, Final

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import VerticalScroll
from textual.content import Content
from textual.geometry import Region
from textual.widgets import Footer, Static

from ready_agent.ui.frontend import Controls
from ready_agent.ui.panels import DIM, DONE, HEADING, LABEL, SPOKEN, TALK, Span, View
from ready_agent.ui.screen import Action, Screen

_STYLES: Final = {HEADING: "bold", SPOKEN: "reverse", DIM: "dim", LABEL: "bold"}
_ALERT: Final = "bold red"
# the actions of ReadyApp's keys that are not always on
_GATED: Final = {
    "continue_reading": Action.CONTINUE,
    "stop_reading": Action.STOP,
    "talk": Action.TALK,
    "end_talk": Action.TALK,
}
# Space has a binding for each View.talk_label, so that the footer names what it does now
_TALK_LABELS: Final = {"talk": TALK, "end_talk": DONE}


def _content(spans: tuple[Span, ...]) -> Content:
    """`spans` as Content made of plain strings, each styled by its tags: never parsed as markup."""
    return Content.assemble(
        *((span.text, " ".join(_STYLES[tag] for tag in span.tags)) if span.tags else span.text for span in spans)
    )


def spoken_rows(spans: tuple[Span, ...], width: int) -> tuple[int, int] | None:
    """The first and the last row of the spoken sentence in `spans` wrapped at `width`, or None when
    no sentence is spoken or there is no room at all. Wrapping is greedy, so the text up to a point
    wraps alone as it does in the whole: the rows of what comes before, and through, the sentence
    tell where it is."""
    if width < 1:
        return None
    for place, span in enumerate(spans):
        if SPOKEN in span.tags:
            first = len(_content(spans[:place]).wrap(width)) - 1
            last = len(_content(spans[: place + 1]).wrap(width)) - 1
            return first, last
    return None


class LivePanel(VerticalScroll):
    """The paragraph being read, which keeps the sentence being spoken in view.

    It scrolls to the sentence once its text is drawn, and again each time the layout changes where
    the sentence is or how much of the text fits: the terminal resized, the answer panel taking
    room, a new paragraph laid out, the text wrapping anew, the scrollbar coming or going. A draw is
    laid out only after it is made, so a draw that changes the layout is put right by the layout
    itself. Scrolling changes none of these: the user's own scrolling is left alone until the next
    sentence."""

    def __init__(self) -> None:
        super().__init__(id="live", classes="panel")
        self.border_title = "Reading"
        self._spans: tuple[Span, ...] = ()

    def compose(self) -> ComposeResult:
        yield Static(id="live-text")

    def show(self, spans: tuple[Span, ...]) -> None:
        if spans == self._spans:
            return  # another panel changed: the user's own scrolling is left alone
        self._spans = spans
        self.query_one("#live-text", Static).update(_content(spans))
        self.call_after_refresh(self._reveal_spoken)

    def on_resize(self) -> None:
        self._reveal_spoken()

    def watch_virtual_size(self) -> None:
        # Called while the layout is applied, before the panel knows the new size of its viewport.
        self.call_later(self._reveal_spoken)

    def _reveal_spoken(self) -> None:
        """Scroll the sentence being spoken into view, at the text's width as it is laid out now."""
        text = self.query_one("#live-text", Static)
        rows = spoken_rows(self._spans, text.content_region.width)
        if rows is not None:
            first, last = rows
            where = text.virtual_region
            self.scroll_to_region(
                Region(where.x, where.y + first, where.width, last - first + 1), animate=False, immediate=True
            )


class AnswerPanel(VerticalScroll):
    """The question and the answer, which may not fit: the panel takes at most half the terminal.

    Each new answer is shown from its end, and the panel stays at the end while the layout changes
    (the terminal resized, the text wrapping anew) until the user scrolls it (Textual's anchor). The
    prompt to continue is on the panel's border, where no answer can push it out of sight."""

    def __init__(self) -> None:
        super().__init__(id="answer", classes="panel")
        self.border_title = "Answer"
        self._spans: tuple[Span, ...] = ()

    def compose(self) -> ComposeResult:
        yield Static(id="answer-text")

    def on_mount(self) -> None:
        self.anchor()

    def show(self, spans: tuple[Span, ...], prompt: str) -> None:
        self.border_subtitle = Content(prompt)
        if spans == self._spans:
            return  # another panel changed: the user's own scrolling is left alone
        self._spans = spans
        self.query_one("#answer-text", Static).update(_content(spans))
        self.scroll_end(animate=False)  # once the new text is laid out; anchored again if it was let go


class ReadyApp(App[None]):
    """The three panels, the status line and a footer of the keys that work now.

    The paragraph being read scrolls and keeps the sentence being spoken in view (LivePanel);
    "Sentence i of N" is on the panel's border, so neither is ever out of sight. The answer scrolls
    too, shown from its end, and "Shall I continue?" is on its panel's border (AnswerPanel).

    It never exits by itself: every way out (Esc, Ctrl-D, Ctrl-C, and Textual's own Ctrl-Q) is
    reported to `controls` as an Action, and the run decides; TerminalUI.run exits the app when the
    run is over. The command palette is off, so it cannot offer a way out either."""

    CSS = """
    .panel {
        border: round $primary;
        padding: 0 1;
    }
    #live {
        height: 1fr;
        scrollbar-size-vertical: 1;
    }
    #answer {
        height: auto;
        max-height: 50%;
        scrollbar-size-vertical: 1;
        border-subtitle-style: bold;
    }
    #heard {
        height: auto;
    }
    #status {
        height: auto;
        max-height: 3;
        padding: 0 1;
        background: $panel;
    }
    """
    ENABLE_COMMAND_PALETTE = False
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("enter", "continue_reading", "Continue"),
        Binding("space", "talk", TALK),
        Binding("space", "end_talk", DONE),
        Binding("q", "stop_reading", "Stop"),
        Binding("escape,ctrl+d", "quit", "Quit"),
        Binding("ctrl+q", "quit", show=False, priority=True),
        Binding("ctrl+c", "interrupt", show=False, priority=True),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.controls: Controls | None = None
        self._screen: Screen | None = None  # the latest Screen
        self._shown: View | None = None  # what the user sees, which decides the keys that work
        self._redraw_pending = False

    def compose(self) -> ComposeResult:
        yield LivePanel()
        yield AnswerPanel()
        heard = Static(id="heard", classes="panel")
        heard.border_title = "What I understood"
        yield heard
        yield Static(id="status")
        yield Footer()

    def on_mount(self) -> None:
        self._draw()

    def show(self, screen: Screen) -> None:
        """Draw `screen`, also before the app runs (then once it is mounted). The drawing runs in
        the app's own message loop, once for a burst of screens, with the latest."""
        self._screen = screen
        if not self._redraw_pending:
            self._redraw_pending = self.call_later(self._draw)

    def _draw(self) -> None:
        self._redraw_pending = False
        if self._screen is None:
            return
        view = View.of(self._screen)
        live = self.query_one(LivePanel)
        live.border_subtitle = Content(view.progress)
        live.show(view.live)
        self.query_one(AnswerPanel).show(view.answer, view.prompt)
        self.query_one("#heard", Static).update(_content(view.heard))
        self.query_one("#status", Static).update(Content.styled(view.status_line, _ALERT if view.alert else ""))
        self._shown = view
        self.refresh_bindings()

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        """Only the keys that work now run, and only they are in the footer; of Space's two
        bindings, the one named by View.talk_label."""
        gated = _GATED.get(action)
        if gated is None:
            return True
        shown = self._shown
        if shown is None or not shown.allows(gated):
            return False
        label = _TALK_LABELS.get(action)
        return label is None or label == shown.talk_label

    def action_continue_reading(self) -> None:
        self._act(Action.CONTINUE)

    def action_stop_reading(self) -> None:
        self._act(Action.STOP)

    def action_talk(self) -> None:
        self._act(Action.TALK)

    def action_end_talk(self) -> None:
        self._act(Action.TALK)

    async def action_quit(self) -> None:
        """Textual's own quit action, here a request to quit like Esc."""
        self._act(Action.QUIT)

    def action_interrupt(self) -> None:
        self._act(Action.INTERRUPT)

    def _act(self, action: Action) -> None:
        if self.controls is not None:
            self.controls.act(action)


class TerminalUI:
    """The FrontEnd in a terminal: a ReadyApp run with run_async() on the agent's event loop."""

    def __init__(self) -> None:
        self._app = ReadyApp()

    @property
    def app(self) -> ReadyApp:
        """The Textual app (tests drive it with run_test())."""
        return self._app

    def bind(self, controls: Controls) -> None:
        self._app.controls = controls

    def render(self, screen: Screen) -> None:
        self._app.show(screen)

    async def run(self) -> None:
        """Show the app until cancelled. Textual would swallow the cancellation, so the app runs in
        a task of its own: on cancellation it is asked to exit, and given the time to restore the
        terminal, before the cancellation goes on.

        run_async() installs asyncio's eager task factory on the loop, which is the agent's, before
        its first await. So the app's task is started eagerly: its first step, which runs up to that
        await, is over by the time the task is made, and the factory before it is put back right
        then, before any other task takes a step (and again at the end). The bus thus dispatches the
        same way with every front-end."""
        loop = asyncio.get_running_loop()
        restore = partial(loop.set_task_factory, loop.get_task_factory())
        try:
            running = asyncio.Task(self._serve(), loop=loop, name="terminal UI", eager_start=True)
            restore()
            await asyncio.shield(running)
        except asyncio.CancelledError:
            self._app.exit()
            await running
            raise
        finally:
            restore()

    async def _serve(self) -> None:
        await self._app.run_async()
