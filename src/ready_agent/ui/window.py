"""The Tkinter window: the terminal UI's panels and keys, with an "Open file" button.

Tk must own the main thread on macOS, so the window lives there and the agent's loop runs in a
second thread. Nothing on the agent's thread touches Tk: render() leaves the newest Screen in a
slot that the Tk thread polls with root.after, drawing only the latest, and the end of run() is a
flag that the same poll reads. The user's actions go the other way through Controls, which may be
called from any thread. What each panel shows for a Screen (panels.View, as in the terminal UI),
the hand-over between the threads (Bridge) and the SIGINTs (Sigints) hold no Tk object, so they
are tested without a display."""

import asyncio
import signal
import threading
import tkinter as tk
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tkinter import filedialog, ttk
from tkinter import font as tkfont
from types import FrameType
from typing import Final

from ready_agent.text.convert import SUPPORTED_EXTENSIONS
from ready_agent.ui.frontend import Controls
from ready_agent.ui.panels import DIM, HEADING, LABEL, SEPARATOR, SPOKEN, TALK, Span, View
from ready_agent.ui.screen import Action, Screen

TITLE: Final = "READy"
GEOMETRY: Final = "820x640"
POLL_MS: Final = 50  # how soon Tk sees a new Screen, the end of the run or a SIGINT
FILE_TYPES: Final = (("Documents", " ".join(f"*{extension}" for extension in SUPPORTED_EXTENSIONS)),)
# The plan's keys, the terminal UI's too. Each does what its button does.
KEYS: Final = (
    ("<Return>", Action.CONTINUE),
    ("<KP_Enter>", Action.CONTINUE),
    ("q", Action.STOP),
    ("<Escape>", Action.QUIT),
    ("<Control-d>", Action.QUIT),
    ("<space>", Action.TALK),
)
IDLE_HINT: Final = "Open a file to have it read aloud."
LIVE_TITLE: Final = "Reading"
ANSWER_TITLE: Final = "Answer"

_SPOKEN_BACKGROUND: Final = "#ffd966"
_SPOKEN_FOREGROUND: Final = "#000000"  # readable on the highlight in light and dark mode alike
_DIM_FOREGROUND: Final = "#808080"
_WARNING_FOREGROUND: Final = "#c62828"


class Sigints:
    """The SIGINTs that arrive while the window runs. The handler only counts them, since one that
    called Controls or Tk could re-enter a call it interrupted; Tk's poll acts on the count: the
    first is reported as Action.INTERRUPT, and a second closes the window, after which mainloop()
    raises KeyboardInterrupt (the way out of a shutdown that hangs)."""

    __slots__ = ("_count", "_reported")

    def __init__(self) -> None:
        self._count = 0
        self._reported = False

    @contextmanager
    def handled(self) -> Generator[None]:
        """Count SIGINT meanwhile (on the main thread); the handler before is back after, in any case."""
        previous = signal.signal(signal.SIGINT, self._on_sigint)
        try:
            yield
        finally:
            signal.signal(signal.SIGINT, signal.SIG_DFL if previous is None else previous)

    def take_interrupt(self) -> bool:
        """Whether the first SIGINT came and is yet to be reported: true once."""
        if self._count and not self._reported:
            self._reported = True
            return True
        return False

    @property
    def aborted(self) -> bool:
        """A second SIGINT came."""
        return self._count > 1

    def _on_sigint(self, signum: int, frame: FrameType | None) -> None:
        self._count += 1


class Bridge:
    """The hand-over between the agent's thread and Tk's, with no Tk object in it. The agent's
    thread leaves the newest Screen and, once the run is over, says so; Tk's thread takes them on
    each poll and reports the user's actions to the Controls bound here."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._screen: Screen | None = None
        self._controls: Controls | None = None
        self._over = threading.Event()

    def bind(self, controls: Controls) -> None:
        self._controls = controls

    def post(self, screen: Screen) -> None:
        """Leave `screen` for Tk in place of any it has not taken yet: only the newest is drawn."""
        with self._lock:
            self._screen = screen

    def take(self) -> Screen | None:
        """The Screen posted since the last take, if any."""
        with self._lock:
            screen, self._screen = self._screen, None
        return screen

    async def serve(self) -> None:
        """Wait until cancelled, which is how the run ends, then tell Tk that it is over."""
        try:
            await asyncio.Event().wait()
        finally:
            self._over.set()

    @property
    def over(self) -> bool:
        return self._over.is_set()

    def act(self, action: Action) -> None:
        """Report `action`; before bind() there is nobody to tell, and it is dropped."""
        controls = self._controls
        if controls is not None:
            controls.act(action)

    def open(self, files: tuple[Path, ...]) -> None:
        controls = self._controls
        if controls is not None:
            controls.open(files)


class Window:
    """READy's window, a FrontEnd. Build it and call mainloop() on the main thread; bind(),
    render() and run() are for the agent's thread, and never touch Tk."""

    def __init__(self) -> None:
        self._bridge = Bridge()
        self._shown: View | None = None
        self._open = True
        self._sigints = Sigints()
        self._picking = False  # the file picker is open: the window waits for it before closing
        self._poll_id: str | None = None
        self._root = root = tk.Tk()
        root.title(TITLE)
        root.geometry(GEOMETRY)
        root.columnconfigure(0, weight=1)

        bar = ttk.Frame(root, padding=(6, 6, 6, 0))
        bar.grid(row=0, column=0, sticky="ew")
        # No button takes the focus: Space and Enter would press the focused one besides the key's own action.
        self._open_button = _button(bar, "Open file…", self._choose_file)
        self._continue_button = _button(bar, "Continue (Enter)", partial(self._request, Action.CONTINUE))
        self._stop_button = _button(bar, "Stop (q)", partial(self._request, Action.STOP))
        self._talk_button = _button(bar, _talk_text(TALK), partial(self._request, Action.TALK))
        buttons = (self._open_button, self._continue_button, self._stop_button, self._talk_button)
        for column, button in enumerate(buttons):
            button.grid(row=0, column=column, padx=(0, 6))
        self._talk_button.grid_remove()

        font = tkfont.nametofont("TkTextFont").actual()
        bold = (font["family"], font["size"], "bold")
        self._live_frame, self._live = _panel(root, LIVE_TITLE, row=1, height=12, bold=bold)
        self._answer_frame, self._answer = _panel(root, ANSWER_TITLE, row=2, height=7, bold=bold)
        _, self._heard = _panel(root, "What I understood", row=3, height=5, bold=bold)
        self._status = ttk.Label(root, anchor=tk.W, padding=(8, 2, 8, 6))
        self._status.grid(row=4, column=0, sticky="ew")

        root.protocol("WM_DELETE_WINDOW", self._quit)
        for key, action in KEYS:
            root.bind(key, partial(self._on_key, action))

    def bind(self, controls: Controls) -> None:
        self._bridge.bind(controls)

    def render(self, screen: Screen) -> None:
        self._bridge.post(screen)

    async def run(self) -> None:
        """Wait until cancelled, then have the Tk thread close the window: mainloop() returns."""
        await self._bridge.serve()

    def mainloop(self) -> None:
        """Run the window on this thread, the main one, until the run is over or the window is
        closed. Meanwhile the first SIGINT reports Action.INTERRUPT, and a second one closes the
        window and raises KeyboardInterrupt here once Tk has stopped (Python runs the handler
        between Tk's events, at the latest on the next poll); the previous handler is back on
        return, in any case."""
        if not self._open:
            return
        with self._sigints.handled():
            try:
                self._poll()
                if self._open:
                    self._root.mainloop()
            finally:
                self._close()
        if self._sigints.aborted:
            raise KeyboardInterrupt

    def _poll(self) -> None:
        self._poll_id = None
        if (self._bridge.over or self._sigints.aborted) and not self._picking:
            self._close()
            return
        self._poll_id = self._root.after(POLL_MS, self._poll)
        if self._sigints.take_interrupt():
            self._bridge.act(Action.INTERRUPT)
        screen = self._bridge.take()
        if screen is not None:
            self._draw(View.of(screen, idle_hint=IDLE_HINT))

    def _draw(self, view: View) -> None:
        shown = self._shown
        # a panel is refilled only when it changed, so the others keep their scrolling and selection
        if shown is None or view.progress != shown.progress:
            # on the frame, where scrolling to the sentence being spoken cannot hide it
            self._live_frame.configure(text=_title(LIVE_TITLE, view.progress))
        if shown is None or view.live != shown.live:
            _fill(self._live, view.live)
            if self._live.tag_ranges(SPOKEN):
                self._live.see(f"{SPOKEN}.last")
                self._live.see(f"{SPOKEN}.first")
        if shown is None or view.prompt != shown.prompt:
            # on the frame too, where no answer, however long, can push it out of sight
            self._answer_frame.configure(text=_title(ANSWER_TITLE, view.prompt))
        if shown is None or view.answer != shown.answer:
            _fill(self._answer, view.answer)
            self._answer.see(tk.END)  # an answer too long for the panel is shown from its end
        if shown is None or view.heard != shown.heard:
            _fill(self._heard, view.heard)
            self._heard.see(tk.END)
        self._status.configure(text=view.status_line, foreground=_WARNING_FOREGROUND if view.alert else "")
        _enable(self._open_button, on=view.can_open)
        _enable(self._continue_button, on=view.can_continue)
        _enable(self._stop_button, on=view.can_stop)
        _enable(self._talk_button, on=view.can_talk)
        self._talk_button.configure(text=_talk_text(view.talk_label))
        if view.talk_shown:
            self._talk_button.grid()
        else:
            self._talk_button.grid_remove()
        self._shown = view

    def _on_key(self, action: Action, _event: tk.Event[tk.Misc]) -> None:
        if action is Action.QUIT:
            self._quit()
        else:
            self._request(action)

    def _request(self, action: Action) -> None:
        """A button or its key: reported only when the button is on in what the user sees."""
        if self._shown is not None and self._shown.allows(action):
            self._bridge.act(action)

    def _choose_file(self) -> None:
        if self._shown is None or not self._shown.can_open:
            return
        self._picking = True
        try:
            chosen = filedialog.askopenfilename(parent=self._root, title="Open a document", filetypes=FILE_TYPES)
        finally:
            self._picking = False
        if chosen:  # "" (or an empty tuple, on some systems) when cancelled
            self._bridge.open((Path(chosen),))

    def _quit(self) -> None:
        """The window closed, or Escape: the program ends."""
        self._bridge.act(Action.QUIT)
        self._close()

    def _close(self) -> None:
        if not self._open:
            return
        self._open = False
        if self._poll_id is not None:
            self._root.after_cancel(self._poll_id)
            self._poll_id = None
        self._root.destroy()


def _button(parent: tk.Misc, text: str, command: Callable[[], object]) -> ttk.Button:
    button = ttk.Button(parent, text=text, command=command, takefocus=False)
    button.state(["disabled"])
    return button


def _enable(button: ttk.Button, *, on: bool) -> None:
    button.state(["!disabled"] if on else ["disabled"])


def _title(title: str, detail: str) -> str:
    """A panel's title, with what must stay in sight however its text scrolls (if any)."""
    return f"{title}{SEPARATOR}{detail}" if detail else title


def _talk_text(label: str) -> str:
    """The Talk button's text: what Space does now, and the key, as the other buttons name theirs."""
    return f"{label} (Space)"


def _panel(
    root: tk.Tk, title: str, *, row: int, height: int, bold: tuple[str, int, str]
) -> tuple[ttk.LabelFrame, tk.Text]:
    """A titled, read-only, scrolling text panel in `row` of the window, growing with `height`:
    its frame, which bears the title, and its text."""
    frame = ttk.LabelFrame(root, text=title, padding=4)
    frame.grid(row=row, column=0, sticky="nsew", padx=6, pady=(6, 0))
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    root.rowconfigure(row, weight=height)
    text = tk.Text(
        frame, height=height, wrap=tk.WORD, state=tk.DISABLED, takefocus=False, borderwidth=0, highlightthickness=0
    )
    scrollbar = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=text.yview)
    text.configure(yscrollcommand=scrollbar.set, padx=6, pady=4)
    text.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")
    text.tag_configure(HEADING, font=bold)
    text.tag_configure(LABEL, font=bold)
    text.tag_configure(DIM, foreground=_DIM_FOREGROUND)
    text.tag_configure(SPOKEN, background=_SPOKEN_BACKGROUND, foreground=_SPOKEN_FOREGROUND)
    return frame, text


def _fill(text: tk.Text, spans: tuple[Span, ...]) -> None:
    """Replace what `text` shows with `spans`; it is editable only meanwhile."""
    text.configure(state=tk.NORMAL)
    text.delete("1.0", tk.END)
    for span in spans:
        text.insert(tk.END, span.text, span.tags)
    text.configure(state=tk.DISABLED)
