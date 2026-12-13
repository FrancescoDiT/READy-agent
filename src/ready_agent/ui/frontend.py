"""The contract between a front-end and the UI adapters."""

from pathlib import Path
from typing import Protocol

from ready_agent.ui.screen import Action, Screen


class Controls(Protocol):
    """Where a front-end reports what the user asked for. Safe to call from any thread, any number
    of times; a call after the run is over does nothing."""

    def act(self, action: Action) -> None: ...

    def open(self, files: tuple[Path, ...]) -> None:
        """Read `files` as one book (the window's file picker)."""
        ...


class FrontEnd(Protocol):
    """A terminal UI or a window. render() may be called before run() starts: the front-end keeps
    the latest Screen and draws it once it is up."""

    def bind(self, controls: Controls) -> None:
        """Called once, before run(): where the user's actions go."""
        ...

    async def run(self) -> None:
        """Shows the front-end until the task is cancelled, which is how the run ends: then it
        closes and gives the terminal (or the window's thread) back before returning. It returns
        on its own, or raises, only if the front-end itself failed."""
        ...

    def render(self, screen: Screen) -> None:
        """Show `screen`. Called on the agent's event loop; a front-end that lives on another
        thread hands it over to that thread."""
        ...
