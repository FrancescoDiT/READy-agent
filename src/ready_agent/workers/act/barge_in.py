"""BargeInWorker: the microphone's lifecycle, and the barge-in events of hands-free mode."""

import asyncio
import logging
from typing import Final

from base_agent.bus import Event, Outbox
from base_agent.workers import ActiveWorker
from ready_agent.audio.listener import BargeIn, Listener, MicrophoneError
from ready_agent.messages import AudioUnavailable, BargeInCleared, BargeInDetected, BargeInSuspected
from ready_agent.session import CaptureMode

_EVENTS: Final[dict[BargeIn, type[Event]]] = {
    BargeIn.SUSPECTED: BargeInSuspected,
    BargeIn.DETECTED: BargeInDetected,
    BargeIn.CLEARED: BargeInCleared,
}

_log = logging.getLogger(__name__)


class BargeInWorker(ActiveWorker):
    """Opens the shared Listener at start and closes it at stop. In hands-free mode it publishes
    what the listener hears over the narration; in push-to-talk mode Space does that (from the
    UI) and this worker publishes no barge-in event.

    A microphone that cannot be used never aborts the run: it is reported once as
    AudioUnavailable, and READy goes on with the keys."""

    publishes = (BargeInSuspected, BargeInDetected, BargeInCleared, AudioUnavailable)

    def __init__(self, listener: Listener, *, capture_mode: CaptureMode) -> None:
        self._listener = listener
        self._hands_free = capture_mode is CaptureMode.HANDS_FREE
        self._events: asyncio.Queue[Event] = asyncio.Queue()

    async def start(self) -> None:
        loop = asyncio.get_running_loop()

        # both run in the listener's thread: they only hand the event over to the loop
        def heard(what: BargeIn) -> None:
            loop.call_soon_threadsafe(self._events.put_nowait, _EVENTS[what]())

        def failed(reason: str) -> None:
            loop.call_soon_threadsafe(self._events.put_nowait, AudioUnavailable(device="microphone", reason=reason))

        try:
            await asyncio.to_thread(
                self._listener.open, on_barge_in=heard if self._hands_free else None, on_failure=failed
            )
        except MicrophoneError as exc:
            _log.warning("voice input is off: %s", exc)
            self._events.put_nowait(AudioUnavailable(device="microphone", reason=str(exc)))
        except BaseException:
            # failed, or cancelled while the device opens (Ctrl-C at start-up): the runtime will not
            # call stop() for a worker that did not start, and the open may still be going on in
            # its thread. Closed now, the listener closes what that open opens.
            await asyncio.to_thread(self._listener.close)
            raise

    async def run(self, out: Outbox) -> None:
        while True:
            await out.publish(await self._events.get())

    async def stop(self) -> None:
        await asyncio.to_thread(self._listener.close)
