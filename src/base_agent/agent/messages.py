"""The events the framework itself publishes. An agent defines its own messages in its own package,
subclassing the kinds in base_agent.bus: AgentCommand for requests to the agent, TurnCommand for
orders a state gives to a worker, TurnEvent for results of a turn, Event for anything else that
happened, UiCommand for screen updates."""

from dataclasses import dataclass

from base_agent.bus.bus_message import Event, TurnEvent


# Published by the state machine on every state entry: it makes the trajectory readable.
@dataclass(frozen=True, slots=True)
class StateTransition(Event):
    from_state: str | None  # None on the very first entry
    to_state: str


# One per model call. The usage fields are None when the provider does not report them;
# cached_tokens is the part of the prompt served from the provider's prompt cache (KV cache).
@dataclass(frozen=True, slots=True)
class Trajectory(TurnEvent):
    step: int
    model: str
    sent_messages: int
    latency_s: float
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
