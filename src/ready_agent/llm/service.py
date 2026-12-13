"""The model behind READy's answers: one stateless chat-completion call, with its usage and cost.

A failure becomes one of three short errors (ModelTimeoutError, EmptyAnswerError, ModelCallError)
that are safe to show and to log: errors travel to every bus subscriber and reach the screen."""

import asyncio
import ipaddress
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, Protocol, assert_never
from urllib.parse import urlsplit

import openai
from openai import AsyncOpenAI, DefaultAsyncHttpxClient
from openai.types.chat import ChatCompletion, ChatCompletionMessageParam

MAX_ERROR_CHARS: Final = 300  # of the provider's own text in an error message

type Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True, slots=True)
class Completion:
    """One reply of the model. The usage fields are None when the provider does not report them;
    cached_tokens is the part of the prompt served from the provider's prompt cache. cost_usd is
    None for a model without a known price."""

    text: str
    model: str  # the model that answered: often a dated snapshot of the one asked for
    finish_reason: str | None
    prompt_tokens: int | None
    cached_tokens: int | None
    completion_tokens: int | None
    latency_s: float
    cost_usd: float | None = None


class LLMService(Protocol):
    """What READy needs from a language model: one stateless completion at a time."""

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        """The model's reply to `messages`. Raises ModelTimeoutError, EmptyAnswerError or
        ModelCallError."""

    async def aclose(self) -> None:
        """Release the connections; the service is not used afterwards."""


class ModelTimeoutError(TimeoutError):
    """The model did not reply in time."""


class EmptyAnswerError(ValueError):
    """The model replied with nothing to say. `completion` keeps the reply when there was one: the
    call was billed all the same, so it is still traced."""

    def __init__(self, message: str, *, completion: Completion | None = None) -> None:
        super().__init__(message)
        self.completion = completion


class ModelCallError(RuntimeError):
    """The provider rejected or failed the call, or could not be reached.

    It carries only the HTTP status and a sanitised message, never the SDK exception: that one
    references the HTTP request and response, and errors travel to every bus subscriber."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million tokens."""

    input: float
    cached_input: float
    output: float


# The published prices of the models READy has been used with. A model missing here still works:
# its calls only report no cost.
PRICES: Final[Mapping[str, Price]] = MappingProxyType(
    {
        "gpt-4o-mini": Price(input=0.15, cached_input=0.075, output=0.60),
        "gpt-5.4-mini": Price(input=0.75, cached_input=0.075, output=4.50),
    },
)

_SNAPSHOT: Final = re.compile(r"-\d{4}-\d{2}-\d{2}$")  # the date suffix of a model snapshot


def cost_usd(
    model: str,
    prompt_tokens: int | None,
    cached_tokens: int | None,
    completion_tokens: int | None,
    prices: Mapping[str, Price] = PRICES,
) -> float | None:
    """What a call cost, at the price of `model` or of the model a dated snapshot belongs to (the
    API answers "gpt-4o-mini" with "gpt-4o-mini-2024-07-18"). None for an unknown model or a reply
    without usage."""
    price = prices.get(model) or prices.get(_SNAPSHOT.sub("", model))
    if price is None or prompt_tokens is None or completion_tokens is None:
        return None
    cached = min(cached_tokens or 0, prompt_tokens)
    dollars = (prompt_tokens - cached) * price.input + cached * price.cached_input + completion_tokens * price.output
    return dollars / 1_000_000


class OpenAIService:
    """LLMService over the OpenAI Chat Completions API, or any server that speaks it (through
    OPENAI_BASE_URL).

    Without `client`, the SDK builds one from the environment: it reads OPENAI_API_KEY and
    OPENAI_BASE_URL itself, so the key never passes through READy's code, and aclose() closes that
    client. An injected client (tests) is used as it is: its owner chose its retries and timeout,
    and closes it. `call_timeout_s` bounds a whole call, the SDK's retries included."""

    def __init__(
        self,
        *,
        model: str,
        max_completion_tokens: int,
        call_timeout_s: float,
        max_retries: int,
        client: AsyncOpenAI | None = None,
        prices: Mapping[str, Price] = PRICES,
    ) -> None:
        if not model.strip():
            raise ValueError("model must not be empty")
        if max_completion_tokens < 1 or not call_timeout_s > 0:
            raise ValueError("max_completion_tokens and call_timeout_s must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must not be negative")
        self._model = model
        self._max_completion_tokens = max_completion_tokens
        self._call_timeout_s = call_timeout_s
        self._prices = prices
        # what aclose() closes: the clients this service built, never an injected one
        self._owned: tuple[AsyncOpenAI, ...] = ()
        if client is None:
            self._owned = _clients_from_env(call_timeout_s, max_retries)
            client = self._owned[-1]
        self._client = client

    async def complete(self, messages: Sequence[ChatMessage]) -> Completion:
        if not messages:
            raise ValueError("there is nothing to send to the model")
        started = time.monotonic()
        response = await self._create([_to_param(m) for m in messages])
        completion = self._completion(response, time.monotonic() - started)
        if not completion.text.strip():
            if completion.finish_reason == "length":  # e.g. a reasoning model that spent them all thinking
                message = (
                    f"the model used all {self._max_completion_tokens} completion tokens before it answered; "
                    "raise READY_MAX_COMPLETION_TOKENS"
                )
            else:
                message = "the model gave an empty answer; try asking another way"
            raise EmptyAnswerError(message, completion=completion)
        return completion

    async def aclose(self) -> None:
        for client in self._owned:
            await client.close()

    async def _create(self, messages: list[ChatCompletionMessageParam]) -> ChatCompletion:
        deadline = asyncio.timeout(self._call_timeout_s)
        failure: Exception
        try:
            async with deadline:
                return await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    max_completion_tokens=self._max_completion_tokens,
                )
        except TimeoutError:
            if not deadline.expired():
                raise  # a timeout from somewhere else, not this call's deadline
            # a model that never replies would otherwise hold the turn until the turn timeout
            failure = ModelTimeoutError(f"the model did not reply within {self._call_timeout_s:g}s; try again")
        except openai.APITimeoutError:  # the client's own timeout, shorter than the deadline
            failure = ModelTimeoutError("the model did not reply in time; try again")
        except openai.APIStatusError as exc:
            failure = _status_error(exc.status_code, _provider_message(exc))
        except openai.APIConnectionError as exc:
            failure = ModelCallError(
                f"cannot reach the model service ({_sanitise(exc.message)}); check the network and OPENAI_BASE_URL"
            )
        except openai.APIError as exc:  # e.g. a reply that does not follow the API's schema
            failure = ModelCallError(f"the model service sent an unreadable reply ({_sanitise(exc.message)})")
        # raised outside the except blocks, so it does not chain (and keep alive) the SDK exception
        raise failure

    def _completion(self, response: ChatCompletion, latency_s: float) -> Completion:
        choice = response.choices[0] if response.choices else None
        usage = response.usage
        details = usage.prompt_tokens_details if usage is not None else None
        prompt_tokens = usage.prompt_tokens if usage is not None else None
        cached_tokens = details.cached_tokens if details is not None else None
        completion_tokens = usage.completion_tokens if usage is not None else None
        model = response.model or self._model
        return Completion(
            text=(choice.message.content if choice is not None else None) or "",
            model=model,
            finish_reason=choice.finish_reason if choice is not None else None,
            prompt_tokens=prompt_tokens,
            cached_tokens=cached_tokens,
            completion_tokens=completion_tokens,
            latency_s=latency_s,
            cost_usd=cost_usd(model, prompt_tokens, cached_tokens, completion_tokens, self._prices),
        )


def _clients_from_env(call_timeout_s: float, max_retries: int) -> tuple[AsyncOpenAI, ...]:
    """The client the SDK builds from the environment, last. A client before it was only needed to
    learn the base URL: it never sends anything, but its HTTP client still has to be closed."""
    client = AsyncOpenAI(timeout=call_timeout_s, max_retries=max_retries)
    if not _is_plain_http_loopback(str(client.base_url)):
        return (client,)
    # The key travels in clear text to a local server (settings allows plain http only for
    # loopback): a proxy from the environment (HTTP_PROXY, ALL_PROXY) must never receive it.
    return client, client.with_options(http_client=DefaultAsyncHttpxClient(trust_env=False))


def _is_plain_http_loopback(url: str) -> bool:
    parts = urlsplit(url)
    if parts.scheme != "http":
        return False
    host = parts.hostname
    if host == "localhost":
        return True
    try:
        return host is not None and ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _to_param(msg: ChatMessage) -> ChatCompletionMessageParam:
    match msg.role:
        case "system":
            return {"role": "system", "content": msg.content}
        case "user":
            return {"role": "user", "content": msg.content}
        case "assistant":
            return {"role": "assistant", "content": msg.content}
        case _:
            assert_never(msg.role)


# What the user can do about a refused call.
_STATUS_HINTS: Final[Mapping[int, str]] = MappingProxyType(
    {
        401: "check OPENAI_API_KEY",
        403: "check that OPENAI_API_KEY may use READY_MODEL",
        404: "check READY_MODEL and OPENAI_BASE_URL",
        429: "wait a moment, or check the account's quota",
    },
)


def _provider_message(exc: openai.APIStatusError) -> str:
    """The provider's own explanation: the "message" of its JSON error body, else the raw reply
    (the SDK prefixes it with the status, which the error already states)."""
    body = exc.body
    if isinstance(body, Mapping) and isinstance(message := body.get("message"), str):
        return message
    return exc.message.removeprefix(f"Error code: {exc.status_code}").removeprefix(" - ")


def _status_error(status: int, message: str) -> ModelCallError:
    detail = _sanitise(message)
    hint = _STATUS_HINTS.get(status, "try again in a moment" if status >= 500 else "")
    text = f"the model service answered HTTP {status}"
    if detail:
        text += f" ({detail})"
    if hint:
        text += f"; {hint}"
    return ModelCallError(text, status=status)


# What may be a credential in the provider's text: a 401 can echo the key, whole or masked.
_SECRET: Final = re.compile(r"\bsk-[\w*.-]+|\bbearer\s+\S+|[\w*+/=-]{32,}", re.IGNORECASE)


def _sanitise(text: str) -> str:
    """The provider's text made safe to show and log: what looks like a credential is masked,
    control and invisible characters go, and at most MAX_ERROR_CHARS are kept."""
    text = _SECRET.sub("[redacted]", text)
    text = " ".join("".join(ch if ch.isprintable() else " " for ch in text).split())
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 1] + "…"
