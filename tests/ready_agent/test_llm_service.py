"""Unit tests of OpenAIService against a local server that speaks the Chat Completions wire format."""

import asyncio
import os
import unittest
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, Final, cast
from unittest.mock import patch

from openai import AsyncOpenAI, DefaultAsyncHttpxClient

from ready_agent.llm.service import (
    MAX_ERROR_CHARS,
    ChatMessage,
    EmptyAnswerError,
    ModelCallError,
    ModelTimeoutError,
    OpenAIService,
)
from ready_agent.settings import Settings
from tests.fake_openai import API_KEY, NULL, USAGE, FakeOpenAIServer

MODEL: Final = Settings().model
MESSAGES: Final = (ChatMessage("system", "Answer briefly."), ChatMessage("user", "What is a bus?"))
# shaped like a real key, so the redaction is tested on what a provider would echo
SECRET_KEY: Final = "sk-proj-" + "Ab3dEf6hIj9kLm2nOp5qRs8t" * 2


class ScriptedServer(FakeOpenAIServer):
    """FakeOpenAIServer whose error replies can be scripted: `error_body` replaces the default one,
    and `echo_key` makes a 401 echo the API key it received, as some providers do."""

    def __init__(self) -> None:
        super().__init__()
        self.error_body: dict[str, Any] | None = None
        self.echo_key = False

    def _reply(self, body: dict[str, Any]) -> dict[str, Any]:
        if self.status != 200 and self.echo_key:
            key = (self.authorizations[-1] or "").removeprefix("Bearer ")
            return {"error": {"message": f"Incorrect API key provided: {key}.", "type": "invalid_request_error"}}
        if self.status != 200 and self.error_body is not None:
            return self.error_body
        return super()._reply(body)


class ServiceTestCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.server = ScriptedServer()
        self.addCleanup(self.server.close)
        self.client = self.server.client()
        self.addAsyncCleanup(self.client.close)

    def service(
        self,
        client: AsyncOpenAI | None = None,
        *,
        model: str = MODEL,
        max_completion_tokens: int = 50,
        call_timeout_s: float = 5.0,
        max_retries: int = 0,
    ) -> OpenAIService:
        return OpenAIService(
            model=model,
            max_completion_tokens=max_completion_tokens,
            call_timeout_s=call_timeout_s,
            max_retries=max_retries,
            client=client or self.client,
        )

    async def failure(self, service: OpenAIService | None = None) -> Exception:
        with self.assertRaises(Exception) as caught:
            await (service or self.service()).complete(MESSAGES)
        return caught.exception


class RequestTests(ServiceTestCase):
    async def test_the_request_follows_the_chat_completions_standard(self) -> None:
        await self.service(max_completion_tokens=7).complete(MESSAGES)
        (body,) = self.server.requests
        self.assertEqual(body["model"], MODEL)
        self.assertEqual(body["max_completion_tokens"], 7)
        self.assertEqual(
            body["messages"],
            [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "What is a bus?"}],
        )
        self.assertEqual(self.server.authorizations, [f"Bearer {API_KEY}"])

    async def test_there_must_be_something_to_send(self) -> None:
        with self.assertRaises(ValueError):
            await self.service().complete(())
        self.assertEqual(self.server.requests, [])

    def test_the_limits_must_be_valid(self) -> None:
        invalid: tuple[Callable[[], OpenAIService], ...] = (
            lambda: self.service(model=" "),
            lambda: self.service(max_completion_tokens=0),
            lambda: self.service(call_timeout_s=0),
            lambda: self.service(max_retries=-1),
        )
        for n, build in enumerate(invalid):
            with self.subTest(case=n), self.assertRaises(ValueError):
                build()


class CompletionTests(ServiceTestCase):
    async def test_a_completion_carries_the_text_the_trace_and_the_cost(self) -> None:
        self.server.content = "A bus carries messages."
        self.server.finish_reason = "length"
        completion = await self.service().complete(MESSAGES)
        self.assertEqual(completion.text, "A bus carries messages.")
        self.assertEqual(completion.model, MODEL)
        self.assertEqual(completion.finish_reason, "length")
        self.assertEqual(
            (completion.prompt_tokens, completion.cached_tokens, completion.completion_tokens),
            (USAGE["prompt_tokens"], 0, USAGE["completion_tokens"]),
        )
        self.assertGreaterEqual(completion.latency_s, 0)
        assert completion.cost_usd is not None
        self.assertAlmostEqual(completion.cost_usd, (25 * 0.15 + 9 * 0.60) / 1e6)

    async def test_cached_prompt_tokens_cost_less(self) -> None:
        self.server.usage = {
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 400},
        }
        completion = await self.service().complete(MESSAGES)
        self.assertEqual(completion.cached_tokens, 400)
        assert completion.cost_usd is not None
        self.assertAlmostEqual(completion.cost_usd, (600 * 0.15 + 400 * 0.075 + 100 * 0.60) / 1e6)

    async def test_a_dated_snapshot_is_priced_as_its_model(self) -> None:
        self.server.extra = {"model": f"{MODEL}-2024-07-18"}  # what the API answers
        completion = await self.service().complete(MESSAGES)
        self.assertEqual(completion.model, f"{MODEL}-2024-07-18")
        self.assertIsNotNone(completion.cost_usd)

    async def test_an_unknown_model_has_no_cost(self) -> None:
        completion = await self.service(model="some-local-model").complete(MESSAGES)
        self.assertEqual(completion.model, "some-local-model")
        self.assertIsNone(completion.cost_usd)

    async def test_a_reply_without_usage_has_no_usage_and_no_cost(self) -> None:
        self.server.usage = None
        completion = await self.service().complete(MESSAGES)
        self.assertIsNone(completion.prompt_tokens)
        self.assertIsNone(completion.cached_tokens)
        self.assertIsNone(completion.completion_tokens)
        self.assertIsNone(completion.cost_usd)


class EmptyAnswerTests(ServiceTestCase):
    async def test_an_answer_without_text_is_an_empty_answer_that_keeps_the_billed_reply(self) -> None:
        for content in ("", " \n ", NULL):
            with self.subTest(content=content):
                self.server.content = content
                error = await self.failure()
                self.assertIsInstance(error, EmptyAnswerError)
                completion = cast(EmptyAnswerError, error).completion
                assert completion is not None
                self.assertEqual(completion.prompt_tokens, USAGE["prompt_tokens"])

    async def test_an_empty_answer_says_to_ask_another_way_unless_the_token_limit_cut_it(self) -> None:
        self.server.content = ""
        self.assertEqual(str(await self.failure()), "the model gave an empty answer; try asking another way")
        self.server.finish_reason = "length"  # e.g. a reasoning model that spent the budget thinking
        error = await self.failure(self.service(max_completion_tokens=200))
        self.assertIsInstance(error, EmptyAnswerError)
        self.assertEqual(
            str(error),
            "the model used all 200 completion tokens before it answered; raise READY_MAX_COMPLETION_TOKENS",
        )
        completion = cast(EmptyAnswerError, error).completion
        assert completion is not None
        self.assertEqual(completion.finish_reason, "length")  # still traced as billed

    async def test_a_reply_without_choices_is_an_empty_answer(self) -> None:
        self.server.choices = []
        error = await self.failure()
        self.assertIsInstance(error, EmptyAnswerError)
        completion = cast(EmptyAnswerError, error).completion
        assert completion is not None
        self.assertIsNone(completion.finish_reason)


class TimeoutTests(ServiceTestCase):
    async def test_a_model_that_never_replies_times_out(self) -> None:
        self.server.gate.clear()  # the server holds the reply
        error = await self.failure(self.service(call_timeout_s=0.2))
        self.assertIsInstance(error, ModelTimeoutError)
        self.assertEqual(str(error), "the model did not reply within 0.2s; try again")

    async def test_the_clients_own_timeout_is_a_model_timeout(self) -> None:
        self.server.gate.clear()
        client = self.server.client(timeout=0.1)
        self.addAsyncCleanup(client.close)
        error = await self.failure(self.service(client))
        self.assertIsInstance(error, ModelTimeoutError)
        self.assertIsNone(error.__context__)

    async def test_a_timeout_from_elsewhere_is_not_disguised(self) -> None:
        async def create(**kwargs: object) -> None:
            raise TimeoutError("from the transport")

        client = cast(AsyncOpenAI, SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
        error = await self.failure(self.service(client))
        self.assertIs(type(error), TimeoutError)
        self.assertEqual(str(error), "from the transport")


class CallErrorTests(ServiceTestCase):
    async def test_an_http_error_is_a_short_model_call_error_without_the_sdk_exception(self) -> None:
        self.server.status = 500
        error = await self.failure()
        self.assertIsInstance(error, ModelCallError)
        self.assertEqual(cast(ModelCallError, error).status, 500)
        self.assertEqual(str(error), "the model service answered HTTP 500 (model down); try again in a moment")
        self.assertIsNone(error.__cause__)
        self.assertIsNone(error.__context__)
        self.assertNotIn(API_KEY, repr(vars(error)))

    async def test_a_refused_call_says_what_to_check(self) -> None:
        for status, hint in ((401, "check OPENAI_API_KEY"), (404, "check READY_MODEL"), (429, "quota")):
            with self.subTest(status=status):
                self.server.status = status
                error = await self.failure()
                self.assertEqual(cast(ModelCallError, error).status, status)
                self.assertIn(hint, str(error))

    async def test_a_key_echoed_by_the_provider_is_redacted(self) -> None:
        client = AsyncOpenAI(
            api_key=SECRET_KEY,
            base_url=self.server.base_url,
            max_retries=0,
            http_client=DefaultAsyncHttpxClient(trust_env=False),
        )
        self.addAsyncCleanup(client.close)
        self.server.status, self.server.echo_key = 401, True
        error = await self.failure(self.service(client))
        self.assertIn("Incorrect API key provided: [redacted]", str(error))
        self.assertNotIn(SECRET_KEY[8:20], str(error))
        self.assertNotIn(SECRET_KEY[8:20], repr(vars(error)))

    async def test_a_long_provider_message_is_clipped_to_one_line(self) -> None:
        self.server.status = 502
        self.server.error_body = {"error": {"message": "the gateway\nfailed " * 200}}
        error = await self.failure()
        detail = str(error).split("(", 1)[1].rsplit(")", 1)[0]
        self.assertLessEqual(len(detail), MAX_ERROR_CHARS)
        self.assertTrue(detail.endswith("…"))
        self.assertNotIn("\n", str(error))

    async def test_an_error_body_without_a_message_gives_the_status_only(self) -> None:
        self.server.status = 502
        self.server.error_body = {"detail": "<html>Bad gateway</html>"}
        error = await self.failure()
        self.assertEqual(str(error), "the model service answered HTTP 502; try again in a moment")

    async def test_an_unreachable_service_is_a_model_call_error(self) -> None:
        self.server.close()  # nothing listens any more
        error = await self.failure()
        self.assertIsInstance(error, ModelCallError)
        self.assertIsNone(cast(ModelCallError, error).status)
        self.assertIn("check the network and OPENAI_BASE_URL", str(error))


class ProxyTrap:
    """Stands in for a proxy named by the environment: records whether anything connected to it."""

    def __init__(self) -> None:
        self.connected = asyncio.Event()
        self.url = ""
        self._server: asyncio.Server | None = None

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._accept, "127.0.0.1", 0)
        self.url = f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}"

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connected.set()
        writer.close()
        await writer.wait_closed()


class ClientFromEnvironmentTests(ServiceTestCase):
    """Without an injected client, the SDK builds one from OPENAI_API_KEY and OPENAI_BASE_URL."""

    async def asyncSetUp(self) -> None:
        await super().asyncSetUp()
        self.proxy = ProxyTrap()
        await self.proxy.start()
        self.addAsyncCleanup(self.proxy.close)

    def environment(self, base_url: str) -> dict[str, str]:
        proxies = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")
        env = {name: self.proxy.url for upper in proxies for name in (upper, upper.lower())}
        return env | {"NO_PROXY": "", "no_proxy": "", "OPENAI_API_KEY": API_KEY, "OPENAI_BASE_URL": base_url}

    def service_from_env(self, base_url: str) -> OpenAIService:
        with patch.dict(os.environ, self.environment(base_url)):
            service = OpenAIService(model=MODEL, max_completion_tokens=50, call_timeout_s=5.0, max_retries=0)
        self.addAsyncCleanup(service.aclose)
        return service

    async def test_a_plain_http_loopback_server_is_reached_without_the_environments_proxy(self) -> None:
        completion = await self.service_from_env(self.server.base_url).complete(MESSAGES)
        self.assertTrue(completion.text.startswith("Echo:"))
        self.assertEqual(self.server.authorizations, [f"Bearer {API_KEY}"])
        self.assertFalse(self.proxy.connected.is_set())  # the key never went near the proxy

    async def test_an_https_service_keeps_the_environments_proxy(self) -> None:
        # the control of the test above: the trap does catch a client that honours the proxy
        service = self.service_from_env("https://api.example.invalid/v1")
        with self.assertRaises(ModelCallError):
            await service.complete(MESSAGES)
        self.assertTrue(self.proxy.connected.is_set())

    async def test_aclose_closes_the_clients_it_built(self) -> None:
        service = self.service_from_env(self.server.base_url)
        await service.aclose()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            await service.complete(MESSAGES)
        self.assertEqual(self.server.requests, [])

    async def test_aclose_leaves_an_injected_client_open(self) -> None:
        await self.service().aclose()
        self.assertFalse(self.client.is_closed())


if __name__ == "__main__":
    unittest.main()
