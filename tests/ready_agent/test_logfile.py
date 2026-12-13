"""The private log: private, the latest run only, inert on a terminal, and never a place where the
OpenAI settings show (a model call's URL, the key, the credentials of OPENAI_BASE_URL)."""

import logging
import stat
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Final

import httpx2
from openai import DefaultHttpxClient, OpenAI

from ready_agent.logfile import REDACTED, log_path, private_log, secrets_of

FAKE_KEY: Final = "sk-test-not-a-real-key"
BASE_URL: Final = "https://proxyuser:proxy%2Dsecret@llm.example.test/v1"  # the password is "proxy-secret"
ENVIRON: Final = {"OPENAI_API_KEY": FAKE_KEY, "OPENAI_BASE_URL": BASE_URL}


def answer(request: httpx2.Request) -> httpx2.Response:
    """A chat completion, in place of the network."""
    message = {"role": "assistant", "content": "hi"}
    choice = {"index": 0, "finish_reason": "stop", "message": message}
    body = {"id": "x", "object": "chat.completion", "created": 0, "model": "m", "choices": [choice]}
    return httpx2.Response(200, json=body)


class PrivateLogTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = log_path(self.cache)

    def test_the_log_is_private_and_holds_the_latest_run_only(self) -> None:
        self.path.parent.mkdir(mode=0o755)
        self.path.write_text("an older run\n")
        self.path.chmod(0o644)
        with private_log(self.cache) as path:
            logging.getLogger("ready_agent.run").info("heard: %s", "bad\x1b[2Jtext")
        self.assertEqual(path, self.path)
        self.assertEqual(stat.S_IMODE(self.path.parent.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        text = self.path.read_text()
        self.assertNotIn("an older run", text)
        self.assertNotIn("\x1b", text)
        self.assertIn("heard: bad\\x1b[2Jtext", text)

    def test_a_symbolic_link_in_place_of_the_log_is_refused(self) -> None:
        target = self.cache / "elsewhere"
        target.write_text("keep me")
        self.path.parent.mkdir(mode=0o700)
        self.path.symlink_to(target)
        with self.assertRaises(OSError), private_log(self.cache):
            pass
        self.assertEqual(target.read_text(), "keep me")

    def test_a_log_directory_that_is_a_link_is_refused(self) -> None:
        (self.cache / "real").mkdir()
        self.path.parent.symlink_to(self.cache / "real")
        with self.assertRaises(PermissionError), private_log(self.cache):
            pass

    def test_only_readys_own_info_gets_in_and_every_level_is_restored(self) -> None:
        loggers = [logging.getLogger(name) for name in ("", "ready_agent", "base_agent")]
        before = [(logger.level, list(logger.handlers)) for logger in loggers]
        library = logging.getLogger("a_library")
        library.setLevel(logging.DEBUG)  # as a library's own switch would (OPENAI_LOG=debug)
        self.addCleanup(library.setLevel, logging.NOTSET)
        with private_log(self.cache):
            logging.getLogger("ready_agent.run").info("ours")
            logging.getLogger("base_agent.runtime").info("the framework's")
            logging.getLogger("ready_agent.audio").debug("too fine")
            library.info("a library's chatter")
            library.warning("a library's warning")
        self.assertEqual([(logger.level, list(logger.handlers)) for logger in loggers], before)
        text = self.path.read_text()
        self.assertIn("ready_agent.run: ours", text)
        self.assertIn("base_agent.runtime: the framework's", text)
        self.assertIn("a_library: a library's warning", text)
        self.assertNotIn("too fine", text)
        self.assertNotIn("chatter", text)

    def test_a_model_call_leaves_neither_its_url_nor_the_credentials(self) -> None:
        client = OpenAI(
            api_key=FAKE_KEY, base_url=BASE_URL, http_client=DefaultHttpxClient(transport=httpx2.MockTransport(answer))
        )
        self.addCleanup(client.close)
        transport = logging.getLogger("httpx2")  # the SDK's transport: INFO names each request's full URL
        self.addCleanup(transport.setLevel, transport.level)
        with private_log(self.cache, environ=ENVIRON):
            for level in (logging.NOTSET, logging.DEBUG):  # as it is, then switched on by someone
                transport.setLevel(level)
                reply = client.chat.completions.create(model="m", messages=[{"role": "user", "content": "q"}])
                self.assertEqual(reply.choices[0].message.content, "hi")
            logging.getLogger("ready_agent.run").info("model call: m")
        text = self.path.read_text()
        self.assertIn("model call: m", text)  # the log was written
        for shown in ("HTTP Request", "llm.example.test", "secret", "proxyuser", FAKE_KEY):
            self.assertNotIn(shown, text)

    def test_the_secrets_are_hidden_in_a_warning_and_an_error(self) -> None:
        with private_log(self.cache, environ=ENVIRON), warnings.catch_warnings():
            warnings.simplefilter("always")
            warnings.warn(f"cannot reach {BASE_URL}/chat with {FAKE_KEY}", UserWarning, stacklevel=1)
            try:
                raise ConnectionError(f"refused by llm.example.test for proxyuser:proxy-secret ({FAKE_KEY})")
            except ConnectionError:
                logging.getLogger("a_library").exception("the call failed")
        text = self.path.read_text()
        self.assertIn(f"cannot reach {REDACTED}/chat with {REDACTED}", text)
        self.assertIn(f"for proxyuser:{REDACTED} ({REDACTED})", text)
        for shown in ("proxy-secret", "proxy%2Dsecret", FAKE_KEY):  # also in the traceback's source lines
            self.assertNotIn(shown, text)

    def test_the_secrets_are_the_key_the_url_and_its_password_longest_first(self) -> None:
        self.assertEqual(secrets_of(ENVIRON), (BASE_URL, FAKE_KEY, "proxy%2Dsecret", "proxy-secret"))
        self.assertEqual(secrets_of({"OPENAI_API_KEY": " x "}), ())  # too short to hide: every "x" would go
        self.assertEqual(secrets_of({"OPENAI_BASE_URL": "https://[bad/v1"}), ("https://[bad/v1",))
        self.assertEqual(secrets_of({}), ())


if __name__ == "__main__":
    unittest.main()
