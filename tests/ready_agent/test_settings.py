"""Settings read from the environment, and the checks that run before anything starts."""

import unittest
from dataclasses import fields
from pathlib import Path
from typing import Final

from ready_agent.session import CaptureMode
from ready_agent.settings import ConfigError, Settings, check_openai_env, default_cache_dir

KEY: Final = "sk-test-not-a-real-key"
BASE: Final = {"OPENAI_API_KEY": KEY, "HOME": "/home/reader"}


def from_env(**variables: str) -> Settings:
    return Settings.from_env({**BASE, **variables})


class DefaultTests(unittest.TestCase):
    def test_the_defaults_of_the_plan(self) -> None:
        s = from_env()
        self.assertEqual(s.model, "gpt-4o-mini")
        self.assertEqual((s.chunker, s.retriever, s.top_k), ("sentence_window", "hybrid_rrf", 4))
        self.assertEqual((s.tts_model, s.voice), ("fp16", "af_heart"))
        self.assertEqual((s.capture_mode, s.whisper_model), (CaptureMode.PUSH_TO_TALK, "small.en"))
        self.assertIsNone(s.output_device)
        self.assertGreater(s.shutdown_timeout_s, s.turn_timeout_s)

    def test_the_key_is_checked_but_never_kept(self) -> None:
        s = from_env()
        self.assertNotIn(KEY, repr(s))
        self.assertNotIn(KEY, [str(getattr(s, f.name)) for f in fields(s)])

    def test_the_cache_follows_xdg_and_the_given_home(self) -> None:
        self.assertEqual(from_env().cache_dir, Path("/home/reader/.cache/ready-agent"))
        self.assertEqual(default_cache_dir({"XDG_CACHE_HOME": "/tmp/c"}), Path("/tmp/c/ready-agent"))
        self.assertEqual(from_env(XDG_CACHE_HOME="/tmp/c").cache_dir, Path("/tmp/c/ready-agent"))
        self.assertEqual(from_env(READY_CACHE_DIR="/srv/r").cache_dir, Path("/srv/r"))

    def test_a_relative_xdg_cache_home_is_ignored(self) -> None:
        self.assertEqual(from_env(XDG_CACHE_HOME="rel/cache").cache_dir, Path("/home/reader/.cache/ready-agent"))


class ParsingTests(unittest.TestCase):
    def test_every_kind_of_field(self) -> None:
        s = from_env(
            READY_MODEL="gpt-4.1-mini",
            READY_TOP_K="6",
            READY_SPEED="1.25",
            READY_CAPTURE_MODE="hands_free",
            READY_OUTPUT_DEVICE="Built-in Output",
            READY_RETRIEVER="bm25",
        )
        self.assertEqual(s.model, "gpt-4.1-mini")
        self.assertEqual((s.top_k, s.speed), (6, 1.25))
        self.assertIs(s.capture_mode, CaptureMode.HANDS_FREE)
        self.assertEqual((s.output_device, s.retriever), ("Built-in Output", "bm25"))

    def test_an_empty_optional_value_means_the_default_device(self) -> None:
        self.assertIsNone(from_env(READY_INPUT_DEVICE="").input_device)

    def test_values_are_trimmed_and_paths_expanded(self) -> None:
        s = from_env(READY_TOP_K=" 3 ", READY_CACHE_DIR="~/cache")
        self.assertEqual(s.top_k, 3)
        self.assertEqual(s.cache_dir, Path("/home/reader/cache"))

    def test_the_cache_dir_must_be_absolute_and_not_empty(self) -> None:
        for value in ("", "  ", "cache", "./cache", "~someone/cache"):
            with self.subTest(value=value), self.assertRaisesRegex(ConfigError, "READY_CACHE_DIR"):
                from_env(READY_CACHE_DIR=value)

    def test_settings_built_in_code_are_checked_by_their_declared_types(self) -> None:
        cases = {"max_file_mb": 0, "preroll_s": -5, "top_k": True, "speed": "1", "cache_dir": Path("rel")}
        for name, value in cases.items():
            with self.subTest(name=name), self.assertRaises(ConfigError):
                Settings(**{name: value})  # ty: ignore[invalid-argument-type]
        self.assertEqual(Settings(speed=1).speed, 1)  # a whole number is a valid float

    def test_unparsable_values_name_their_variable(self) -> None:
        for variable, value in (("READY_TOP_K", "four"), ("READY_SPEED", "fast"), ("READY_CAPTURE_MODE", "loud")):
            with self.subTest(variable=variable), self.assertRaisesRegex(ConfigError, variable):
                from_env(**{variable: value})

    def test_values_out_of_range_are_rejected(self) -> None:
        cases = {
            "READY_TOP_K": "0",
            "READY_MAX_RETRIES": "-1",
            "READY_SPEED": "3",
            "READY_VAD_THRESHOLD": "1",
            "READY_TURN_TIMEOUT_S": "nan",
            "READY_CALL_TIMEOUT_S": "inf",
            "READY_MODEL": " ",
            "READY_TTS_MODEL": "fp8",
            "READY_WHISPER_MODEL": "large-v3",  # not pinned
            "READY_EMBEDDING_MODEL": "BAAI/bge-large-en-v1.5",  # not pinned
            "READY_CHUNKER": "fixed",
            "READY_RETRIEVER": "dense",
            "READY_END_SILENCE_S": "20",
        }
        for variable, value in cases.items():
            with self.subTest(variable=variable), self.assertRaises(ConfigError):
                from_env(**{variable: value})

    def test_a_turn_must_outlast_a_model_call(self) -> None:
        with self.assertRaisesRegex(ConfigError, "turn_timeout_s"):
            from_env(READY_TURN_TIMEOUT_S="30", READY_CALL_TIMEOUT_S="30")


class OpenAIEnvironmentTests(unittest.TestCase):
    def test_the_key_is_required(self) -> None:
        for environ in ({}, {"OPENAI_API_KEY": "  "}):
            with self.subTest(environ=environ), self.assertRaisesRegex(ConfigError, "OPENAI_API_KEY"):
                check_openai_env(environ)

    def test_the_key_never_travels_in_clear_text(self) -> None:
        allowed = ("https://api.openai.com/v1", "http://localhost:8080/v1", "http://127.0.0.1:9000", "http://[::1]:1")
        refused = (
            "http://example.com/v1",
            "http://10.0.0.2/v1",
            "ftp://example.com",
            "https://",
            "api.openai.com",
            "http://[::1",
            "http://[::1]evil.com",
            "http://localhost:abc",
            "https://user:secret@example.com:99999",
        )
        for url in allowed:
            with self.subTest(url=url):
                check_openai_env({"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": url})
        for url in refused:
            with self.subTest(url=url), self.assertRaisesRegex(ConfigError, "OPENAI_BASE_URL") as raised:
                check_openai_env({"OPENAI_API_KEY": KEY, "OPENAI_BASE_URL": url})
            self.assertNotIn("secret", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
