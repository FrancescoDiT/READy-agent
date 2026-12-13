"""How READy reads a transcript: a reply to "Shall I continue?", a stop, or a question."""

import unittest

from ready_agent.fsm.replies import has_words, normalize, understand_question, understand_reply
from ready_agent.messages import Understood


class NormalizeTests(unittest.TestCase):
    def test_case_punctuation_and_spaces_are_dropped(self) -> None:
        self.assertEqual(normalize("  Yes,   PLEASE!! "), "yes please")

    def test_apostrophes_are_kept_and_unified(self) -> None:
        self.assertEqual(normalize("That\N{RIGHT SINGLE QUOTATION MARK}s all."), "that's all")


class HasWordsTests(unittest.TestCase):
    def test_silence_and_noise_have_no_words(self) -> None:
        for text in ("", "   ", "...", "?!", "\N{EIGHTH NOTE}", "- -", "'", "_"):
            with self.subTest(text=text):
                self.assertFalse(has_words(text))

    def test_any_letter_or_digit_is_a_word(self) -> None:
        for text in ("a", "42", "Why?", "caf\N{LATIN SMALL LETTER E WITH ACUTE}"):
            with self.subTest(text=text):
                self.assertTrue(has_words(text))


class ReplyTests(unittest.TestCase):
    def test_short_replies(self) -> None:
        cases = {
            "Yes.": Understood.YES,
            "yeah": Understood.YES,
            "Go on!": Understood.YES,
            "Keep reading, please": Understood.QUESTION,  # not a listed reply: never guessed
            "Please continue.": Understood.YES,
            "No.": Understood.NO,
            "No, thank you.": Understood.NO,
            "That's all": Understood.NO,
            "Stop.": Understood.STOP,
            "Stop reading": Understood.STOP,
        }
        for text, understood in cases.items():
            with self.subTest(text=text):
                self.assertEqual(understand_reply(text), understood)

    def test_a_reply_with_more_words_is_a_question(self) -> None:
        for text in ("Yes, but what is RAG?", "No, why is that?", "What does stop mean here?", ""):
            with self.subTest(text=text):
                self.assertEqual(understand_reply(text), Understood.QUESTION)


class QuestionTests(unittest.TestCase):
    def test_only_a_bare_stop_ends_the_reading(self) -> None:
        self.assertEqual(understand_question(" Stop! "), Understood.STOP)
        for text in ("yes", "no", "stop reading", "why did they stop?"):
            with self.subTest(text=text):
                self.assertEqual(understand_question(text), Understood.QUESTION)


if __name__ == "__main__":
    unittest.main()
