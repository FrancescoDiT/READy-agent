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

    def test_sounds_noted_in_brackets_are_no_words(self) -> None:
        for text in ("[BLANK_AUDIO]", "(music)", "*laughs*", " [Music] (applause) ", "*coughs* [BLANK_AUDIO]."):
            with self.subTest(text=text):
                self.assertFalse(has_words(text))

    def test_a_phrase_whisper_makes_up_from_noise_is_no_words_on_its_own(self) -> None:
        for text in (
            "Thanks for watching!",
            " thank you for watching.",
            "Thanks for watching, and see you next time!",
            "Please subscribe.",
            "Subscribe to my channel!",
            "You",
            "you.",
            "[Music] Thanks for watching!",
        ):
            with self.subTest(text=text):
                self.assertFalse(has_words(text))

    def test_with_other_words_around_them_those_phrases_were_said(self) -> None:
        for text in (
            "Thanks for watching, but what is RAG?",
            "Thank you",
            "Thank you. What is RAG?",
            "Can you repeat that?",
            "Did you say subscribe?",
            "(laughs) What is RAG?",
            "you two",
        ):
            with self.subTest(text=text):
                self.assertTrue(has_words(text))

    def test_what_whisper_also_makes_up_is_kept_when_it_can_be_a_real_reply(self) -> None:
        for text in ("Thank you.", "Bye.", "I'm sorry."):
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

    def test_sounds_noted_around_a_reply_are_not_words_of_it(self) -> None:
        cases = {
            "Yes (laughs)": Understood.YES,
            "(laughs) yes": Understood.YES,
            "[BLANK_AUDIO] Go on.": Understood.YES,
            "*sighs* No, thank you.": Understood.NO,
            "Stop! (coughs)": Understood.STOP,
            "Yes (laughs), but what is RAG?": Understood.QUESTION,
            "(laughs)": Understood.QUESTION,  # nothing said: has_words drops it before
        }
        for text, understood in cases.items():
            with self.subTest(text=text):
                self.assertEqual(understand_reply(text), understood)


class QuestionTests(unittest.TestCase):
    def test_only_a_bare_stop_ends_the_reading(self) -> None:
        self.assertEqual(understand_question(" Stop! "), Understood.STOP)
        for text in ("yes", "no", "stop reading", "why did they stop?"):
            with self.subTest(text=text):
                self.assertEqual(understand_question(text), Understood.QUESTION)

    def test_sounds_noted_around_a_stop_are_not_words_of_it(self) -> None:
        for text in ("Stop (laughs)", "[BLANK_AUDIO] stop.", "*coughs* Stop!"):
            with self.subTest(text=text):
                self.assertEqual(understand_question(text), Understood.STOP)


if __name__ == "__main__":
    unittest.main()
