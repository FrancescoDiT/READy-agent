"""How a transcript is understood: a reply to "Shall I continue?", a stop, or a question.

Only short, whole replies count: "yes, but what is RAG?" is a question, not a yes. The sounds
Whisper notes in brackets ("(laughs)", "[BLANK_AUDIO]") are not words: "Yes (laughs)" is a yes."""

import re
from typing import Final

from ready_agent.messages import Understood

_YES: Final = frozenset(
    {
        "yes",
        "yeah",
        "yep",
        "yup",
        "sure",
        "ok",
        "okay",
        "go on",
        "go ahead",
        "continue",
        "carry on",
        "keep going",
        "keep reading",
        "resume",
        "please continue",
        "yes please",
        "yes continue",
        "yes go on",
        "sure go on",
    }
)
_NO: Final = frozenset(
    {
        "no",
        "nope",
        "no thanks",
        "no thank you",
        "that's all",
        "that is all",
        "thats all",
        "i'm done",
        "im done",
        "enough",
    }
)
_STOP: Final = frozenset({"stop", "stop reading", "stop please", "please stop"})
# What Whisper writes for a sound with no words in it (a cough, a breath, a noise the VAD let
# through): captions of the videos it learnt from. Only a transcript that is nothing else is
# dropped; with other words around them, they were said.
_MADE_UP: Final = frozenset(
    {
        "you",
        "thanks for watching",
        "thank you for watching",
        "thanks for watching and see you next time",
        "please subscribe",
        "subscribe to my channel",
    }
)
_SOUND_NOTE: Final = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")  # [BLANK_AUDIO], (music), *laughs*
_NOT_WORD: Final = re.compile(r"[^\w' ]+")
_LETTER_OR_DIGIT: Final = re.compile(r"[^\W_]")


def normalize(text: str) -> str:
    """Lower case, punctuation dropped (apostrophes kept), single spaces."""
    return " ".join(_NOT_WORD.sub(" ", text.lower().replace("\N{RIGHT SINGLE QUOTATION MARK}", "'")).split())


def has_words(text: str) -> bool:
    """False for a transcript of silence or noise: empty, punctuation or symbols only, sounds noted
    in brackets, or nothing but a phrase Whisper makes up from noise ("Thanks for watching!")."""
    said = _said(text)
    return _LETTER_OR_DIGIT.search(said) is not None and normalize(said) not in _MADE_UP


def understand_reply(text: str) -> Understood:
    """A transcript heard in CONFIRMING."""
    words = normalize(_said(text))
    if words in _YES:
        return Understood.YES
    if words in _STOP:
        return Understood.STOP
    if words in _NO:
        return Understood.NO
    return Understood.QUESTION


def understand_question(text: str) -> Understood:
    """A transcript heard in LISTENING_Q: only a bare "stop" ends the reading."""
    return Understood.STOP if normalize(_said(text)) == "stop" else Understood.QUESTION


def _said(text: str) -> str:
    """The transcript without the sounds noted in it."""
    return _SOUND_NOTE.sub(" ", text)
