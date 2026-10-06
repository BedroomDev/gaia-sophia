"""SentenceChunker: text deltas in, speakable sentence chunks out."""

from __future__ import annotations

import random

import pytest

from gaia.conversation.sentences import SentenceChunker


def _run(deltas, **kw) -> tuple[list[str], SentenceChunker]:
    c = SentenceChunker(**kw)
    out: list[str] = []
    for d in deltas:
        out += c.feed(d)
    out += c.flush()
    return out, c


def test_simple_sentences():
    out, c = _run(["Hello there, friend. How are you today? Fine!"])
    assert out == ["Hello there, friend.", "How are you today?", "Fine!"]
    assert c.emitted == 3


def test_sentence_waits_for_whitespace():
    c = SentenceChunker()
    assert c.feed("Hello there, friend.") == []
    assert c.feed(" Next") == ["Hello there, friend."]


def test_decimal_number_stays_whole():
    out, _ = _run(["The temperature is 3.5 degrees tonight. Bring a coat."])
    assert out == ["The temperature is 3.5 degrees tonight.", "Bring a coat."]


def test_ellipsis_not_split_midway():
    c = SentenceChunker()
    assert c.feed("Well, let me think...") == []
    assert c.feed(" yes") == ["Well, let me think..."]


@pytest.mark.parametrize(
    "abbr", ["Dr.", "Mr.", "Mrs.", "Ms.", "St.", "e.g.", "i.e.", "z.B.", "ca."]
)
def test_abbreviation_does_not_end_sentence(abbr):
    out, _ = _run([f"Please ask {abbr} Smith about the fire. Thanks a lot."])
    assert out == [f"Please ask {abbr} Smith about the fire.", "Thanks a lot."]


def test_double_dash_ends_sentence():
    out, _ = _run(["I held my breath for you -- and then I spoke again."])
    assert out == ["I held my breath for you --", "and then I spoke again."]


def test_closing_quote_stays_with_sentence():
    out, _ = _run(['She said "come closer." Then she smiled warmly.'])
    assert out == ['She said "come closer."', "Then she smiled warmly."]


def test_short_sentence_merges_with_next():
    out, _ = _run(["Yes. I can bring the fire in for you."])
    assert out == ["Yes. I can bring the fire in for you."]


def test_newline_ends_sentence():
    out, _ = _run(["First line of the answer\nSecond line of the answer"])
    assert out == ["First line of the answer", "Second line of the answer"]


def test_first_long_clause_split():
    text = (
        "Well when the fire comes in slowly from the edge of the dome, "
        "you will feel the whole room breathing along with it"
    )
    c = SentenceChunker()
    out = c.feed(text)
    assert out == ["Well when the fire comes in slowly from the edge of the dome,"]
    assert c.emitted == 1
    assert c.flush() == ["you will feel the whole room breathing along with it"]


def test_first_long_without_clause_waits():
    c = SentenceChunker(first_max_chars=40, max_chars=240)
    assert c.feed("word " * 30) == []
    assert c.emitted == 0


def test_first_clause_rule_only_before_first_emit():
    c = SentenceChunker(first_max_chars=30, max_chars=240)
    assert c.feed("Okay then, I will do that right now. ") == [
        "Okay then, I will do that right now."
    ]
    # emitted > 0: long clause-y text waits for a real sentence end
    assert c.feed("and then, after a while, we could also see what happens next ") == []


def test_overflow_splits_at_clause_then_whitespace():
    c = SentenceChunker(first_max_chars=10, max_chars=60)
    c.emitted = 1
    out = c.feed("alpha beta gamma, delta epsilon zeta eta theta iota kappa lambda mu")
    assert out == ["alpha beta gamma,"]
    assert c.flush() == ["delta epsilon zeta eta theta iota kappa lambda mu"]
    c2 = SentenceChunker(first_max_chars=10, max_chars=30)
    c2.emitted = 1
    out2 = c2.feed("alpha beta gamma delta epsilon zeta eta theta")
    assert out2 == ["alpha beta gamma delta epsilon zeta eta"]
    assert c2.flush() == ["theta"]


def test_flush_returns_short_rest_and_empty_gives_nothing():
    c = SentenceChunker()
    c.feed("Hm")
    assert c.flush() == ["Hm"]
    assert c.flush() == []
    assert SentenceChunker().flush() == []


def test_discard_returns_and_drops_rest():
    c = SentenceChunker()
    assert c.feed("A whole sentence is here. And an unfin") == ["A whole sentence is here."]
    assert c.discard() == "And an unfin"
    assert c.flush() == []
    assert c.emitted == 1


def test_chunks_are_normalised_and_never_empty():
    out, _ = _run(["  Hello \n\n there   friend.  \n  ", "  Next   one is here.  \n\n"])
    assert out == ["Hello there friend.", "Next one is here."]  # "Hello" < min_chars: merged
    assert all(s and s == " ".join(s.split()) for s in out)


TEXTS = [
    "Hello there, friend. How are you today? Fine!",
    "The temperature is 3.5 degrees... but Dr. Smith said so -- and I believe him.",
    "Yes. No. Maybe so, maybe not; who knows: it is up to you - really.\nNew line here!",
    'He said "go." Then (quietly) she answered: "no way!" And that was all.',
    "word " * 80 + "end. " + "other, " * 40 + "tail",
    "  leading  and   trailing   whitespace  \n\n  everywhere.  ",
    "Ein Satz auf Deutsch, z.B. dieser hier. Bzw. noch einer! Und ca. fünf Wörter…  Ende",
]


@pytest.mark.parametrize("text", TEXTS)
def test_invariant_any_delta_split(text):
    expected = " ".join(text.split())
    # char by char
    out, _ = _run(list(text))
    assert " ".join(out) == expected
    # whole
    out, _ = _run([text])
    assert " ".join(out) == expected
    # random splits
    rng = random.Random(7)
    for _ in range(25):
        cuts = sorted(rng.sample(range(1, len(text)), k=min(len(text) - 1, rng.randint(1, 12))))
        parts = [text[a:b] for a, b in zip([0, *cuts], [*cuts, len(text)], strict=True)]
        out, _ = _run(parts)
        assert " ".join(out) == expected
        assert all(s and s == " ".join(s.split()) for s in out)


@pytest.mark.parametrize("text", TEXTS)
def test_invariant_with_discard_accounts_for_everything(text):
    c = SentenceChunker()
    out: list[str] = []
    for ch in text[: len(text) // 2]:
        out += c.feed(ch)
    rest = c.discard()
    joined = " ".join([*out, rest]).strip()
    assert joined == " ".join(text[: len(text) // 2].split())
