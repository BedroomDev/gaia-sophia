"""The in-memory BM25 index."""

from __future__ import annotations

from array import array

from gaia.rag.bm25 import LexicalIndex, tokenize

DOCS = [
    ("a#0", "The ember glowed in the fire circle long after midnight."),
    ("b#0", "Quartz crystals and an ember, carried to the river."),
    ("c#0", "Rain on the ocean, rain on the dome, rain on everyone."),
    ("d#0", "Nothing about fire here, only seeds and soil and seeds again."),
]


def test_tokenize_lowercases_and_drops_short_words_and_stopwords() -> None:
    assert tokenize("The Ember, and I — der Fluss & das Feuer!") == ["ember", "fluss", "feuer"]
    assert tokenize("") == []
    assert tokenize("a I x") == []


def test_tokenize_keeps_unicode_words() -> None:
    assert tokenize("Über Grüße") == ["grüße"]  # "über" is a stopword
    assert tokenize("Café 2025") == ["café", "2025"]


def test_postings_are_arrays() -> None:
    index = LexicalIndex(DOCS)
    assert len(index) == 4
    assert all(isinstance(p, array) for p in index._postings_doc)
    assert all(isinstance(p, array) for p in index._postings_tf)


def test_search_ranks_by_relevance_and_counts_terms() -> None:
    index = LexicalIndex(DOCS)
    results = index.search("ember quartz", k=5)
    ids = [doc_id for doc_id, _, _ in results]
    assert ids[0] == "b#0"
    assert set(ids) == {"a#0", "b#0"}
    matched = {doc_id: terms for doc_id, _, terms in results}
    assert matched == {"b#0": 2, "a#0": 1}
    scores = [score for _, score, _ in results]
    assert scores == sorted(scores, reverse=True)
    assert all(score > 0 for score in scores)


def test_term_frequency_and_idf() -> None:
    index = LexicalIndex(DOCS)
    # "rain" occurs only in c — and three times.
    assert index.search("rain", k=1)[0][0] == "c#0"
    assert index.idf("rain") > index.idf("ember")  # rarer term weighs more
    assert index.idf("unknown") == 0.0


def test_k_and_allowed() -> None:
    index = LexicalIndex(DOCS)
    assert len(index.search("ember quartz", k=1)) == 1
    allowed = index.search("ember", k=5, allowed=lambda doc_id: doc_id != "b#0")
    assert [doc_id for doc_id, _, _ in allowed] == ["a#0"]
    assert index.search("ember", k=0) == []


def test_nothing_to_find() -> None:
    assert LexicalIndex([]).search("ember", k=5) == []
    index = LexicalIndex(DOCS)
    assert index.search("the and of", k=5) == []  # only stopwords
    assert index.search("volcano", k=5) == []


def test_accepts_a_generator() -> None:
    index = LexicalIndex((doc_id, text) for doc_id, text in DOCS)
    assert len(index) == len(DOCS)
