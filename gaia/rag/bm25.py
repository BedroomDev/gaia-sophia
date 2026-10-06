"""A small in-memory Okapi BM25 index — no dependency beyond the stdlib.

Postings are kept in :mod:`array` buffers (document number and term
frequency per term), so 10–15k chunks of a few hundred words each stay at a
few megabytes. The index is immutable: rebuild it when the store changes.
"""

from __future__ import annotations

import math
import re
from array import array
from collections import Counter
from collections.abc import Callable, Iterable

_TOKEN_RE = re.compile(r"\w+", re.UNICODE)

#: Function words in English and German that carry no meaning for retrieval.
STOPWORDS = frozenset(
    {
        # English
        "a", "about", "after", "all", "also", "am", "an", "and", "any", "are", "as", "at",
        "be", "been", "but", "by", "can", "could", "did", "do", "does", "for", "from",
        "had", "has", "have", "he", "her", "him", "his", "how", "if", "in", "into", "is",
        "it", "its", "just", "me", "my", "no", "not", "of", "on", "or", "our", "out",
        "so", "she", "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "too", "up", "us", "was", "we", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
        # German
        # (am, an, in, so, was are already listed above)
        "aber", "als", "auch", "auf", "aus", "bei", "bin", "bis", "da", "das",
        "dass", "dem", "den", "der", "des", "die", "doch", "du", "ein", "eine", "einem",
        "einen", "einer", "es", "für", "hat", "ich", "ihr", "im", "ist", "ja", "mit",
        "nach", "nicht", "noch", "nur", "oder", "sie", "sind", "über", "um", "und",
        "uns", "von", "vor", "war", "wie", "wir", "wo", "zu", "zum", "zur",
    }
)  # fmt: skip


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens of at least two characters, stopwords removed."""
    return [
        token
        for token in _TOKEN_RE.findall(text.lower())
        if len(token) >= 2 and token not in STOPWORDS
    ]


class LexicalIndex:
    """Okapi BM25 over ``(id, text)`` documents.

    ``k1`` and ``b`` are the classic defaults (1.5 / 0.75); the IDF is the
    non-negative ``log(1 + (N - df + 0.5) / (df + 0.5))`` variant.
    """

    def __init__(self, docs: Iterable[tuple[str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.ids: list[str] = []
        self._lengths = array("I")
        self._terms: dict[str, int] = {}
        self._postings_doc: list[array] = []
        self._postings_tf: list[array] = []
        for doc_id, text in docs:
            number = len(self.ids)
            self.ids.append(doc_id)
            counts = Counter(tokenize(text or ""))
            self._lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                slot = self._terms.get(term)
                if slot is None:
                    slot = len(self._postings_doc)
                    self._terms[term] = slot
                    self._postings_doc.append(array("I"))
                    self._postings_tf.append(array("I"))
                self._postings_doc[slot].append(number)
                self._postings_tf[slot].append(tf)
        total = sum(self._lengths)
        self._avgdl = total / len(self.ids) if self.ids else 0.0

    def __len__(self) -> int:
        return len(self.ids)

    def idf(self, term: str) -> float:
        """Inverse document frequency of ``term`` (0.0 when unknown)."""
        slot = self._terms.get(term)
        if slot is None:
            return 0.0
        df = len(self._postings_doc[slot])
        n = len(self.ids)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(
        self,
        query: str,
        k: int,
        allowed: Callable[[str], bool] | None = None,
    ) -> list[tuple[str, float, int]]:
        """Return up to ``k`` ``(id, score, matched_terms)`` tuples, best first.

        ``matched_terms`` counts the distinct query terms a document contains.
        ``allowed`` (called with the document id) drops documents before ranking.
        """
        if k <= 0 or not self.ids:
            return []
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms:
            return []
        scores: dict[int, float] = {}
        matched: dict[int, int] = {}
        k1, b = self.k1, self.b
        avgdl = self._avgdl or 1.0
        for term in terms:
            slot = self._terms.get(term)
            if slot is None:
                continue
            idf = self.idf(term)
            docs = self._postings_doc[slot]
            tfs = self._postings_tf[slot]
            for number, tf in zip(docs, tfs, strict=True):
                norm = k1 * (1.0 - b + b * self._lengths[number] / avgdl)
                scores[number] = scores.get(number, 0.0) + idf * tf * (k1 + 1.0) / (tf + norm)
                matched[number] = matched.get(number, 0) + 1
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        out: list[tuple[str, float, int]] = []
        for number, score in ranked:
            doc_id = self.ids[number]
            if allowed is not None and not allowed(doc_id):
                continue
            out.append((doc_id, score, matched[number]))
            if len(out) >= k:
                break
        return out
