"""Turn a stream of text deltas into speakable chunks (mostly whole sentences).

Pure logic, no I/O. The voice pipeline feeds LLM deltas in and hands every chunk
that comes out to the text-to-speech voice, so the first words can be spoken
while the rest of the answer is still being written.

Invariant: joining all chunks (``feed`` + ``flush``) with single spaces gives
the whitespace-normalised input, however the deltas were split.
"""

from __future__ import annotations

import re

# A sentence end: terminator, optional closing characters, then whitespace that is
# already in the buffer (a terminator at the very end of the buffer is never split,
# which keeps "3.5" and "..." intact). A line break always ends a sentence.
_SENTENCE_END = re.compile(r"(?P<term>\.|!|\?|…|--)[\"'”’»)]*(?=\s)|\n")
# Clause boundaries: the end index is right after the punctuation / dash.
_CLAUSE_END = re.compile(r"[,;:](?=\s)|\s[-–—](?=\s)")

_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "st", "e.g", "i.e", "z.b", "bzw", "ca"}
)


def _norm(text: str) -> str:
    return " ".join(text.split())


class SentenceChunker:
    """Collects text deltas and emits sentence-sized chunks as soon as they are whole."""

    def __init__(
        self, min_chars: int = 12, first_max_chars: int = 90, max_chars: int = 240
    ) -> None:
        self.min_chars = min_chars
        self.first_max_chars = first_max_chars
        self.max_chars = max_chars
        self.emitted = 0
        self._buf = ""

    def feed(self, delta: str) -> list[str]:
        self._buf += delta
        return self._drain()

    def flush(self) -> list[str]:
        text = _norm(self._buf)
        self._buf = ""
        if not text:
            return []
        self.emitted += 1
        return [text]

    def discard(self) -> str:
        """Drop the unfinished remainder and return it (whitespace-normalised)."""
        text = _norm(self._buf)
        self._buf = ""
        return text

    # -- internals ---------------------------------------------------------

    def _drain(self) -> list[str]:
        out: list[str] = []
        while True:
            end = self._next_end()
            if end is None:
                break
            chunk = _norm(self._buf[:end])
            self._buf = self._buf[end:].lstrip()
            if chunk:
                out.append(chunk)
                self.emitted += 1
        return out

    def _next_end(self) -> int | None:
        end = self._sentence_end()
        if end is not None:
            return end
        if self.emitted == 0 and len(self._buf) >= self.first_max_chars:
            end = self._clause_end(self.min_chars)
            if end is not None:
                return end  # otherwise keep waiting for a boundary (or max_chars)
        if len(self._buf) >= self.max_chars:
            end = self._clause_end(1)
            if end is not None:
                return end
            stripped = self._buf.rstrip()
            for i in range(len(stripped) - 1, 0, -1):
                if stripped[i].isspace() and _norm(stripped[:i]):
                    return i
        return None

    def _sentence_end(self) -> int | None:
        for m in _SENTENCE_END.finditer(self._buf):
            if m.group("term") == "." and self._is_abbreviation(m.start()):
                continue
            if len(_norm(self._buf[: m.end()])) < self.min_chars:
                continue  # too short on its own: merge with the next sentence
            return m.end()
        return None

    def _is_abbreviation(self, dot_pos: int) -> bool:
        tokens = self._buf[:dot_pos].split()
        if not tokens or self._buf[dot_pos - 1].isspace():
            return False
        token = tokens[-1].lstrip("\"'“‘(«»[").lower()
        return token in _ABBREVIATIONS

    def _clause_end(self, min_len: int) -> int | None:
        best: int | None = None
        for m in _CLAUSE_END.finditer(self._buf):
            if len(_norm(self._buf[: m.end()])) >= min_len:
                best = m.end()
        return best
