"""Turn raw ``.docx`` transcripts into ingestable markdown sessions.

Speech-to-text exports arrive as a single ``.docx`` holding one enormous
paragraph of spoken language.  This module extracts that text with nothing but
the standard library, restores paragraph breaks, guesses a title and a date,
detects transcripts that are already contained in a longer one, and writes the
result to ``knowledge/sessions/<slug>.md`` with a YAML front-matter block.  The
original document is moved to ``knowledge/raw/`` — that directory holds only
``.docx`` files, which the ingestor ignores, so it never becomes knowledge.

Cleanup is structural only: whitespace is normalised and sentences are
regrouped, but no word is ever removed.  The spoken voice is the point;
condensing is left to the optional LLM distillation (``--distill``).

Exposed as the ``gaia-prep`` CLI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import unicodedata
import zipfile
from datetime import date
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import httpx
import yaml
from pydantic import BaseModel, Field

from gaia.config import Settings, get_settings
from gaia.rag import schema
from gaia.rag.distill import distill_long
from gaia.rag.formats import SUPPORTED, merge_turns, parse_file

logger = logging.getLogger(__name__)

#: WordprocessingML namespace, as an ElementTree tag prefix.
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DOCUMENT_XML = "word/document.xml"

#: Where converted documents and consumed originals go, below the knowledge dir.
SESSIONS_DIR = "sessions"
RAW_DIR = "raw"

#: Directories the scan never descends into (it only looks at the top level).
SKIP_DIRS = frozenset({SESSIONS_DIR, RAW_DIR, "samples", "conversations"})

#: A source paragraph shorter than this keeps its own break instead of being
#: re-grouped by sentence count.
KEEP_PARAGRAPH_WORDS = 200

#: A first paragraph with fewer real words than this may be read as a heading.
HEADING_MAX_WORDS = 15

#: How much of a transcript's head and tail decides containment in another one.
EDGE_CHARS = 500

ACTION_CONVERTED = "converted"
ACTION_SKIPPED_DUPLICATE = "skipped-duplicate"
ACTION_SKIPPED_IMPORTED = "skipped-imported"
ACTION_FAILED = "failed"
ACTION_DISTILLED = "distilled"
ACTION_REDISTILLED = "redistilled"

#: Folder (below the knowledge dir) that ``gaia-prep`` without paths also scans.
INBOX_DIR = "inbox"
MANIFEST_FILE = "prep_manifest.json"

#: Folder below ``settings.data_dir`` where ``distill_long`` caches its map notes.
DISTILL_CACHE_DIR = "distill"

_ZERO_WIDTH = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_WHITESPACE = re.compile(r"\s+")
_SLUG_UNSAFE = re.compile(r"[^a-z0-9]+")

#: Split after ``.``/``!``/``?`` (plus closing quotes) when the next sentence
#: opens with a capital, a digit or an opening quote.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])[\"'’”)\]]*\s+(?=[\"'‘“(\[]*[A-Z0-9])")
_TRAILING_WORD = re.compile(r"([\w.]+)\.$")

#: Words whose trailing dot ends an abbreviation, not a sentence.
_ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "no", "fig", "approx"}
)

_MONTHS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
_MONTH_NAMES = "|".join(_MONTHS)
_DATE_ISO = re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b")
_DATE_MONTH_FIRST = re.compile(
    rf"\b({_MONTH_NAMES})\w*\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_DATE_DAY_FIRST = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTH_NAMES})\w*\.?,?\s+(\d{{4}})\b", re.IGNORECASE
)
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")

#: How far into the first paragraph a date is still considered part of a header.
_DATE_SCAN_CHARS = 200

# ------------------------------------------------------------------ extraction


def extract_docx_text(path: Path | str) -> list[str]:
    """Return the non-empty paragraphs of a ``.docx``, in document order.

    A ``.docx`` is a zip archive whose ``word/document.xml`` holds ``<w:p>``
    paragraphs made of ``<w:t>`` text runs; runs are joined, whitespace is
    normalised and empty paragraphs are dropped.  No third-party reader needed.
    """
    with zipfile.ZipFile(path) as archive:
        document = archive.read(_DOCUMENT_XML)
    root = ElementTree.fromstring(document)
    paragraphs: list[str] = []
    for node in root.iter(f"{_W}p"):
        text = normalise("".join(run.text or "" for run in node.iter(f"{_W}t")))
        if text:
            paragraphs.append(text)
    return paragraphs


def normalise(text: str) -> str:
    """Collapse unicode whitespace quirks without touching any word."""
    text = unicodedata.normalize("NFC", text)
    text = _ZERO_WIDTH.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


# -------------------------------------------------------------------- cleanup


def split_sentences(text: str) -> list[str]:
    """Split ``text`` into sentences, keeping known abbreviations intact."""
    sentences: list[str] = []
    for piece in _SENTENCE_SPLIT.split(text):
        piece = piece.strip()
        if not piece:
            continue
        if sentences and _ends_with_abbreviation(sentences[-1]):
            sentences[-1] = f"{sentences[-1]} {piece}"
        else:
            sentences.append(piece)
    return sentences


def _ends_with_abbreviation(sentence: str) -> bool:
    """Whether the final dot of ``sentence`` abbreviates rather than terminates."""
    match = _TRAILING_WORD.search(sentence)
    if not match:
        return False
    word = match.group(1).rstrip(".")
    return len(word) == 1 or word.lower() in _ABBREVIATIONS


def reflow(paragraphs: list[str], sentences_per_para: int = 5) -> list[str]:
    """Restore readable paragraphs without editing a single word.

    A source paragraph shorter than :data:`KEEP_PARAGRAPH_WORDS` keeps its own
    break; a longer one — the usual one-blob STT export — is split into
    sentences and regrouped into paragraphs of ``sentences_per_para``.
    """
    per_para = max(1, sentences_per_para)
    out: list[str] = []
    for paragraph in paragraphs:
        text = normalise(paragraph)
        if not text:
            continue
        if len(text.split()) < KEEP_PARAGRAPH_WORDS:
            out.append(text)
            continue
        sentences = split_sentences(text)
        for start in range(0, len(sentences), per_para):
            out.append(" ".join(sentences[start : start + per_para]))
    return out


# ------------------------------------------------------------------- metadata


def guess_meta(filename: str, paragraphs: list[str]) -> dict[str, Any]:
    """Guess title, date and provenance for one transcript.

    The first paragraph becomes the title when it reads like a heading — the
    caller then drops it from the body, which ``title_from_body`` signals.
    Otherwise the cleaned filename stem is used.  ``date`` is only present when
    one could be read, as an ISO date or a bare year.
    """
    original = Path(filename).name
    first = normalise(paragraphs[0]) if paragraphs else ""
    heading = bool(first) and _looks_like_heading(first)
    title = first.rstrip(" .").strip() if heading else clean_stem(original)
    meta: dict[str, Any] = {
        "title": title or clean_stem(original),
        "source": "docx-import",
        "original": original,
        "title_from_body": heading,
    }
    found = _find_date(first if heading else first[:_DATE_SCAN_CHARS], meta["title"])
    if found:
        meta["date"] = found
    return meta


def clean_stem(filename: str) -> str:
    """Turn a filename into a human title: no extension, no underscores, no cruft."""
    stem = Path(filename).stem
    cleaned = normalise(stem.replace("_", " ")).strip(" -–—,")
    return cleaned or stem


def _looks_like_heading(text: str) -> bool:
    """Whether a paragraph reads as a title rather than as spoken content."""
    words = [word for word in text.split() if any(char.isalnum() for char in word)]
    if not words or len(words) >= HEADING_MAX_WORDS:
        return False
    if not (text[0].isupper() or text[0].isdigit() or text[0] in "\"'“‘"):
        return False
    return not any(char in ".!?" for char in text.rstrip(".!?"))


def _find_date(*candidates: str) -> str:
    """Return the first ISO date or year found in ``candidates``, else ``""``."""
    for text in candidates:
        if not text:
            continue
        for pattern, order in (
            (_DATE_ISO, "ymd"),
            (_DATE_MONTH_FIRST, "mdy"),
            (_DATE_DAY_FIRST, "dmy"),
        ):
            match = pattern.search(text)
            if match:
                iso = _as_iso(match.groups(), order)
                if iso:
                    return iso
        year = _YEAR.search(text)
        if year:
            return year.group(1)
    return ""


def _as_iso(groups: tuple[str, ...], order: str) -> str:
    """Build ``YYYY-MM-DD`` from a matched date, or ``""`` if it is not a real day."""
    parts = dict(zip(order, groups, strict=True))
    month = parts["m"]
    try:
        moment = date(
            int(parts["y"]),
            int(month) if month.isdigit() else _MONTHS[month.lower()],
            int(parts["d"]),
        )
    except (KeyError, ValueError):
        return ""
    return moment.isoformat()


# ------------------------------------------------------------------ duplicates


def is_contained(needle_text: str, hay_text: str, edge_chars: int = EDGE_CHARS) -> bool:
    """Whether ``needle_text`` looks like an excerpt of ``hay_text``.

    Comparing the first and last ``edge_chars`` of the normalised, lowercased
    needle is enough to recognise a re-export of the same recording without
    paying for a full diff of tens of thousands of words.
    """
    needle = normalise(needle_text).lower()
    hay = normalise(hay_text).lower()
    if not needle or not hay:
        return False
    return needle[:edge_chars] in hay and needle[-edge_chars:] in hay


# --------------------------------------------------------------------- writing


def slugify(text: str) -> str:
    """Reduce a title to a lowercase ascii filename slug."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = _SLUG_UNSAFE.sub("-", ascii_text.lower()).strip("-")
    return slug[:80].strip("-") or "session"


def render_document(
    meta: dict[str, Any], paragraphs: list[str], distilled: str | None = None
) -> str:
    """Render front matter, an optional distillation and the transcript body."""
    front_matter: dict[str, Any] = {"title": meta["title"]}
    if meta.get("date"):
        front_matter["date"] = meta["date"]
    front_matter["source"] = meta.get("source", "docx-import")
    front_matter["original"] = meta.get("original", "")
    front_matter["imported"] = date.today().isoformat()
    parts = [
        "---",
        yaml.safe_dump(front_matter, sort_keys=False, allow_unicode=True, width=200).rstrip("\n"),
        "---",
        "",
        f"# {meta['title']}",
        "",
    ]
    if distilled:
        parts += [distilled.strip(), ""]
    parts += ["## Transcript", "", "\n\n".join(paragraphs), ""]
    return "\n".join(parts)


def write_session(
    knowledge_dir: Path | str,
    meta: dict[str, Any],
    paragraphs: list[str],
    distilled: str | None = None,
) -> Path:
    """Write one converted transcript to ``<knowledge_dir>/sessions/<slug>.md``."""
    sessions = Path(knowledge_dir) / SESSIONS_DIR
    sessions.mkdir(parents=True, exist_ok=True)
    path = _free_path(sessions, slugify(meta["title"]), ".md")
    path.write_text(render_document(meta, paragraphs, distilled), encoding="utf-8")
    return path


def move_to_raw(knowledge_dir: Path | str, path: Path) -> Path:
    """Move a consumed original into ``<knowledge_dir>/raw/``."""
    raw = Path(knowledge_dir) / RAW_DIR
    raw.mkdir(parents=True, exist_ok=True)
    target = _free_path(raw, path.stem, path.suffix)
    shutil.move(str(path), target)
    return target


def _free_path(directory: Path, stem: str, suffix: str) -> Path:
    """Return ``directory/stem+suffix``, numbered up if that name is taken."""
    path = directory / f"{stem}{suffix}"
    counter = 2
    while path.exists():
        path = directory / f"{stem}-{counter}{suffix}"
        counter += 1
    return path


# ---------------------------------------------------------------- distillation

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DISTILL_MAX_TOKENS = 2000
DISTILL_TIMEOUT_S = 180.0

DISTILL_PROMPT = """You are preparing a spoken transcript for a knowledge base.

Read the transcript and answer with exactly these three markdown sections and \
nothing else:

## Summary
Roughly 150 words describing what is said and by whom.

## Themes
One line: 5 to 10 themes, comma separated.

## Key statements
5 to 10 short verbatim quotes from the transcript, one markdown list item each.

Transcript title: {title}

Transcript:
{text}
"""


def distill(
    text: str,
    title: str,
    client: Any,
    *,
    api_key: str = "",
    model: str = "",
) -> str | None:
    """Ask an LLM for summary, themes and key statements — or ``None``.

    Runs against OpenRouter's OpenAI-compatible chat completions endpoint with
    ``client`` (an ``httpx.Client``).  Every failure is a warning and a ``None``:
    a distillation is a nice-to-have, the transcript itself is the knowledge.
    """
    if not api_key:
        logger.warning("no OPENROUTER key, skipping distillation")
        return None
    model = model or get_settings().llm_model
    try:
        response = client.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "max_tokens": DISTILL_MAX_TOKENS,
                "messages": [
                    {"role": "user", "content": DISTILL_PROMPT.format(title=title, text=text)}
                ],
            },
            timeout=DISTILL_TIMEOUT_S,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
    except Exception:
        logger.warning("distillation failed for %r — writing it without", title, exc_info=True)
        return None
    content = str(content or "").strip()
    if not content:
        logger.warning("empty distillation for %r — writing it without", title)
    return content or None


# ----------------------------------------------------------------- the run


class FileReport(BaseModel):
    """What happened to one ``.docx``."""

    original: str
    words: int = 0
    title: str = ""
    date: str = ""
    action: str = ACTION_CONVERTED
    output: str = ""
    duplicate_of: str = ""
    distilled: bool = False
    error: str = ""


class PrepReport(BaseModel):
    """Outcome of one ``gaia-prep`` run."""

    files: list[FileReport] = Field(default_factory=list)
    dry_run: bool = False

    @property
    def converted(self) -> int:
        return sum(1 for file in self.files if file.action == ACTION_CONVERTED)

    @property
    def skipped(self) -> int:
        return sum(1 for file in self.files if file.action == ACTION_SKIPPED_DUPLICATE)

    @property
    def already_imported(self) -> int:
        return sum(1 for file in self.files if file.action == ACTION_SKIPPED_IMPORTED)

    @property
    def failed(self) -> int:
        return sum(1 for file in self.files if file.action == ACTION_FAILED)

    @property
    def redistilled(self) -> int:
        return sum(1 for file in self.files if file.action == ACTION_REDISTILLED)


class _Document(BaseModel):
    """One extracted transcript, before anything is written."""

    path: Path
    meta: dict[str, Any]
    paragraphs: list[str]
    words: int


def iter_docx(knowledge_dir: Path | str) -> list[Path]:
    """Return the raw ``.docx`` files at the top level of the knowledge dir."""
    directory = Path(knowledge_dir)
    if not directory.is_dir():
        logger.warning("knowledge dir %s does not exist", directory)
        return []
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file()
        and path.suffix.lower() == ".docx"
        and not path.name.startswith((".", "~$"))
    )


def prep_run(
    knowledge_dir: Path | str,
    *,
    distill_enabled: bool = False,
    dry_run: bool = False,
    settings: Settings | None = None,
    client: Any | None = None,
) -> PrepReport:
    """Convert every raw ``.docx`` below ``knowledge_dir`` into a session file."""
    documents = [_read(path) for path in iter_docx(knowledge_dir)]
    report = PrepReport(dry_run=dry_run)
    if not documents:
        return report

    owned_client = None
    if distill_enabled and client is None:
        owned_client = httpx.Client(timeout=DISTILL_TIMEOUT_S)
        client = owned_client
    api_key, model = "", ""
    if distill_enabled:
        settings = settings or get_settings()
        api_key, model = settings.openrouter_api_key, settings.llm_model

    try:
        for document in documents:
            file_report = FileReport(
                original=document.path.name,
                words=document.words,
                title=document.meta["title"],
                date=str(document.meta.get("date", "")),
            )
            container = _container_of(document, documents)
            if container is not None:
                file_report.action = ACTION_SKIPPED_DUPLICATE
                file_report.duplicate_of = container.path.name
                logger.info(
                    "%s is contained in %s — no markdown written",
                    document.path.name,
                    container.path.name,
                )
            elif not dry_run:
                distilled = None
                if distill_enabled:
                    distilled = distill(
                        "\n\n".join(document.paragraphs),
                        document.meta["title"],
                        client,
                        api_key=api_key,
                        model=model,
                    )
                written = write_session(
                    knowledge_dir, document.meta, document.paragraphs, distilled
                )
                file_report.output = written.relative_to(Path(knowledge_dir)).as_posix()
                file_report.distilled = distilled is not None
            if not dry_run:
                move_to_raw(knowledge_dir, document.path)
            report.files.append(file_report)
    finally:
        if owned_client is not None:
            owned_client.close()
    return report


def _read(path: Path) -> _Document:
    """Extract, reflow and describe one ``.docx``."""
    paragraphs = extract_docx_text(path)
    meta = guess_meta(path.name, paragraphs)
    body = paragraphs[1:] if meta["title_from_body"] else paragraphs
    reflowed = reflow(body)
    return _Document(
        path=path,
        meta=meta,
        paragraphs=reflowed,
        words=sum(len(paragraph.split()) for paragraph in reflowed),
    )


def _container_of(document: _Document, documents: list[_Document]) -> _Document | None:
    """Return the larger document that already contains ``document``, if any."""
    text = "\n".join(document.paragraphs)
    for other in documents:
        if other.path == document.path:
            continue
        if (other.words, other.path.name) <= (document.words, document.path.name):
            continue  # only ever fold a transcript into a bigger one
        if is_contained(text, "\n".join(other.paragraphs)):
            return other
    return None


# ------------------------------------------------------------- tree import


def _is_ignored(path: Path) -> bool:
    name = path.name
    return name.startswith((".", "~$")) or name == schema.META_FILE


def _collect(paths: list[Path | str]) -> list[tuple[Path, Path | None]]:
    """Return ``(file, root)`` pairs; ``root`` is the given directory (``None`` for a file)."""
    found: list[tuple[Path, Path | None]] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for file in sorted(path.rglob("*")):
                relative = file.relative_to(path)
                if not file.is_file() or any(_is_ignored(Path(part)) for part in relative.parts):
                    continue
                if file.suffix.lower() not in SUPPORTED or file in seen:
                    continue
                seen.add(file)
                found.append((file, path))
        elif path.is_file():
            if not _is_ignored(path) and path not in seen:
                seen.add(path)
                found.append((path, None))
        else:
            logger.warning("%s does not exist", path)
            found.append((path, None))
    return found


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_manifest(path: Path) -> dict[str, str]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def _save_manifest(path: Path, manifest: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temp.replace(path)


def _raw_relative(file: Path, root: Path | None, knowledge_dir: Path) -> Path:
    """Where below ``knowledge/raw/`` an original goes: its path below the knowledge
    dir if it lives there, else below the parent of the given directory."""
    try:
        return file.resolve().relative_to(knowledge_dir.resolve())
    except ValueError:
        pass
    if root is not None:
        return Path(root.name) / file.relative_to(root)
    return Path(file.name)


_GENERIC_SPEAKER = re.compile(r"^speaker[\s_-]*\d+$", re.IGNORECASE)


def _turn_speakers(turns: list[Any]) -> list[str]:
    """Distinct real speaker names in order of first appearance (no ``Speaker 1``)."""
    names: list[str] = []
    for turn in turns:
        name = (turn.speaker or "").strip()
        if name and not _GENERIC_SPEAKER.match(name) and name not in names:
            names.append(name)
    return names


def _build_document(
    file: Path, root: Path | None, defaults: dict[str, Any]
) -> tuple[dict[str, Any], str]:
    """Parse ``file`` and return ``(meta, body)`` (priority: overrides > file > folder > guess)."""
    parsed = parse_file(file)
    texts = [turn.text for turn in parsed.turns if turn.text.strip()]
    if not texts:
        raise ValueError(f"no text found in {file.name}")
    guessed = guess_meta(file.name, texts)
    structured = any(turn.speaker or turn.start_s is not None for turn in parsed.turns)

    turns = list(parsed.turns)
    title = str(parsed.meta.get("title") or parsed.title or "").strip()
    if not title:
        title = clean_stem(file.name)
        first = turns[0]
        if (
            not structured
            and guessed["title_from_body"]
            and not first.speaker
            and first.start_s is None
        ):
            title = guessed["title"]
            turns = turns[1:]  # the heading became the title

    meta: dict[str, Any] = {"source": f"{file.suffix.lower().lstrip('.')}-import"}
    meta["original"] = file.name
    if guessed.get("date"):
        meta["date"] = guessed["date"]
    if root is not None:
        meta.update(schema.folder_defaults(file, root))
    for layer in (parsed.meta, defaults):
        meta.update({k: v for k, v in layer.items() if v not in (None, "", [])})
    meta["title"] = defaults.get("title") or title
    if not meta.get("speakers"):
        names = _turn_speakers(turns)
        if names:
            meta["speakers"] = names

    if structured:
        body = schema.turns_to_markdown(merge_turns(turns))
    else:
        body = "\n\n".join(reflow([turn.text for turn in turns]))
    return meta, body


_TIMESTAMP = re.compile(r"\[\d{1,2}:\d{2}:\d{2}\]")
_SPEAKER_PREFIX = re.compile(r"\*\*[^*\n]+?:\*\*")
_WORD = re.compile(r"\w+")
_TRANSCRIPT_LINE = re.compile(r"^## Transcript[ \t\r]*$", re.MULTILINE)
_H1_LINE = re.compile(r"^# (.+?)[ \t\r]*$", re.MULTILINE)


def _comparable(text: str) -> str:
    """Reduce a transcript to its words: no timestamps, no speaker labels, no punctuation."""
    text = _SPEAKER_PREFIX.sub(" ", _TIMESTAMP.sub(" ", text))
    return " ".join(word.lower() for word in _WORD.findall(text))


def _folder_texts(
    folder: Path, knowledge: Path, cache: dict[Path, list[tuple[str, str]]]
) -> list[tuple[str, str]]:
    """``(path below knowledge, comparable transcript)`` of the sessions in ``folder``.

    Read once per run and cached; the caller appends what the run imports.
    """
    if folder not in cache:
        texts: list[tuple[str, str]] = []
        if folder.is_dir():
            for path in sorted(folder.glob("*.md")):
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                match = _TRANSCRIPT_LINE.search(text)
                transcript = text[match.end() :] if match else _split_front_matter(text)[1]
                texts.append((path.relative_to(knowledge).as_posix(), _comparable(transcript)))
        cache[folder] = texts
    return cache[folder]


def _contained_in(comparable: str, known: list[tuple[str, str]]) -> str | None:
    """Return the path of the first known session that contains ``comparable``."""
    for existing, text in known:
        if is_contained(comparable, text):
            return existing
    return None


def prep_tree(
    paths: list[Path | str],
    knowledge_dir: Path | str,
    *,
    defaults: dict[str, Any] | None = None,
    distill_enabled: bool = False,
    dry_run: bool = False,
    move: bool = True,
    settings: Settings | None = None,
    client: Any | None = None,
) -> PrepReport:
    """Import files and folder trees of any supported format as session files.

    Metadata priority: ``defaults`` (CLI overrides) > the file's own front matter
    > ``_meta.yaml``/folder defaults > guessed.  Each file is imported once: the
    sha256 of the original maps to its output in ``data/prep_manifest.json``.
    A file whose text is already contained in a session of the same target
    folder (on disk or imported earlier in this run, e.g. the ``.srt`` and the
    cleaned ``.txt`` of one talk) is ``skipped-duplicate``: nothing is written,
    its sha256 maps to that original session.  Nothing is ever deleted or
    overwritten.  A failing file is reported as ``failed`` and never stops the run.
    """
    knowledge = Path(knowledge_dir)
    overrides = {k: v for k, v in (defaults or {}).items() if v not in (None, "")}
    report = PrepReport(dry_run=dry_run)
    files = _collect(paths)
    if not files:
        return report

    settings = settings or get_settings()
    manifest_path = Path(settings.data_dir) / MANIFEST_FILE
    manifest = _load_manifest(manifest_path)
    folder_cache: dict[Path, list[tuple[str, str]]] = {}

    owned_client = None
    if distill_enabled and client is None:
        owned_client = httpx.Client(timeout=DISTILL_TIMEOUT_S)
        client = owned_client
    try:
        for file, root in files:
            entry = FileReport(original=file.name)
            report.files.append(entry)
            try:
                digest = _sha256(file)
                known = manifest.get(digest)
                if known and (knowledge / known).exists():
                    entry.action = ACTION_SKIPPED_IMPORTED
                    entry.output = known
                    continue
                meta, body = _build_document(file, root, overrides)
                model = schema.SessionMeta.model_validate(meta)
                entry.title, entry.date = model.title, model.date
                entry.words = len(body.split())
                target = schema.session_path(knowledge, model)
                known_texts = _folder_texts(target.parent, knowledge, folder_cache)
                comparable = _comparable(body)
                original = _contained_in(comparable, known_texts)
                if original is not None:
                    entry.action = ACTION_SKIPPED_DUPLICATE
                    entry.duplicate_of = original
                    logger.info("%s is contained in %s — no session written", file, original)
                    if not dry_run:
                        manifest[digest] = original
                        _save_manifest(manifest_path, manifest)
                        if move:
                            _move_original(file, _raw_relative(file, root, knowledge), knowledge)
                    continue
                for existing, text in known_texts:
                    if is_contained(text, comparable):
                        logger.warning(
                            "%s contains the already imported %s — importing it anyway",
                            file,
                            existing,
                        )
                if dry_run:
                    entry.output = target.relative_to(knowledge).as_posix()
                    known_texts.append((entry.output, comparable))
                    continue
                distilled = None
                if distill_enabled:
                    distilled = distill_long(
                        body,
                        model.title,
                        client,
                        api_key=settings.openrouter_api_key,
                        model=settings.distill_model or settings.llm_model,
                        section_words=settings.distill_section_words,
                        concurrency=settings.distill_concurrency,
                        cache_dir=Path(settings.data_dir) / DISTILL_CACHE_DIR,
                    )
                written = schema.write_session(knowledge, model, body, distilled)
                entry.output = written.relative_to(knowledge).as_posix()
                entry.distilled = distilled is not None
                known_texts.append((entry.output, comparable))
                manifest[digest] = entry.output
                _save_manifest(manifest_path, manifest)
                if move:
                    _move_original(file, _raw_relative(file, root, knowledge), knowledge)
            except Exception as exc:
                logger.warning("could not import %s", file, exc_info=True)
                entry.action = ACTION_FAILED
                entry.error = str(exc) or type(exc).__name__
    finally:
        if owned_client is not None:
            owned_client.close()
    return report


def _move_original(file: Path, relative: Path, knowledge_dir: Path) -> Path:
    """Move a consumed original to ``<knowledge_dir>/raw/<relative>``."""
    if relative.parts and relative.parts[0] == RAW_DIR:
        return file  # already archived
    target_dir = knowledge_dir / RAW_DIR / relative.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    target = _free_path(target_dir, relative.stem, relative.suffix)
    shutil.move(str(file), target)
    return target


def distill_missing(
    knowledge_dir: Path | str,
    *,
    dry_run: bool = False,
    settings: Settings | None = None,
    client: Any | None = None,
) -> PrepReport:
    """Distil every ``sessions/**/*.md`` that has no ``## Summary`` yet.

    The distillation is inserted right after the ``# Title`` line.
    """
    knowledge = Path(knowledge_dir)
    report = PrepReport(dry_run=dry_run)
    sessions = knowledge / SESSIONS_DIR
    if not sessions.is_dir():
        return report
    todo: list[tuple[Path, str]] = []
    for path in sorted(sessions.rglob("*.md")):
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        if not re.search(r"^## Summary\s*$", text, re.MULTILINE):
            todo.append((path, text))
    if not todo:
        return report

    settings = settings or get_settings()
    owned_client = None
    if not dry_run and client is None:
        owned_client = httpx.Client(timeout=DISTILL_TIMEOUT_S)
        client = owned_client
    try:
        for path, text in todo:
            entry = FileReport(
                original=path.relative_to(knowledge).as_posix(), action=ACTION_DISTILLED
            )
            report.files.append(entry)
            if dry_run:
                continue
            try:
                front, body = _split_front_matter(text)
                title_match = re.search(r"^# (.+)$", body, re.MULTILINE)
                title = title_match.group(1).strip() if title_match else path.stem
                transcript = body.split("## Transcript", 1)[-1] if "## Transcript" in body else body
                entry.title = title
                entry.words = len(transcript.split())
                distilled = distill_long(
                    transcript.strip(),
                    title,
                    client,
                    api_key=settings.openrouter_api_key,
                    model=settings.distill_model or settings.llm_model,
                    section_words=settings.distill_section_words,
                    concurrency=settings.distill_concurrency,
                    cache_dir=Path(settings.data_dir) / DISTILL_CACHE_DIR,
                )
                if not distilled:
                    entry.action = ACTION_FAILED
                    entry.error = "no distillation"
                    continue
                if title_match:
                    end = title_match.end()
                    body = f"{body[:end]}\n\n{distilled.strip()}\n{body[end:]}"
                else:
                    body = f"{distilled.strip()}\n\n{body}"
                path.write_text(front + body, encoding="utf-8")
                entry.distilled = True
            except Exception as exc:
                logger.warning("could not distil %s", path, exc_info=True)
                entry.action = ACTION_FAILED
                entry.error = str(exc) or type(exc).__name__
    finally:
        if owned_client is not None:
            owned_client.close()
    return report


def _split_front_matter(text: str) -> tuple[str, str]:
    """Split ``text`` into ``(front matter block incl. fences, rest)``."""
    match = re.match(r"\A---\s*\n.*?\n---[ \t]*\n", text, re.DOTALL)
    if not match:
        return "", text
    return text[: match.end()], text[match.end() :]


def redistill(
    knowledge_dir: Path | str,
    prefix: str = "",
    *,
    dry_run: bool = False,
    settings: Settings | None = None,
    client: Any | None = None,
) -> PrepReport:
    """Replace the distillation of every ``sessions/**/*.md`` whose path starts with ``prefix``.

    ``prefix`` is matched against the path below ``knowledge_dir`` (for
    example ``sessions/cork-gathering/``).  Everything between the ``# Title``
    line and the ``## Transcript`` line is replaced by a fresh distillation;
    front matter, title line and transcript stay byte for byte as they were.  A
    file without those lines or without a distillation is reported as
    ``failed`` and left untouched.  A dry run checks the structure but neither
    calls the model nor writes anything.
    """
    knowledge = Path(knowledge_dir)
    report = PrepReport(dry_run=dry_run)
    sessions = knowledge / SESSIONS_DIR
    if not sessions.is_dir():
        return report
    paths = [
        path
        for path in sorted(sessions.rglob("*.md"))
        if path.is_file() and path.relative_to(knowledge).as_posix().startswith(prefix)
    ]
    if not paths:
        return report

    settings = settings or get_settings()
    owned_client = None
    if not dry_run and client is None:
        owned_client = httpx.Client(timeout=DISTILL_TIMEOUT_S)
        client = owned_client
    try:
        for path in paths:
            entry = FileReport(
                original=path.relative_to(knowledge).as_posix(), action=ACTION_REDISTILLED
            )
            report.files.append(entry)
            try:
                text = path.read_bytes().decode("utf-8")
                front, body = _split_front_matter(text)
                title_match = _H1_LINE.search(body)
                if title_match is None:
                    entry.action, entry.error = ACTION_FAILED, "no '# Title' line"
                    continue
                transcript_match = _TRANSCRIPT_LINE.search(body, title_match.end())
                if transcript_match is None:
                    entry.action, entry.error = ACTION_FAILED, "no '## Transcript' line"
                    continue
                transcript = body[transcript_match.end() :].strip()
                entry.title = title_match.group(1).strip()
                entry.words = len(transcript.split())
                if dry_run:
                    continue
                distilled = distill_long(
                    transcript,
                    entry.title,
                    client,
                    api_key=settings.openrouter_api_key,
                    model=settings.distill_model or settings.llm_model,
                    section_words=settings.distill_section_words,
                    concurrency=settings.distill_concurrency,
                    cache_dir=Path(settings.data_dir) / DISTILL_CACHE_DIR,
                )
                if not distilled or not distilled.strip():
                    entry.action, entry.error = ACTION_FAILED, "no distillation"
                    continue
                new_body = (
                    f"{body[: title_match.end()]}\n\n{distilled.strip()}\n\n"
                    f"{body[transcript_match.start() :]}"
                )
                _write_atomic(path, front + new_body)
                entry.distilled = True
            except Exception as exc:
                logger.warning("could not redistil %s", path, exc_info=True)
                entry.action = ACTION_FAILED
                entry.error = str(exc) or type(exc).__name__
    finally:
        if owned_client is not None:
            owned_client.close()
    return report


def _write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a temp file in the same folder and a rename."""
    temp = path.with_name(f".{path.name}.tmp")
    try:
        temp.write_bytes(text.encode("utf-8"))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


# ------------------------------------------------------------------------ CLI


def format_report(report: PrepReport) -> list[str]:
    """Render the run as one line per file plus a summary line."""
    lines = [
        f"{file.action:<18} {file.words:>6} words  {file.title}"
        + (f" ({file.date})" if file.date else "")
        + (f"  -> {file.output}" if file.output else "")
        + (f"  (in {file.duplicate_of})" if file.duplicate_of else "")
        + ("  +distilled" if file.distilled else "")
        + (f"  ({file.error})" if file.error else "")
        for file in report.files
    ]
    summary = (
        f"{len(report.files)} file(s): {report.converted} converted, "
        f"{report.skipped} skipped as duplicate"
    )
    if report.already_imported:
        summary += f", {report.already_imported} already imported"
    if report.redistilled:
        summary += f", {report.redistilled} redistilled"
    if report.failed:
        summary += f", {report.failed} failed"
    lines.append(f"{summary} — dry run, nothing written" if report.dry_run else summary)
    return lines


def main(argv: list[str] | None = None) -> int:
    """``gaia-prep`` entry point."""
    parser = argparse.ArgumentParser(
        prog="gaia-prep",
        description="Convert transcripts (txt, md, docx, srt, vtt, json) and folder trees "
        "into ingestable markdown sessions",
    )
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="files or folders to import; without any: top-level .docx files and knowledge/inbox/",
    )
    parser.add_argument("--event", default=None, help="event name for every imported file")
    parser.add_argument("--date", default=None, help="date (YYYY-MM-DD) for every imported file")
    parser.add_argument("--location", default=None, help="location for every imported file")
    parser.add_argument("--language", default=None, help="language code for every imported file")
    parser.add_argument("--speakers", default=None, help='comma separated, e.g. "Anna,Ben"')
    parser.add_argument("--session", default=None, help="session label for every imported file")
    parser.add_argument(
        "--keep", action="store_true", help="leave the originals in place (no move to raw/)"
    )
    parser.add_argument(
        "--distill", action="store_true", help="add an LLM summary, themes and key statements"
    )
    parser.add_argument(
        "--distill-missing",
        action="store_true",
        help="distil every sessions/**/*.md that has no '## Summary' yet",
    )
    parser.add_argument(
        "--redistill",
        nargs="?",
        const="",
        default=None,
        metavar="PREFIX",
        help="replace the distillation of every sessions/**/*.md (only those whose path below "
        "the knowledge dir starts with PREFIX, e.g. sessions/cork-gathering/); front matter "
        "and transcript stay untouched",
    )
    parser.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    parser.add_argument(
        "--knowledge-dir", type=Path, default=None, help="override settings.knowledge_dir"
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level.upper(), format="%(levelname)s %(name)s: %(message)s"
    )
    knowledge_dir = args.knowledge_dir or settings.knowledge_dir
    overrides = {
        key: getattr(args, key)
        for key in ("event", "date", "location", "language", "speakers", "session")
        if getattr(args, key) is not None
    }

    reports: list[PrepReport] = []
    if args.paths:
        reports.append(
            prep_tree(
                args.paths,
                knowledge_dir,
                defaults=overrides,
                distill_enabled=args.distill,
                dry_run=args.dry_run,
                move=not args.keep,
                settings=settings,
            )
        )
    elif not args.distill_missing and args.redistill is None:
        reports.append(
            prep_run(
                knowledge_dir,
                distill_enabled=args.distill,
                dry_run=args.dry_run,
                settings=settings,
            )
        )
        inbox = Path(knowledge_dir) / INBOX_DIR
        if inbox.is_dir():
            reports.append(
                prep_tree(
                    [inbox],
                    knowledge_dir,
                    defaults=overrides,
                    distill_enabled=args.distill,
                    dry_run=args.dry_run,
                    move=not args.keep,
                    settings=settings,
                )
            )
    if args.distill_missing:
        reports.append(distill_missing(knowledge_dir, dry_run=args.dry_run, settings=settings))
    if args.redistill is not None:
        reports.append(
            redistill(knowledge_dir, args.redistill, dry_run=args.dry_run, settings=settings)
        )
    for report in reports:
        for line in format_report(report):
            print(line)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
