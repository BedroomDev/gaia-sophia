"""Preparing raw .docx transcripts: extraction, reflow, metadata, duplicates."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import pytest

from gaia.config import Settings
from gaia.rag.chunker import parse_front_matter
from gaia.rag.prep import (
    ACTION_CONVERTED,
    ACTION_SKIPPED_DUPLICATE,
    PrepReport,
    distill,
    extract_docx_text,
    guess_meta,
    is_contained,
    prep_run,
    reflow,
    slugify,
)

_DOCUMENT = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:body>{body}</w:body></w:document>"
)

HEADING = "Hereditary Chief Phil Lane - World Peace Gathering - Cork Ireland -  July 10th, 2025."

SPEECH = (
    "Beloved relatives. My name is Hereditary Chief Phil Lane, Jr. Of the Dakota nations. "
    "We reach out to you from our hearts. The water remembers everything we say to it. "
    "And the fire, uh, the fire keeps its own counsel. Nobody blew the flame out. "
    "It seemed rude to do that. The morning came in over the harbour. "
    "We sang until the tide turned. Then we walked home together."
)


def make_docx(path: Path, paragraphs: list[str]) -> Path:
    """Write the smallest .docx our extractor can read: paragraphs of text runs."""
    body = "".join(
        "<w:p>" + "".join(f"<w:r><w:t>{escape(run)}</w:t></w:r>" for run in runs) + "</w:p>"
        for runs in ([p] if isinstance(p, str) else p for p in paragraphs)
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("word/document.xml", _DOCUMENT.format(body=body))
    return path


# ----------------------------------------------------------------- extraction


def test_extract_returns_one_string_per_paragraph(tmp_path: Path) -> None:
    path = make_docx(tmp_path / "talk.docx", ["Opening circle", "The tide came in."])
    assert extract_docx_text(path) == ["Opening circle", "The tide came in."]


def test_extract_joins_runs_and_drops_empty_paragraphs(tmp_path: Path) -> None:
    path = make_docx(tmp_path / "talk.docx", [["The tide ", "came in."], "   ", ""])
    assert extract_docx_text(path) == ["The tide came in."]


def test_extract_normalises_unicode_whitespace(tmp_path: Path) -> None:
    path = make_docx(tmp_path / "talk.docx", ["  So I  choose the red pepper."])
    assert extract_docx_text(path) == ["So I choose the red pepper."]


# -------------------------------------------------------------------- reflow


def test_reflow_groups_long_paragraphs_by_sentence_count() -> None:
    blob = " ".join(f"Sentence number {index} happened." for index in range(60))
    paragraphs = reflow([blob], sentences_per_para=5)
    assert len(paragraphs) == 12
    assert all(paragraph.count(".") == 5 for paragraph in paragraphs)
    assert paragraphs[0].startswith("Sentence number 0 happened.")
    assert paragraphs[1].startswith("Sentence number 5 happened.")


def test_reflow_preserves_every_word() -> None:
    source = ("The tide came in. We sang until it turned. " * 60).strip()
    paragraphs = reflow([source], sentences_per_para=3)
    assert set(" ".join(paragraphs).split()) == set(source.split())
    assert len(" ".join(paragraphs).split()) == len(source.split())


def test_reflow_keeps_reasonably_sized_paragraphs_as_they_are() -> None:
    assert reflow(["One. Two. Three. Four. Five. Six. Seven."]) == [
        "One. Two. Three. Four. Five. Six. Seven."
    ]


def test_reflow_does_not_split_after_an_abbreviation() -> None:
    blob = "Phil Lane, Jr. Of the Dakota nations. " * 80
    assert all("Jr." not in paragraph.rsplit(" ", 1)[-1] for paragraph in reflow([blob]))


# ------------------------------------------------------------------ metadata


def test_guess_meta_takes_a_heading_first_paragraph_as_title() -> None:
    meta = guess_meta("Phil Lane, Jr_.docx", [HEADING, SPEECH])
    assert meta["title"].startswith("Hereditary Chief Phil Lane - World Peace Gathering")
    assert meta["title"].endswith("July 10th, 2025")
    assert meta["title_from_body"] is True
    assert meta["date"] == "2025-07-10"
    assert meta["source"] == "docx-import"
    assert meta["original"] == "Phil Lane, Jr_.docx"


def test_guess_meta_falls_back_to_the_cleaned_filename() -> None:
    meta = guess_meta("  Farzam_Kamalabadi,  Davos Gaian Vision.docx", [SPEECH])
    assert meta["title"] == "Farzam Kamalabadi, Davos Gaian Vision"
    assert meta["title_from_body"] is False
    assert "date" not in meta


def test_guess_meta_reads_a_bare_year() -> None:
    meta = guess_meta("davos.docx", ["Farzam Kamalabadi - 2025", SPEECH])
    assert (meta["title"], meta["date"]) == ("Farzam Kamalabadi - 2025", "2025")


def test_guess_meta_handles_an_empty_document() -> None:
    meta = guess_meta("Full interview.docx", [])
    assert meta == {
        "title": "Full interview",
        "source": "docx-import",
        "original": "Full interview.docx",
        "title_from_body": False,
    }


def test_slugify_makes_a_filename() -> None:
    assert (
        slugify("Hereditary Chief Phil Lane — Cork, 2025.")
        == "hereditary-chief-phil-lane-cork-2025"
    )


# ---------------------------------------------------------------- duplicates


def test_is_contained_recognises_an_excerpt() -> None:
    excerpt = SPEECH * 4
    assert is_contained(excerpt, f"Some earlier words.  {excerpt}\nAnd much more after it.")


def test_is_contained_is_false_for_a_different_transcript() -> None:
    assert not is_contained(SPEECH * 4, "Nobody blew the flame out. " * 40)


def test_is_contained_ignores_whitespace_and_case() -> None:
    assert is_contained("The Tide came in.", "she said: the   tide came IN. Then it left.")


# ---------------------------------------------------------------- the run


@pytest.fixture
def knowledge_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "knowledge"
    directory.mkdir()
    make_docx(directory / "phil lane.docx", [HEADING, SPEECH * 30])
    return directory


def test_run_writes_a_session_and_moves_the_original(knowledge_dir: Path) -> None:
    report = prep_run(knowledge_dir)

    written = sorted((knowledge_dir / "sessions").glob("*.md"))
    assert len(written) == 1
    meta, body = parse_front_matter(written[0].read_text(encoding="utf-8"))
    assert meta["title"].startswith("Hereditary Chief Phil Lane")
    assert meta["date"] == "2025-07-10"
    assert meta["source"] == "docx-import"
    assert meta["original"] == "phil lane.docx"
    assert meta["imported"]
    assert "## Transcript" in body
    assert "Beloved relatives." in body
    assert HEADING not in body  # the heading became the title, not content

    assert not list(knowledge_dir.glob("*.docx"))
    assert (knowledge_dir / "raw" / "phil lane.docx").is_file()

    assert [file.action for file in report.files] == [ACTION_CONVERTED]
    assert report.files[0].output == f"sessions/{written[0].name}"
    assert (report.converted, report.skipped) == (1, 0)


def test_run_skips_a_transcript_contained_in_a_longer_one(knowledge_dir: Path) -> None:
    make_docx(knowledge_dir / "excerpt.docx", [HEADING, SPEECH * 3])

    report = prep_run(knowledge_dir)

    assert len(list((knowledge_dir / "sessions").glob("*.md"))) == 1
    duplicate = next(file for file in report.files if file.original == "excerpt.docx")
    assert duplicate.action == ACTION_SKIPPED_DUPLICATE
    assert duplicate.duplicate_of == "phil lane.docx"
    assert duplicate.output == ""
    assert (knowledge_dir / "raw" / "excerpt.docx").is_file()  # still consumed


def test_dry_run_writes_nothing(knowledge_dir: Path) -> None:
    report = prep_run(knowledge_dir, dry_run=True)

    assert not (knowledge_dir / "sessions").exists()
    assert not (knowledge_dir / "raw").exists()
    assert (knowledge_dir / "phil lane.docx").is_file()
    assert (report.converted, report.skipped) == (1, 0)


def test_run_only_looks_at_the_top_level(knowledge_dir: Path) -> None:
    nested = knowledge_dir / "raw"
    nested.mkdir()
    make_docx(nested / "already done.docx", ["Old news"])

    report = prep_run(knowledge_dir)

    assert [file.original for file in report.files] == ["phil lane.docx"]
    assert (nested / "already done.docx").is_file()


def test_run_on_an_empty_directory_is_a_no_op(tmp_path: Path) -> None:
    assert prep_run(tmp_path / "nowhere") == PrepReport()


# -------------------------------------------------------------- distillation

DISTILLED = "## Summary\n\nHe speaks.\n\n## Themes\n\nwater, fire\n\n## Key statements\n\n- Beloved"


class FakeResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self.payload


class FakeClient:
    """Records the one call ``distill`` makes and answers it."""

    def __init__(self, payload: dict[str, Any] | None = None, error: Exception | None = None):
        self.payload = payload or {"choices": [{"message": {"content": DISTILLED}}]}
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append({"url": url, **kwargs})
        if self.error:
            raise self.error
        return FakeResponse(self.payload)


def test_distill_posts_to_openrouter_and_returns_the_sections() -> None:
    client = FakeClient()
    assert distill("the words", "A title", client, api_key="key", model="a/model") == DISTILLED
    call = client.calls[0]
    assert call["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert call["headers"]["Authorization"] == "Bearer key"
    assert call["json"]["model"] == "a/model"
    assert call["json"]["max_tokens"] == 2000
    assert "the words" in call["json"]["messages"][0]["content"]


def test_distill_without_a_key_says_so_and_gives_up(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient()
    with caplog.at_level(logging.WARNING):
        assert distill("the words", "A title", client) is None
    assert "no OPENROUTER key, skipping distillation" in caplog.text
    assert client.calls == []


def test_distill_survives_a_failing_call(caplog: pytest.LogCaptureFixture) -> None:
    client = FakeClient(error=RuntimeError("no route"))
    with caplog.at_level(logging.WARNING):
        assert distill("the words", "A title", client, api_key="key", model="a/model") is None
    assert "distillation failed" in caplog.text


def test_run_inserts_the_distillation_before_the_transcript(knowledge_dir: Path) -> None:
    client = FakeClient()
    settings = Settings(openrouter_api_key="key", llm_model="a/model")

    report = prep_run(knowledge_dir, distill_enabled=True, settings=settings, client=client)

    document = next((knowledge_dir / "sessions").glob("*.md")).read_text(encoding="utf-8")
    assert document.index("## Summary") < document.index("## Transcript")
    assert "## Themes" in document
    assert report.files[0].distilled is True


def test_run_writes_the_transcript_when_distillation_fails(knowledge_dir: Path) -> None:
    client = FakeClient(error=RuntimeError("no route"))
    settings = Settings(openrouter_api_key="key", llm_model="a/model")

    report = prep_run(knowledge_dir, distill_enabled=True, settings=settings, client=client)

    document = next((knowledge_dir / "sessions").glob("*.md")).read_text(encoding="utf-8")
    assert "## Summary" not in document
    assert "Beloved relatives." in document
    assert report.files[0].distilled is False
