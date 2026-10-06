"""gaia-prep on folder trees: all formats, metadata layers, idempotence, distillation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from gaia.config import Settings
from gaia.rag.chunker import parse_front_matter
from gaia.rag.prep import (
    ACTION_CONVERTED,
    ACTION_FAILED,
    ACTION_SKIPPED_IMPORTED,
    distill_missing,
    main,
    prep_tree,
)
from tests.test_prep import make_docx

SRT = (
    "1\n00:00:01,000 --> 00:00:03,000\nAnna: Hello there.\n\n"
    "2\n00:00:04,000 --> 00:00:06,000\nWelcome all.\n"
)
SUMMARY = (
    "## Summary\nA gathering.\n\n## Themes\nwater\n\n## Key statements\n"
    '- "Hello there."\n\n## People and places\nAnna'
)


@pytest.fixture
def knowledge(tmp_path: Path) -> Path:
    directory = tmp_path / "knowledge"
    directory.mkdir()
    return directory


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(data_dir=tmp_path / "data", openrouter_api_key="k", _env_file=None)


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    root = tmp_path / "inbox"
    event = root / "Cork Gathering"
    event.mkdir(parents=True)
    (event / "_meta.yaml").write_text("location: Cork\nlanguage: en\n", encoding="utf-8")
    (event / "talk.srt").write_text(SRT, encoding="utf-8")
    (event / "notes.txt").write_text("Plain words about the fire.\n\nMore words.", encoding="utf-8")
    (event / ".hidden.txt").write_text("nope", encoding="utf-8")
    (event / "~$lock.docx").write_text("nope", encoding="utf-8")
    (event / "image.png").write_bytes(b"\x89PNG")
    make_docx(event / "blob.docx", ["Opening Circle", "Spoken words here. " * 5])
    return root


def read(path: Path) -> tuple[dict[str, Any], str]:
    return parse_front_matter(path.read_text(encoding="utf-8"))


def test_tree_imports_all_formats_with_folder_meta(
    tree: Path, knowledge: Path, settings: Settings
) -> None:
    report = prep_tree([tree], knowledge, settings=settings, move=False)
    assert sorted(f.original for f in report.files) == ["blob.docx", "notes.txt", "talk.srt"]
    assert all(f.action == ACTION_CONVERTED for f in report.files)
    srt = next(f for f in report.files if f.original == "talk.srt")
    meta, body = read(knowledge / srt.output)
    assert srt.output.startswith("sessions/cork-gathering/")
    assert meta["event"] == "Cork Gathering"
    assert meta["location"] == "Cork"
    assert meta["source"] == "srt-import"
    assert "[00:00:01] **Anna:**" in body
    docx = next(f for f in report.files if f.original == "blob.docx")
    assert docx.title == "Opening Circle"
    assert not any(f.original.startswith((".", "~$")) for f in report.files)


def test_cli_overrides_beat_file_and_folder(
    tree: Path, knowledge: Path, settings: Settings
) -> None:
    report = prep_tree(
        [tree],
        knowledge,
        defaults={"event": "Override", "speakers": "A,B", "date": "2025-07-10"},
        settings=settings,
        move=False,
    )
    meta, _ = read(knowledge / report.files[0].output)
    assert meta["event"] == "Override"
    assert meta["speakers"] == ["A", "B"]
    assert str(meta["date"]) == "2025-07-10"
    assert meta["location"] == "Cork"


def test_idempotent_and_moves_originals(tree: Path, knowledge: Path, settings: Settings) -> None:
    first = prep_tree([tree], knowledge, settings=settings)
    assert first.converted == 3
    assert (knowledge / "raw" / tree.name / "Cork Gathering" / "talk.srt").exists()
    assert not (tree / "Cork Gathering" / "talk.srt").exists()
    manifest = json.loads((settings.data_dir / "prep_manifest.json").read_text())
    assert len(manifest) == 3

    # same content again (a copy) is recognised by hash, no second session
    again = tree / "Cork Gathering"
    (again / "talk-copy.srt").write_text(SRT, encoding="utf-8")
    second = prep_tree([tree], knowledge, settings=settings)
    assert [f.action for f in second.files] == [ACTION_SKIPPED_IMPORTED]
    assert len(list((knowledge / "sessions").rglob("*.md"))) == 3


def test_failed_file_does_not_stop_the_run(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    root = tmp_path / "in"
    root.mkdir()
    (root / "bad.json").write_text("{not json", encoding="utf-8")
    (root / "good.txt").write_text("Some spoken words.", encoding="utf-8")
    report = prep_tree([root], knowledge, settings=settings, move=False)
    actions = {f.original: f.action for f in report.files}
    assert actions == {"bad.json": ACTION_FAILED, "good.txt": ACTION_CONVERTED}
    assert report.failed == 1


def test_dry_run_writes_nothing(tree: Path, knowledge: Path, settings: Settings) -> None:
    report = prep_tree([tree], knowledge, settings=settings, dry_run=True)
    assert report.converted == 3
    assert not (knowledge / "sessions").exists()
    assert not (settings.data_dir / "prep_manifest.json").exists()
    assert (tree / "Cork Gathering" / "talk.srt").exists()


def test_distill_uses_distill_long(
    tree: Path, knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def fake(text: str, title: str, client: Any, **kwargs: Any) -> str:
        calls.append({"title": title, **kwargs})
        return SUMMARY

    monkeypatch.setattr("gaia.rag.prep.distill_long", fake)
    report = prep_tree([tree], knowledge, settings=settings, distill_enabled=True, client=object())
    assert len(calls) == 3
    assert calls[0]["model"] == settings.llm_model
    assert all(f.distilled for f in report.files)
    assert "## Summary" in (knowledge / report.files[0].output).read_text(encoding="utf-8")


def test_distill_missing_inserts_after_title(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = knowledge / "sessions" / "e" / "done.md"
    todo = knowledge / "sessions" / "e" / "todo.md"
    done.parent.mkdir(parents=True)
    done.write_text("---\ntitle: Done\n---\n\n# Done\n\n## Summary\nx\n\n## Transcript\n\nHi.\n")
    todo.write_text("---\ntitle: Todo\n---\n\n# Todo\n\n## Transcript\n\nHello world.\n")
    monkeypatch.setattr("gaia.rag.prep.distill_long", lambda *a, **k: SUMMARY)
    report = distill_missing(knowledge, settings=settings, client=object())
    assert [f.original for f in report.files] == ["sessions/e/todo.md"]
    text = todo.read_text(encoding="utf-8")
    assert text.index("# Todo") < text.index("## Summary") < text.index("## Transcript")
    assert text.startswith("---\ntitle: Todo\n---")


def test_cli_without_paths_reads_inbox(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    inbox = knowledge / "inbox" / "Event"
    inbox.mkdir(parents=True)
    (inbox / "a.txt").write_text("Words in a file.", encoding="utf-8")
    monkeypatch.setattr("gaia.rag.prep.get_settings", lambda: settings)
    assert main(["--knowledge-dir", str(knowledge)]) == 0
    assert "converted" in capsys.readouterr().out
    assert (knowledge / "raw" / "inbox" / "Event" / "a.txt").exists()
    assert list((knowledge / "sessions" / "event").glob("*.md"))


VTT = (
    "WEBVTT\n\n00:00:01.000 --> 00:00:03.000\n<v Anna>Bioregional maps show watersheds.\n\n"
    "00:00:04.000 --> 00:00:06.000\n<v Ben>Indeed they do.\n\n"
    "00:00:07.000 --> 00:00:09.000\n<v Anna>Thank you.\n"
)


def _scribe(names: list[str]) -> str:
    words = [
        {"text": "Hello", "type": "word", "start": 0.0, "end": 0.5, "speaker_id": names[0]},
        {"text": "there", "type": "word", "start": 0.6, "end": 1.0, "speaker_id": names[0]},
        {"text": "Welcome", "type": "word", "start": 1.2, "end": 1.6, "speaker_id": names[1]},
    ]
    return json.dumps({"words": words})


def test_structured_import_uses_file_stem_and_fills_speakers(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    root = tmp_path / "in"
    root.mkdir()
    (root / "panel_talk.vtt").write_text(VTT, encoding="utf-8")
    report = prep_tree([root], knowledge, settings=settings, move=False)
    meta, _ = read(knowledge / report.files[0].output)
    assert meta["title"] == "panel talk"
    assert meta["speakers"] == ["Anna", "Ben"]


def test_json_generic_speakers_are_not_listed(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    root = tmp_path / "in"
    root.mkdir()
    (root / "scribe.json").write_text(_scribe(["speaker_0", "speaker_1"]), encoding="utf-8")
    report = prep_tree([root], knowledge, settings=settings, move=False)
    meta, _ = read(knowledge / report.files[0].output)
    assert meta["title"] == "scribe"
    assert "speakers" not in meta


def test_cli_speakers_beat_turn_speakers(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    root = tmp_path / "in"
    root.mkdir()
    (root / "panel.vtt").write_text(VTT, encoding="utf-8")
    report = prep_tree(
        [root], knowledge, defaults={"speakers": "Zed"}, settings=settings, move=False
    )
    meta, _ = read(knowledge / report.files[0].output)
    assert meta["speakers"] == ["Zed"]
