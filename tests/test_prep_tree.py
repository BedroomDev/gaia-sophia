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
    ACTION_REDISTILLED,
    ACTION_SKIPPED_DUPLICATE,
    ACTION_SKIPPED_IMPORTED,
    distill_missing,
    format_report,
    main,
    prep_tree,
    redistill,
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


# ------------------------------------------------------------ content duplicates

TALK_SRT = (
    "1\n00:00:01,000 --> 00:00:04,000\nAnna: The river remembers every village it passed.\n\n"
    "2\n00:00:05,000 --> 00:00:08,000\nAnna: We walked along it for three days in the rain.\n"
)
TALK_TXT = (
    "The river remembers every village it passed, we walked along it for three days in the rain."
)


def _sessions(knowledge: Path) -> list[Path]:
    return (
        sorted((knowledge / "sessions").rglob("*.md")) if (knowledge / "sessions").exists() else []
    )


def test_same_talk_as_srt_and_txt_is_imported_once(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    event = tmp_path / "in" / "River Walk"
    event.mkdir(parents=True)
    (event / "talk.srt").write_text(TALK_SRT, encoding="utf-8")
    (event / "talk.txt").write_text(TALK_TXT, encoding="utf-8")
    report = prep_tree([tmp_path / "in"], knowledge, settings=settings)
    actions = {f.original: f.action for f in report.files}
    assert actions == {"talk.srt": ACTION_CONVERTED, "talk.txt": ACTION_SKIPPED_DUPLICATE}
    srt = next(f for f in report.files if f.original == "talk.srt")
    txt = next(f for f in report.files if f.original == "talk.txt")
    assert txt.duplicate_of == srt.output
    assert txt.output == ""
    assert [p.relative_to(knowledge).as_posix() for p in _sessions(knowledge)] == [srt.output]
    manifest = json.loads((settings.data_dir / "prep_manifest.json").read_text())
    assert sorted(manifest.values()) == [srt.output, srt.output]
    assert (knowledge / "raw" / "in" / "River Walk" / "talk.txt").exists()
    assert report.skipped == 1
    assert "(in sessions/river-walk/" in "\n".join(format_report(report))


def test_duplicate_of_an_existing_session_writes_nothing(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    existing = knowledge / "sessions" / "river-walk" / "the-talk.md"
    existing.parent.mkdir(parents=True)
    original = (
        "---\ntitle: The Talk\nevent: River Walk\n---\n\n# The Talk\n\n## Summary\nx\n\n"
        "## Transcript\n\n[00:00:01] **Anna:** The river remembers every village it passed.\n\n"
        "[00:00:05] **Anna:** We walked along it for three days in the rain.\n"
    )
    existing.write_bytes(original.encode("utf-8"))
    event = tmp_path / "in" / "River Walk"
    event.mkdir(parents=True)
    (event / "clean.txt").write_text(TALK_TXT, encoding="utf-8")

    report = prep_tree([tmp_path / "in"], knowledge, settings=settings)
    assert [f.action for f in report.files] == [ACTION_SKIPPED_DUPLICATE]
    assert report.files[0].duplicate_of == "sessions/river-walk/the-talk.md"
    assert _sessions(knowledge) == [existing]
    assert existing.read_bytes() == original.encode("utf-8")
    assert (knowledge / "raw" / "in" / "River Walk" / "clean.txt").exists()

    # the manifest remembers it: the same file again counts as already imported
    event.mkdir(parents=True, exist_ok=True)
    (event / "clean.txt").write_text(TALK_TXT, encoding="utf-8")
    again = prep_tree([tmp_path / "in"], knowledge, settings=settings)
    assert [f.action for f in again.files] == [ACTION_SKIPPED_IMPORTED]
    assert again.files[0].output == "sessions/river-walk/the-talk.md"


def test_same_text_in_another_event_is_not_a_duplicate(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    # same words, different bytes (so the sha256 manifest does not decide it)
    for name, tail in (("River Walk", ""), ("Other Event", "\n")):
        event = tmp_path / "in" / name
        event.mkdir(parents=True)
        (event / "talk.txt").write_text(TALK_TXT + tail, encoding="utf-8")
    report = prep_tree([tmp_path / "in"], knowledge, settings=settings, move=False)
    assert [f.action for f in report.files] == [ACTION_CONVERTED, ACTION_CONVERTED]
    assert len(_sessions(knowledge)) == 2


def test_longer_transcript_containing_an_existing_one_is_imported(
    tmp_path: Path, knowledge: Path, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    event = tmp_path / "in" / "River Walk"
    event.mkdir(parents=True)
    (event / "a-short.txt").write_text(TALK_TXT, encoding="utf-8")
    (event / "b-long.txt").write_text(
        "Before that we gathered at dawn. " + TALK_TXT + " Afterwards we sang together.",
        encoding="utf-8",
    )
    with caplog.at_level("WARNING", logger="gaia.rag.prep"):
        report = prep_tree([tmp_path / "in"], knowledge, settings=settings, move=False)
    assert [f.action for f in report.files] == [ACTION_CONVERTED, ACTION_CONVERTED]
    assert len(_sessions(knowledge)) == 2
    assert "importing it anyway" in caplog.text


def test_dry_run_detects_duplicates_within_the_run(
    tmp_path: Path, knowledge: Path, settings: Settings
) -> None:
    event = tmp_path / "in" / "River Walk"
    event.mkdir(parents=True)
    (event / "talk.srt").write_text(TALK_SRT, encoding="utf-8")
    (event / "talk.txt").write_text(TALK_TXT, encoding="utf-8")
    report = prep_tree([tmp_path / "in"], knowledge, settings=settings, dry_run=True)
    assert [f.action for f in report.files] == [ACTION_CONVERTED, ACTION_SKIPPED_DUPLICATE]
    assert report.files[1].duplicate_of == report.files[0].output
    assert not (knowledge / "sessions").exists()
    assert not (settings.data_dir / "prep_manifest.json").exists()
    assert (event / "talk.txt").exists()


def test_distill_calls_pass_the_cache_dir(
    tree: Path, knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Any] = []

    def fake(text: str, title: str, client: Any, **kwargs: Any) -> str:
        seen.append(kwargs.get("cache_dir"))
        return SUMMARY

    monkeypatch.setattr("gaia.rag.prep.distill_long", fake)
    prep_tree([tree], knowledge, settings=settings, distill_enabled=True, client=object())
    todo = knowledge / "sessions" / "e" / "todo.md"
    todo.parent.mkdir(parents=True)
    todo.write_text("---\ntitle: Todo\n---\n\n# Todo\n\n## Transcript\n\nHello.\n")
    distill_missing(knowledge, settings=settings, client=object())
    redistill(knowledge, "sessions/e/", settings=settings, client=object())
    assert len(seen) == 5
    assert all(Path(item) == settings.data_dir / "distill" for item in seen)


# ------------------------------------------------------------------ redistill

NEW_DISTILLATE = (
    "## Summary\nA river walk.\n\n## Themes\nwater\n\n## Key statements\n"
    '- "The river remembers."\n\n## People\nAnna\n\n## Places\nCork'
)
FRONT = "---\ntitle: The Talk\nevent: River Walk\nspeakers:\n- Anna\n---\n"
TRANSCRIPT = (
    "## Transcript\n\n[00:00:01] **Anna:** The river remembers.  \n\n"
    "[00:00:05] **Anna:** We walked.\n\n\n"
)
OLD = FRONT + "\n# The Talk\n\n" + SUMMARY + "\n\n" + TRANSCRIPT


def _write_session(knowledge: Path, relative: str, text: str = OLD) -> Path:
    path = knowledge / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode("utf-8"))
    return path


def _fake_distill(calls: list[dict[str, Any]], answer: str | None = NEW_DISTILLATE) -> Any:
    def fake(text: str, title: str, client: Any, **kwargs: Any) -> str | None:
        calls.append({"text": text, "title": title, **kwargs})
        return answer

    return fake


def test_redistill_replaces_the_old_distillate_only(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_session(knowledge, "sessions/river-walk/the-talk.md")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("gaia.rag.prep.distill_long", _fake_distill(calls))
    report = redistill(knowledge, settings=settings, client=object())

    assert [f.action for f in report.files] == [ACTION_REDISTILLED]
    assert report.redistilled == 1
    assert report.files[0].distilled is True
    assert calls[0]["title"] == "The Talk"
    assert calls[0]["text"].startswith("[00:00:01] **Anna:** The river remembers.")
    text = path.read_bytes().decode("utf-8")
    assert text == FRONT + "\n# The Talk\n\n" + NEW_DISTILLATE + "\n\n" + TRANSCRIPT
    assert text.startswith(FRONT + "\n# The Talk\n")
    assert text.endswith(TRANSCRIPT)
    assert "## People and places" not in text
    assert not list(path.parent.glob(".*.tmp"))
    assert "1 redistilled" in format_report(report)[-1]


def test_redistill_dry_run_writes_nothing_and_calls_no_model(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write_session(knowledge, "sessions/river-walk/the-talk.md")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("gaia.rag.prep.distill_long", _fake_distill(calls))
    report = redistill(knowledge, dry_run=True, settings=settings)
    assert [f.action for f in report.files] == [ACTION_REDISTILLED]
    assert report.files[0].title == "The Talk"
    assert calls == []
    assert path.read_bytes() == OLD.encode("utf-8")


def test_redistill_prefix_filters(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    keep = _write_session(knowledge, "sessions/other/x.md")
    _write_session(knowledge, "sessions/river-walk/a.md")
    _write_session(knowledge, "sessions/river-walk/b.md")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("gaia.rag.prep.distill_long", _fake_distill(calls))
    report = redistill(knowledge, "sessions/river-walk/", settings=settings, client=object())
    assert [f.original for f in report.files] == [
        "sessions/river-walk/a.md",
        "sessions/river-walk/b.md",
    ]
    assert keep.read_bytes() == OLD.encode("utf-8")


def test_redistill_failures_leave_the_file_untouched(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    no_transcript = _write_session(
        knowledge, "sessions/e/a.md", FRONT + "\n# The Talk\n\n" + SUMMARY + "\n"
    )
    no_answer = _write_session(knowledge, "sessions/e/b.md")
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr("gaia.rag.prep.distill_long", _fake_distill(calls, answer=None))
    report = redistill(knowledge, settings=settings, client=object())
    assert [(f.action, f.error) for f in report.files] == [
        (ACTION_FAILED, "no '## Transcript' line"),
        (ACTION_FAILED, "no distillation"),
    ]
    assert len(calls) == 1
    assert no_transcript.read_bytes() == (FRONT + "\n# The Talk\n\n" + SUMMARY + "\n").encode()
    assert no_answer.read_bytes() == OLD.encode("utf-8")


def test_cli_redistill_skips_the_standard_import(
    knowledge: Path, settings: Settings, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    inbox = knowledge / "inbox" / "Event"
    inbox.mkdir(parents=True)
    (inbox / "a.txt").write_text("Words in a file.", encoding="utf-8")
    path = _write_session(knowledge, "sessions/river-walk/the-talk.md")
    seen: list[tuple[str, bool]] = []

    def fake_redistill(knowledge_dir: Any, prefix: str = "", **kwargs: Any) -> Any:
        seen.append((prefix, kwargs["dry_run"]))
        return redistill(knowledge_dir, prefix, **kwargs)

    monkeypatch.setattr("gaia.rag.prep.get_settings", lambda: settings)
    monkeypatch.setattr("gaia.rag.prep.redistill", fake_redistill)
    assert main(["--knowledge-dir", str(knowledge), "--redistill", "--dry-run"]) == 0
    assert main(["--knowledge-dir", str(knowledge), "--redistill", "sessions/none/"]) == 0
    assert seen == [("", True), ("sessions/none/", False)]
    out = capsys.readouterr().out
    assert "redistilled" in out
    assert (inbox / "a.txt").exists()
    assert not (knowledge / "sessions" / "event").exists()
    assert path.read_bytes() == OLD.encode("utf-8")
