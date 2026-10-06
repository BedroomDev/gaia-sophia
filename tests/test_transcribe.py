"""gaia-transcribe: pieces, Scribe multipart, cache/resume, manifest, dry run.

No ffmpeg, no network: ``run`` is a fake and Scribe is an ``httpx.MockTransport``.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from gaia.config import Settings
from gaia.rag import transcribe as tr

KEY = "xi-test"


class FakeRun:
    """Stands in for ``subprocess.run``: ffprobe answers, ffmpeg writes bytes."""

    def __init__(self, duration: float = 600.0, fail_ffmpeg: bool = False) -> None:
        self.duration = duration
        self.fail_ffmpeg = fail_ffmpeg
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 0, f"{self.duration}\n", "")
        if self.fail_ffmpeg:
            return subprocess.CompletedProcess(cmd, 1, "", "boom: invalid data")
        Path(cmd[-1]).write_bytes(b"OggS-fake-opus")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    @property
    def ffmpeg_calls(self) -> list[list[str]]:
        return [c for c in self.calls if c[0] == "ffmpeg"]


def scribe_payload(*lines: tuple[str, str, float]) -> dict[str, Any]:
    words: list[dict[str, Any]] = []
    for speaker, text, start in lines:
        t = start
        for word in text.split():
            words.append(
                {"text": word, "type": "word", "start": t, "end": t + 0.4, "speaker_id": speaker}
            )
            words.append({"text": " ", "type": "spacing", "start": t + 0.4, "end": t + 0.5})
            t += 0.5
    return {"text": "", "language_code": "eng", "words": words}


DEFAULT_PAYLOAD = scribe_payload(
    ("speaker_0", "Welcome to the circle.", 1.0), ("speaker_1", "Thank you for having me.", 5.0)
)


def mock_client(
    seen: list[httpx.Request], statuses: list[int] | None = None, payload: dict | None = None
) -> httpx.AsyncClient:
    queue = list(statuses or [])

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status = queue.pop(0) if queue else 200
        if status != 200:
            return httpx.Response(status, text="busy")
        return httpx.Response(200, json=payload or DEFAULT_PAYLOAD)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle))


def make_settings(tmp_path: Path, **kwargs: Any) -> Settings:
    values: dict[str, Any] = {
        "data_dir": tmp_path / "data",
        "knowledge_dir": tmp_path / "knowledge",
        "elevenlabs_api_key": KEY,
        "openrouter_api_key": "",
    }
    values.update(kwargs)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def recording(tmp_path: Path, name: str = "circle_2025-07-10.mp4") -> Path:
    folder = tmp_path / "rec"
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(b"not really video")
    return path


def front_matter(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text.split("---")[1])


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tr, "RETRY_BACKOFF_S", 0.0)


# ------------------------------------------------------------------ helpers


def test_plan_pieces_short_recording_is_one_piece() -> None:
    assert tr.plan_pieces(600, 14400) == [(0.0, 600.0)]
    assert tr.plan_pieces(0, 14400) == [(0.0, 0.0)]


def test_plan_pieces_cuts_and_folds_short_tail() -> None:
    assert tr.plan_pieces(36000, 14400) == [(0.0, 14400.0), (14400.0, 14400.0), (28800.0, 7200.0)]
    assert tr.plan_pieces(14430, 14400) == [(0.0, 14430.0)]
    assert tr.plan_pieces(28830, 14400) == [(0.0, 14400.0), (14400.0, 14430.0)]


def test_probe_duration_parses_ffprobe() -> None:
    run = FakeRun(duration=123.45)
    assert tr.probe_duration("x.mp3", run=run) == pytest.approx(123.45)
    assert run.calls[0][0] == "ffprobe"
    assert run.calls[0][-1] == "x.mp3"


def test_probe_duration_failure_is_value_error() -> None:
    def failing(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "No such file")

    with pytest.raises(ValueError, match="ffprobe failed"):
        tr.probe_duration("x.mp3", run=failing)


def test_extract_audio_builds_opus_command(tmp_path: Path) -> None:
    run = FakeRun()
    dst = tmp_path / "out" / "piece.ogg"
    tr.extract_audio("in.mov", dst, start_s=14400, duration_s=600, run=run)
    cmd = run.calls[0]
    assert cmd[0] == "ffmpeg"
    for part in ("-vn", "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k"):
        assert part in cmd
    assert cmd[cmd.index("-ss") + 1] == "14400.000"
    assert cmd[cmd.index("-t") + 1] == "600.000"
    assert cmd.index("-ss") < cmd.index("-i")
    assert dst.exists()


def test_extract_audio_whole_file_has_no_seek(tmp_path: Path) -> None:
    run = FakeRun()
    tr.extract_audio("in.wav", tmp_path / "p.ogg", run=run)
    assert "-ss" not in run.calls[0] and "-t" not in run.calls[0]


def test_estimate_cost() -> None:
    assert tr.estimate_cost(3600, "scribe") == pytest.approx(0.22)
    assert tr.estimate_cost(300 * 3600, "scribe") == pytest.approx(66.0)
    assert tr.estimate_cost(3600, "whisper") == 0.0


def test_clean_keyterms_limits() -> None:
    terms = tr.clean_keyterms(["Gaia", "gaia", "", "x" * 50, " Phil  Lane "])
    assert terms == ["Gaia", "Phil Lane"]


def test_resolve_engine_auto() -> None:
    with_key = Settings(_env_file=None, elevenlabs_api_key=KEY)  # type: ignore[call-arg]
    without = Settings(_env_file=None, elevenlabs_api_key="")  # type: ignore[call-arg]
    assert tr.resolve_engine("auto", with_key) == "scribe"
    assert tr.resolve_engine(None, without) == "whisper"
    assert tr.resolve_engine("whisper", with_key) == "whisper"
    with pytest.raises(ValueError):
        tr.resolve_engine("vosk", with_key)


# ------------------------------------------------------------------ scribe


async def test_scribe_piece_sends_multipart(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        payload = await tr.scribe_piece(
            client,
            KEY,
            b"OPUSDATA",
            model="scribe_v2",
            diarize=True,
            num_speakers=40,
            language="de",
            tag_audio_events=False,
            keyterms=["Gaia Sophia", "UP Games"],
        )
    assert payload["words"]
    request = seen[0]
    assert str(request.url) == tr.SCRIBE_URL
    assert request.headers["xi-api-key"] == KEY
    body = request.content
    for needle in (
        b'name="model_id"\r\n\r\nscribe_v2',
        b'name="diarize"\r\n\r\ntrue',
        b'name="timestamps_granularity"\r\n\r\nword',
        b'name="tag_audio_events"\r\n\r\nfalse',
        b'name="num_speakers"\r\n\r\n32',
        b'name="language_code"\r\n\r\nde',
        b'name="keyterms"\r\n\r\nGaia Sophia',
        b'name="keyterms"\r\n\r\nUP Games',
        b"OPUSDATA",
    ):
        assert needle in body


async def test_scribe_piece_retries_on_429_and_5xx() -> None:
    seen: list[httpx.Request] = []
    async with mock_client(seen, statuses=[429, 503]) as client:
        payload = await tr.scribe_piece(
            client, KEY, b"x", model="scribe_v2", diarize=True, num_speakers=None,
            language=None, tag_audio_events=False, keyterms=None,
        )  # fmt: skip
    assert len(seen) == 3
    assert payload["words"]


async def test_scribe_piece_gives_up_after_two_retries() -> None:
    seen: list[httpx.Request] = []
    async with mock_client(seen, statuses=[500, 502, 503, 200]) as client:
        with pytest.raises(RuntimeError, match="gave up"):
            await tr.scribe_piece(
                client, KEY, b"x", model="scribe_v2", diarize=True, num_speakers=None,
                language=None, tag_audio_events=False, keyterms=None,
            )  # fmt: skip
    assert len(seen) == 3


async def test_scribe_piece_client_error_is_not_retried() -> None:
    seen: list[httpx.Request] = []
    async with mock_client(seen, statuses=[401]) as client:
        with pytest.raises(RuntimeError, match="401"):
            await tr.scribe_piece(
                client, KEY, b"x", model="scribe_v2", diarize=True, num_speakers=None,
                language=None, tag_audio_events=False, keyterms=None,
            )  # fmt: skip
    assert len(seen) == 1


# ------------------------------------------------------------------ files


async def test_single_piece_writes_session_with_named_speakers(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    run = FakeRun(duration=600)
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(
            path,
            settings,
            overrides={"event": "UP Games", "speakers": ["Anna", "Ben"], "num_speakers": 2},
            engine="scribe",
            client=client,
            run=run,
        )
    assert result.action == "transcribed", result.error
    assert result.pieces == 1 and len(seen) == 1
    assert b'name="num_speakers"\r\n\r\n2' in seen[0].content
    out = Path(result.output)
    assert out.parent == settings.knowledge_dir / "sessions" / "up-games"
    text = out.read_text(encoding="utf-8")
    assert "[00:00:01] **Anna:** Welcome to the circle." in text
    assert "[00:00:05] **Ben:** Thank you for having me." in text
    assert "## Part" not in text
    meta = front_matter(out)
    assert meta["title"] == "Circle"
    assert meta["date"] == "2025-07-10"
    assert meta["source"] == "transcribe:scribe"
    assert meta["duration_s"] == 600
    assert meta["language"] == "eng"
    assert meta["speakers"] == ["Anna", "Ben"]
    assert meta["kind"] == "session"
    assert meta["original"].endswith("circle_2025-07-10.mp4")
    assert "num_speakers" not in meta
    # the extracted audio is gone, the piece answer is cached
    piece_dir = settings.data_dir / "transcribe" / tr.cache_key(path)
    assert (piece_dir / "piece_000.json").is_file()
    assert not list(piece_dir.glob("*.ogg"))
    single = run.ffmpeg_calls[0]
    assert "-ss" not in single and "-t" not in single


async def test_multi_piece_has_part_headings_and_unmapped_speakers(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, transcribe_piece_minutes=5)
    path = recording(tmp_path)
    run = FakeRun(duration=750)  # 300 + 300 + 150 s
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(
            path,
            settings,
            overrides={"speakers": "Anna,Ben"},
            engine="scribe",
            client=client,
            run=run,
        )
    assert result.action == "transcribed", result.error
    assert result.pieces == 3 and len(seen) == 3
    text = Path(result.output).read_text(encoding="utf-8")
    assert "## Part 2 (00:05:00)" in text
    assert "## Part 3 (00:10:00)" in text
    assert "## Part 1" not in text
    assert "[00:05:01] **Speaker 1:** Welcome to the circle." in text
    assert "**Anna:**" not in text
    seeks = [c[c.index("-ss") + 1] if "-ss" in c else None for c in run.ffmpeg_calls]
    lengths = [c[c.index("-t") + 1] for c in run.ffmpeg_calls]
    assert seeks == [None, "300.000", "600.000"]
    assert lengths == ["300.000", "300.000", "150.000"]


async def test_resume_uses_cached_pieces(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, transcribe_piece_minutes=5)
    path = recording(tmp_path)
    run = FakeRun(duration=750)
    # first run: piece 2 fails for good, piece 1 is cached
    seen: list[httpx.Request] = []
    async with mock_client(seen, statuses=[200, 500, 500, 500]) as client:
        first = await tr.transcribe_file(path, settings, engine="scribe", client=client, run=run)
    assert first.action == "failed"
    assert "gave up" in first.error
    piece_dir = settings.data_dir / "transcribe" / tr.cache_key(path)
    assert sorted(p.name for p in piece_dir.glob("piece_*.json")) == ["piece_000.json"]
    assert not list((settings.knowledge_dir).rglob("*.md"))

    seen2: list[httpx.Request] = []
    async with mock_client(seen2) as client:
        second = await tr.transcribe_file(path, settings, engine="scribe", client=client, run=run)
    assert second.action == "transcribed"
    assert len(seen2) == 2  # only pieces 2 and 3
    assert second.cached_pieces == 1


async def test_manifest_skips_written_session(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    run = FakeRun(duration=600)
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        first = await tr.transcribe_file(path, settings, engine="scribe", client=client, run=run)
        second = await tr.transcribe_file(path, settings, engine="scribe", client=client, run=run)
    assert first.action == "transcribed"
    assert second.action == "skipped"
    assert second.output == first.output
    assert len(seen) == 1
    manifest = json.loads((settings.data_dir / "transcribe" / "manifest.json").read_text())
    assert manifest[tr.cache_key(path)]["output"].startswith("sessions/")

    # output deleted → rebuilt from the piece cache, without a new upload
    Path(first.output).unlink()
    async with mock_client(seen) as client:
        third = await tr.transcribe_file(path, settings, engine="scribe", client=client, run=run)
    assert third.action == "transcribed"
    assert len(seen) == 1


async def test_dry_run_estimates_cost_without_upload(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    run = FakeRun(duration=7200)
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(path, settings, client=client, run=run, dry_run=True)
    assert result.action == "dry-run"
    assert result.engine == "scribe"
    assert result.cost_usd == pytest.approx(0.44)
    assert result.duration_s == 7200
    assert not seen
    assert not run.ffmpeg_calls
    assert not settings.knowledge_dir.exists()


async def test_ffmpeg_failure_is_reported(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(
            path, settings, engine="scribe", client=client, run=FakeRun(fail_ffmpeg=True)
        )
    assert result.action == "failed"
    assert "ffmpeg failed" in result.error
    assert not seen


async def test_scribe_without_key_fails_clearly(tmp_path: Path) -> None:
    settings = make_settings(tmp_path, elevenlabs_api_key="")
    result = await tr.transcribe_file(recording(tmp_path), settings, engine="scribe", run=FakeRun())
    assert result.action == "failed"
    assert "ELEVENLABS_API_KEY" in result.error


async def test_auto_without_key_uses_whisper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = make_settings(tmp_path, elevenlabs_api_key="")
    calls: list[tuple[str, str, str | None]] = []

    async def fake_whisper(audio: Any, model_name: str, language: str | None) -> dict[str, Any]:
        calls.append((Path(audio).name, model_name, language))
        return {
            "language_code": "de",
            "segments": [
                {"start": 2.0, "end": 3.0, "text": "Hallo zusammen."},
                {"start": 3.2, "end": 4.0, "text": "Schön, dass ihr da seid."},
            ],
        }

    monkeypatch.setattr(tr, "whisper_piece", fake_whisper)
    result = await tr.transcribe_file(recording(tmp_path), settings, engine="auto", run=FakeRun())
    assert result.action == "transcribed", result.error
    assert result.engine == "whisper" and result.cost_usd == 0.0
    assert calls == [("piece_000.ogg", "small", None)]
    out = Path(result.output)
    assert "[00:00:02] Hallo zusammen. Schön, dass ihr da seid." in out.read_text(encoding="utf-8")
    meta = front_matter(out)
    assert meta["source"] == "transcribe:whisper"
    assert meta["language"] == "de"


async def test_whisper_missing_package_message(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "faster_whisper":
            raise ImportError("nope")
        return real_import(name, *args, **kwargs)

    tr._whisper_model.cache_clear()
    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(RuntimeError, match="faster-whisper is not installed"):
        await tr.whisper_piece("a.ogg", "small", None)
    tr._whisper_model.cache_clear()


async def test_meta_yaml_defaults_and_inbox_event(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    folder = settings.knowledge_dir / "inbox" / "Cork Gathering"
    folder.mkdir(parents=True)
    (folder / "_meta.yaml").write_text(
        "location: Cork\nlanguage: en\nkeyterms: [Phil Lane]\ntags: [circle]\n", encoding="utf-8"
    )
    path = folder / "evening.m4a"
    path.write_bytes(b"audio")
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(
            path,
            settings,
            overrides={"date": "2024-05-01"},
            engine="scribe",
            client=client,
            run=FakeRun(),
        )
    assert result.action == "transcribed", result.error
    assert b'name="keyterms"\r\n\r\nPhil Lane' in seen[0].content
    assert b'name="language_code"\r\n\r\nen' in seen[0].content
    out = Path(result.output)
    assert out.parent.name == "cork-gathering"
    meta = front_matter(out)
    assert meta["event"] == "Cork Gathering"
    assert meta["location"] == "Cork"
    assert meta["date"] == "2024-05-01"
    assert meta["tags"] == ["circle"]
    assert meta["language"] == "en"
    assert "keyterms" not in meta


async def test_distill_flag_adds_summary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path, openrouter_api_key="or-test")
    captured: dict[str, Any] = {}

    def fake_distill(text: str, title: str, client: Any, **kwargs: Any) -> str:
        captured.update(kwargs, title=title, text=text)
        return "## Summary\n\nA warm welcome."

    import gaia.rag.distill as distill_mod

    monkeypatch.setattr(distill_mod, "distill_long", fake_distill)
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(
            recording(tmp_path),
            settings,
            engine="scribe",
            client=client,
            run=FakeRun(),
            distill=True,
        )
    assert result.distilled
    text = Path(result.output).read_text(encoding="utf-8")
    assert text.index("## Summary") < text.index("## Transcript")
    assert captured["api_key"] == "or-test"
    assert "Welcome to the circle." in captured["text"]


# ------------------------------------------------------------------ CLI


def test_collect_media(tmp_path: Path) -> None:
    root = tmp_path / "in"
    (root / "sub").mkdir(parents=True)
    (root / ".hidden").mkdir()
    for name in ("a.mp3", "notes.txt", "sub/b.MOV", ".hidden/c.wav", ".d.wav"):
        (root / name).write_bytes(b"x")
    flat = [f.name for f, _ in tr.collect_media([root])]
    deep = [f.name for f, _ in tr.collect_media([root], recursive=True)]
    assert flat == ["a.mp3"]
    assert sorted(deep) == ["a.mp3", "b.MOV"]
    assert tr.collect_media([root / "a.mp3"]) == [(root / "a.mp3", None)]


def test_cli_dry_run_prints_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(tmp_path)
    folder = tmp_path / "rec"
    folder.mkdir()
    (folder / "one.wav").write_bytes(b"x")
    (folder / "two.mp4").write_bytes(b"x")
    run = FakeRun(duration=1800)
    monkeypatch.setattr(tr, "get_settings", lambda: settings)
    monkeypatch.setattr(tr.subprocess, "run", run)
    assert tr.main([str(folder), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert sum(line.startswith("dry-run") for line in out.splitlines()) == 2
    assert "~$0.11" in out
    assert "total: 2 dry-run; 01:00:00 of audio, ~$0.22" in out
    assert not run.ffmpeg_calls


# ------------------------------------------------------------------ cache key


def test_cache_key_ignores_path_and_mtime(tmp_path: Path) -> None:
    import os

    a = tmp_path / "a" / "talk.mp3"
    b = tmp_path / "b" / "copy.mp3"
    for p in (a, b):
        p.parent.mkdir()
        p.write_bytes(b"same content" * 100)
    os.utime(b, (1_000_000, 1_000_000))
    assert tr.cache_key(a) == tr.cache_key(b)
    c = tmp_path / "c.mp3"
    c.write_bytes(b"other contnt" * 100)  # same size, other bytes
    assert c.stat().st_size == a.stat().st_size
    assert tr.cache_key(c) != tr.cache_key(a)


def test_cache_key_large_file_uses_head_and_tail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tr, "KEY_EDGE_BYTES", 4)
    a = tmp_path / "a.wav"
    b = tmp_path / "b.wav"
    c = tmp_path / "c.wav"
    a.write_bytes(b"HEAD" + b"x" * 20 + b"TAIL")
    b.write_bytes(b"HEAD" + b"y" * 20 + b"TAIL")  # middle differs: not hashed
    c.write_bytes(b"HEAD" + b"x" * 20 + b"TALL")
    assert tr.cache_key(a) == tr.cache_key(b)
    assert tr.cache_key(a) != tr.cache_key(c)


async def test_moved_copy_is_not_uploaded_again(tmp_path: Path) -> None:
    import os
    import shutil

    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        first = await tr.transcribe_file(
            path, settings, engine="scribe", client=client, run=FakeRun()
        )
        moved = tmp_path / "elsewhere" / "renamed.mp4"
        moved.parent.mkdir()
        shutil.copy(path, moved)
        os.utime(moved, (2_000_000, 2_000_000))
        second = await tr.transcribe_file(
            moved, settings, engine="scribe", client=client, run=FakeRun()
        )
    assert first.action == "transcribed"
    assert second.action == "skipped"
    assert len(seen) == 1


async def test_legacy_key_cache_is_reused(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    cache_root = settings.data_dir / "transcribe"
    legacy_dir = cache_root / tr.legacy_cache_key(path)
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "piece_000.json").write_text(json.dumps(DEFAULT_PAYLOAD), encoding="utf-8")
    seen: list[httpx.Request] = []
    async with mock_client(seen) as client:
        result = await tr.transcribe_file(
            path, settings, engine="scribe", client=client, run=FakeRun()
        )
    assert result.action == "transcribed", result.error
    assert not seen
    assert result.cached_pieces == 1
    manifest = json.loads((cache_root / "manifest.json").read_text())
    assert tr.legacy_cache_key(path) in manifest
    assert tr.resolve_cache_key(path, cache_root, manifest) == tr.legacy_cache_key(path)


def test_legacy_manifest_entry_is_found(tmp_path: Path) -> None:
    path = recording(tmp_path)
    cache_root = tmp_path / "data" / "transcribe"
    legacy = tr.legacy_cache_key(path)
    assert tr.resolve_cache_key(path, cache_root, {legacy: {"output": "x.md"}}) == legacy
    assert tr.resolve_cache_key(path, cache_root, {}) == tr.cache_key(path)


def test_cli_missing_keyterms_file_is_clean_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = make_settings(tmp_path)
    path = recording(tmp_path)
    run = FakeRun()
    monkeypatch.setattr(tr, "get_settings", lambda: settings)
    monkeypatch.setattr(tr.subprocess, "run", run)
    code = tr.main([str(path), "--keyterms", str(tmp_path / "missing.txt"), "--dry-run"])
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ")
    assert "missing.txt" in err
    assert not run.calls
