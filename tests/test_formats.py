"""Tests for the transcript format parsers."""

from __future__ import annotations

import json
import zipfile

import pytest

from gaia.rag.formats import (
    SUPPORTED,
    Turn,
    merge_turns,
    parse_file,
    parse_json,
    parse_scribe,
    parse_srt,
    parse_text,
    parse_vtt,
)

SRT = """1
00:00:01,000 --> 00:00:03,500
<i>Mira:</i> Welcome to the water.

2
00:00:04,000 --> 00:00:06,000
Jonas: And to the fire.
"""

VTT = """WEBVTT

NOTE a comment

00:00:01.000 --> 00:00:03.000
<v Mira>Hello there</v>

00:00:03.000 --> 00:00:05.000
<v Mira>Hello there
and welcome</v>

00:00:05.500 --> 00:00:07.000
<v Jonas>Thanks</v>
"""


def test_srt_speakers_tags_and_times():
    turns = parse_srt(SRT)
    assert turns == [
        Turn("Welcome to the water.", "Mira", 1.0),
        Turn("And to the fire.", "Jonas", 4.0),
    ]


def test_vtt_voice_and_rolling_duplicates():
    turns = parse_vtt(VTT)
    assert [t.text for t in turns] == ["Hello there", "and welcome", "Thanks"]
    assert [t.speaker for t in turns] == ["Mira", "Mira", "Jonas"]
    merged = merge_turns(turns)
    assert merged[0].text == "Hello there and welcome"
    assert len(merged) == 2


def test_parse_text_front_matter_and_speakers():
    text = (
        "---\ntitle: Night Talk\nevent: Dome\n---\n\n"
        "[00:01:05] **Mira:** First line\ncontinued here\n\n"
        "Jonas: Second line\n\nA loose paragraph.\n"
    )
    parsed = parse_text(text)
    assert parsed.title == "Night Talk"
    assert parsed.meta["event"] == "Dome"
    assert parsed.turns == [
        Turn("First line continued here", "Mira", 65.0),
        Turn("Second line", "Jonas", None),
        Turn("A loose paragraph."),
    ]


def test_parse_text_plain_paragraphs_and_heading_title():
    parsed = parse_text("# My Title\n\nOne.\n\nTwo.\n")
    assert parsed.title == "My Title"
    assert [t.text for t in parsed.turns] == ["One.", "Two."]
    assert all(t.speaker is None for t in parsed.turns)


def test_scribe_grouping_names_and_events():
    words = [
        {"text": "Hello", "type": "word", "start": 0.0, "end": 0.4, "speaker_id": "speaker_0"},
        {"text": " ", "type": "spacing", "start": 0.4, "end": 0.5, "speaker_id": "speaker_0"},
        {"text": "(laughter)", "type": "audio_event", "start": 0.5, "end": 1.0},
        {"text": "friends", "type": "word", "start": 1.0, "end": 1.4, "speaker_id": "speaker_0"},
        {"text": "Yes", "type": "word", "start": 2.0, "end": 2.3, "speaker_id": "speaker_1"},
    ]
    turns = parse_scribe({"words": words}, offset_s=100.0)
    assert turns == [
        Turn("Hello (laughter) friends", "Speaker 1", 100.0),
        Turn("Yes", "Speaker 2", 102.0),
    ]
    named = parse_scribe({"words": words}, speaker_names={"speaker_1": "Jonas"})
    assert named[1].speaker == "Jonas"


def test_scribe_splits_on_long_pause_after_80_words():
    words = [
        {
            "text": f"w{i}",
            "type": "word",
            "start": i * 0.3,
            "end": i * 0.3 + 0.2,
            "speaker_id": "speaker_0",
        }
        for i in range(80)
    ]
    words.append(
        {"text": "late", "type": "word", "start": 40.0, "end": 40.2, "speaker_id": "speaker_0"}
    )
    turns = parse_scribe({"words": words})
    assert len(turns) == 2 and turns[1].text == "late"


def test_parse_json_shapes():
    seg = parse_json(
        {"segments": [{"speaker": "A", "start": 1, "end": 2, "text": "hi"}], "title": "T"}
    )
    assert seg.title == "T" and seg.turns == [Turn("hi", "A", 1.0)]
    utt = parse_json({"utterances": [{"speaker": "B", "text": "yo"}]})
    assert utt.turns == [Turn("yo", "B", None)]
    lst = parse_json([{"speaker": "C", "text": "x", "start": 3}])
    assert lst.turns == [Turn("x", "C", 3.0)]
    sc = parse_json(
        {"language_code": "de", "words": [{"text": "Hi", "type": "word", "start": 0, "end": 1}]}
    )
    assert sc.meta["language"] == "de" and sc.turns[0].text == "Hi"
    with pytest.raises(ValueError):
        parse_json({"nothing": 1})


def test_merge_turns_limits():
    turns = [
        Turn("a b", "X", 0.0),
        Turn("c d", "X", 1.0),
        Turn("e", "X", 60.0),
        Turn("f", "Y", 61.0),
    ]
    merged = merge_turns(turns, max_words=120, max_gap_s=2.0)
    assert [t.text for t in merged] == ["a b c d", "e", "f"]
    small = merge_turns([Turn("a b", "X"), Turn("c d", "X")], max_words=3)
    assert len(small) == 2


def test_parse_file_dispatch_and_errors(tmp_path):
    assert SUPPORTED == {".txt", ".md", ".docx", ".srt", ".vtt", ".json"}
    (tmp_path / "a.srt").write_text(SRT, encoding="utf-8")
    assert len(parse_file(tmp_path / "a.srt").turns) == 2
    (tmp_path / "a.json").write_text(json.dumps([{"speaker": "A", "text": "hi"}]), encoding="utf-8")
    assert parse_file(tmp_path / "a.json").turns[0].speaker == "A"
    (tmp_path / "a.md").write_text("Mira: hi", encoding="utf-8")
    assert parse_file(tmp_path / "a.md").turns == [Turn("hi", "Mira", None)]

    (tmp_path / "bad.json").write_text("{nope", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        parse_file(tmp_path / "bad.json")
    (tmp_path / "empty.vtt").write_text("WEBVTT\n", encoding="utf-8")
    with pytest.raises(ValueError):
        parse_file(tmp_path / "empty.vtt")
    (tmp_path / "bin.txt").write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ValueError):
        parse_file(tmp_path / "bin.txt")
    (tmp_path / "x.pdf").write_text("x")
    with pytest.raises(ValueError, match="unsupported"):
        parse_file(tmp_path / "x.pdf")
    (tmp_path / "bad.docx").write_text("not a zip")
    with pytest.raises(ValueError):
        parse_file(tmp_path / "bad.docx")


def test_parse_file_docx(tmp_path):
    xml = (
        '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body><w:p><w:r><w:t>Mira: Hello</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>Jonas: Hi</w:t></w:r></w:p></w:body></w:document>"
    )
    path = tmp_path / "t.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", xml)
    turns = parse_file(path).turns
    assert turns == [Turn("Hello", "Mira"), Turn("Hi", "Jonas")]


def _scribe_words(n, sentence_every=0):
    out = []
    for i in range(n):
        w = f"w{i}" + ("." if sentence_every and i % sentence_every == sentence_every - 1 else "")
        out.append(
            {
                "text": w,
                "type": "word",
                "start": i * 0.3,
                "end": i * 0.3 + 0.2,
                "speaker_id": "speaker_0",
            }
        )
    return out


def test_scribe_long_monologue_is_split_at_sentences():
    turns = parse_scribe({"words": _scribe_words(3000, sentence_every=25)}, offset_s=10.0)
    assert len(turns) > 10
    assert all(len(t.text.split()) <= 200 for t in turns)
    assert sum(t.text.rstrip().endswith(".") for t in turns) >= len(turns) - 1
    assert " ".join(t.text for t in turns).split() == [w["text"] for w in _scribe_words(3000, 25)]
    starts = [t.start_s for t in turns]
    assert starts == sorted(starts) and starts[0] == 10.0 and starts[1] > 10.0
    assert {t.speaker for t in turns} == {"Speaker 1"}


def test_scribe_monologue_without_punctuation_splits_hard():
    turns = parse_scribe({"words": _scribe_words(450)})
    assert [len(t.text.split()) for t in turns] == [200, 200, 50]


def test_long_text_paragraph_is_split():
    para = " ".join(f"w{i}." if i % 20 == 19 else f"w{i}" for i in range(1000))
    parsed = parse_text("Mira: " + para)
    assert len(parsed.turns) > 4
    assert all(len(t.text.split()) <= 200 for t in parsed.turns)
    assert {t.speaker for t in parsed.turns} == {"Mira"}
    assert " ".join(t.text for t in parsed.turns) == para
    assert all(t.start_s is None for t in parsed.turns)
    assert all(len(t.text.split()) <= 120 for t in merge_turns(parsed.turns))


def test_long_json_segment_is_split_and_keeps_first_start():
    text = " ".join(f"w{i}." if i % 30 == 29 else f"w{i}" for i in range(1000))
    parsed = parse_json({"segments": [{"speaker": "A", "start": 5, "text": text}]})
    assert len(parsed.turns) > 4
    assert parsed.turns[0].start_s == 5.0
    assert all(t.start_s is None for t in parsed.turns[1:])
    assert all(len(t.text.split()) <= 200 for t in parsed.turns)
