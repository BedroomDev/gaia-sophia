"""Tests for the Descript Markdown transcript normaliser."""

from __future__ import annotations

import pytest

from gaia.descript.transcript import NormalisedTranscript, normalise_transcript


@pytest.mark.parametrize(
    "line",
    [
        "Ada Lovelace: Hello there.",
        "**Ada Lovelace:** Hello there.",
        "**Ada Lovelace**: Hello there.",
    ],
)
def test_form_a_label_and_text_on_one_line(line):
    result = normalise_transcript(line)
    assert result.body == "**Ada Lovelace:** Hello there."
    assert result.speakers == ["Ada Lovelace"]
    assert result.words == 2


@pytest.mark.parametrize(
    "prefix, expected",
    [
        ("[00:01:23]", "00:01:23"),
        ("[01:23]", "00:01:23"),
        ("00:01:23", "00:01:23"),
        ("(00:01:23)", "00:01:23"),
        ("[1:02:03]", "01:02:03"),
    ],
)
@pytest.mark.parametrize("label", ["Ada:", "**Ada:**", "**Ada**:"])
def test_form_a_with_leading_timestamp(prefix, expected, label):
    result = normalise_transcript(f"{prefix} {label} Hello there.")
    assert result.body == f"[{expected}] **Ada:** Hello there."


@pytest.mark.parametrize("label", ["Ada:", "**Ada:**", "**Ada**", "## Ada", "### Ada"])
def test_form_b_label_on_own_line_applies_until_next_label(label):
    text = f"{label}\nFirst paragraph.\n\nSecond paragraph.\n\n**Bob:**\nThird one."
    result = normalise_transcript(text)
    assert result.body == (
        "**Ada:** First paragraph.\n\n**Ada:** Second paragraph.\n\n**Bob:** Third one."
    )
    assert result.speakers == ["Ada", "Bob"]


def test_form_c_timestamp_on_own_line_applies_to_next_paragraph():
    text = "[00:00:05]\n**Ada:** Hello.\n\n00:00:09\nStill me.\n\nNo time here."
    result = normalise_transcript(text)
    assert result.body == (
        "[00:00:05] **Ada:** Hello.\n\n[00:00:09] **Ada:** Still me.\n\n**Ada:** No time here."
    )


def test_form_c_label_line_timestamp_and_label_with_trailing_timestamp():
    text = "**Ada** [00:00:05]\nHello.\n\nBob (00:00:10):\nHi."
    result = normalise_transcript(text)
    assert result.body == "[00:00:05] **Ada:** Hello.\n\n[00:00:10] **Bob:** Hi."


def test_form_d_timestamp_without_label_continues_speaker():
    text = "[00:00:01] **Ada:** One.\n[00:00:04] Two.\n\n[00:00:08] Three."
    result = normalise_transcript(text)
    assert result.body == (
        "[00:00:01] **Ada:** One.\n\n[00:00:04] **Ada:** Two.\n\n[00:00:08] **Ada:** Three."
    )


def test_form_d_without_any_speaker():
    result = normalise_transcript("[00:00:01] Just words.")
    assert result.body == "[00:00:01] Just words."
    assert result.speakers == []


@pytest.mark.parametrize(
    "heading",
    [
        "# Ada",  # H1 is never a label
        "## This heading has too many words",
        "## Welcome!",
        "### Introduction.",
    ],
)
def test_form_e_non_label_headings_are_dropped(heading):
    result = normalise_transcript(f"{heading}\n\nSome text.")
    assert result.body == "Some text."
    assert result.speakers == []


def test_consecutive_lines_merge_and_blank_lines_split():
    text = "**Ada:** Line one\nline two\nline three.\n\n\nNext paragraph."
    result = normalise_transcript(text)
    assert result.body == "**Ada:** Line one line two line three.\n\n**Ada:** Next paragraph."


def test_label_mid_paragraph_starts_new_paragraph():
    result = normalise_transcript("**Ada:** Hello.\n**Bob:** Hi.")
    assert result.body == "**Ada:** Hello.\n\n**Bob:** Hi."


def test_crlf_line_endings():
    result = normalise_transcript("**Ada:** One\r\ntwo.\r\n\r\n**Bob:** Three.")
    assert result.body == "**Ada:** One two.\n\n**Bob:** Three."


def test_zero_width_lines_count_as_empty():
    text = "**Ada:** One.\n​\nTwo.\n﻿ \n​​\nThree."
    result = normalise_transcript(text)
    assert result.body == "**Ada:** One.\n\n**Ada:** Two.\n\n**Ada:** Three."


def test_html_tags_are_removed():
    text = "<p><strong>Ada:</strong> Hello <em>there</em>.</p>\n<br>\n<p>Again.</p>"
    result = normalise_transcript(text)
    assert result.body == "**Ada:** Hello there.\n\n**Ada:** Again."


@pytest.mark.parametrize(
    "line",
    [
        "Read more at https://example.com today.",
        "1999: the year it began.",
        "This is a full sentence too long: yes.",
    ],
)
def test_lines_that_are_not_labels(line):
    result = normalise_transcript(line)
    assert result.body == line
    assert result.speakers == []


def test_generic_speakers_lose_their_label():
    text = (
        "**Speaker 1:** Hi.\n\nspeaker_2: Hello.\n\n**SPEAKER-3:** Hey.\n\n"
        "**Unknown Speaker:** Hm.\n\n**Ada:** Yo.\n\n**Speaker:** Bye."
    )
    result = normalise_transcript(text)
    assert result.body == "Hi.\n\nHello.\n\nHey.\n\nHm.\n\n**Ada:** Yo.\n\nBye."
    assert result.speakers == ["Ada"]


def test_real_descript_export_layout():
    text = (
        "[00:00:00] That's what I see a humanity that has learned.\n\n"
        "[00:00:27] **Speaker:** I feel as if we have not survived a cancerous illness.\n\n"
        "[00:00:41] \u200b\n\n"
        "[00:00:46] I need it for this year again.\n"
    )
    result = normalise_transcript(text)
    assert result.speakers == []
    assert "**Speaker:**" not in result.body
    assert result.body == (
        "[00:00:00] That's what I see a humanity that has learned.\n\n"
        "[00:00:27] I feel as if we have not survived a cancerous illness.\n\n"
        "[00:00:46] I need it for this year again."
    )


def test_word_count_is_exact_and_ignores_labels_and_timestamps():
    text = "[00:00:01] **Chief Phil Lane:** We give thanks, don't we?\n\n[00:00:05] Yes — 2 times."
    result = normalise_transcript(text)
    # We give thanks don t we = 6; Yes 2 times = 3
    assert result.words == 9


@pytest.mark.parametrize("text", ["", "   ", "\n\n​\n", "\r\n\t\r\n"])
def test_empty_input(text):
    assert normalise_transcript(text) == NormalisedTranscript(body="", speakers=[], words=0)


def test_mixed_forms():
    text = (
        "# Gathering at the Fire\n"
        "\n"
        "## Ada Lovelace\n"
        "\n"
        "[00:00:03]\n"
        "Welcome everyone.\n"
        "Good to see you.\n"
        "\n"
        "00:00:10 **Bob:** Thank you.\n"
        "\n"
        "(00:00:15) And another thing.\n"
        "\n"
        "Speaker 2:\n"
        "<i>Quiet voice.</i>\n"
        "\n"
        "**Ada Lovelace**: Last word.\n"
    )
    result = normalise_transcript(text)
    assert result.body == (
        "[00:00:03] **Ada Lovelace:** Welcome everyone. Good to see you.\n\n"
        "[00:00:10] **Bob:** Thank you.\n\n"
        "[00:00:15] **Bob:** And another thing.\n\n"
        "Quiet voice.\n\n"
        "**Ada Lovelace:** Last word."
    )
    assert result.speakers == ["Ada Lovelace", "Bob"]


def test_realistic_mcp_style_export():
    text = (
        "**Chief Phil Lane:** We give Thanksgiving to the Creator for this day.\n"
        "​\n"
        "We give thanks to the waters, to the plants and to the animals.\n"
        "\n"
        "And we remember the elders who came before us.\n"
        "​\n"
        "**Grandmother Rose:** Thank you, Phil.\n"
        "\n"
        "It is good to be here together.\n"
    )
    result = normalise_transcript(text)
    assert result.body == (
        "**Chief Phil Lane:** We give Thanksgiving to the Creator for this day.\n\n"
        "**Chief Phil Lane:** We give thanks to the waters, to the plants and to the animals.\n\n"
        "**Chief Phil Lane:** And we remember the elders who came before us.\n\n"
        "**Grandmother Rose:** Thank you, Phil.\n\n"
        "**Grandmother Rose:** It is good to be here together."
    )
    assert result.speakers == ["Chief Phil Lane", "Grandmother Rose"]
    assert result.words == 9 + 13 + 9 + 3 + 7
