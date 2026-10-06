"""The pure SphereState -> WLED JSON translation."""

from __future__ import annotations

import pytest

from gaia.devices.sphere.mqtt import to_payload
from gaia.devices.sphere.wled import WLED_EFFECTS, hex_to_rgb, to_wled_json
from gaia.scenes.models import SphereState


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("#FF4500", [255, 69, 0]),
        ("ff4500", [255, 69, 0]),
        ("#000000", [0, 0, 0]),
        ("#FFFFFF", [255, 255, 255]),
        ("#abc", [170, 187, 204]),
        ("", [0, 0, 0]),
        (None, [0, 0, 0]),
        ("not-a-colour", [0, 0, 0]),
        ("#GGGGGG", [0, 0, 0]),
    ],
)
def test_hex_to_rgb(value: str | None, expected: list[int]) -> None:
    assert hex_to_rgb(value) == expected


def test_full_mapping() -> None:
    state = SphereState(color="#FF4500", color2="#FFD700", effect="fire", brightness=0.9, speed=0.8)
    payload = to_wled_json(state, transition_s=2.0)

    assert payload["on"] is True
    assert payload["bri"] == round(0.9 * 255)
    assert payload["transition"] == 20  # 100 ms units
    seg = payload["seg"][0]
    assert seg["id"] == 0
    assert seg["col"] == [[255, 69, 0], [255, 215, 0], [0, 0, 0]]
    assert seg["fx"] == WLED_EFFECTS["fire"]
    assert seg["sx"] == round(0.8 * 255)


def test_missing_color2_repeats_the_primary() -> None:
    payload = to_wled_json(SphereState(color="#0077BE", color2=None))
    assert payload["seg"][0]["col"] == [[0, 119, 190], [0, 119, 190], [0, 0, 0]]


def test_zero_brightness_turns_the_sphere_off() -> None:
    payload = to_wled_json(SphereState(brightness=0.0))
    assert payload["on"] is False
    assert payload["bri"] == 0


def test_full_brightness_and_speed_reach_255() -> None:
    payload = to_wled_json(SphereState(brightness=1.0, speed=1.0))
    assert payload["bri"] == 255
    assert payload["seg"][0]["sx"] == 255


def test_unknown_effect_falls_back_to_solid() -> None:
    payload = to_wled_json(SphereState(effect="does-not-exist"))
    assert payload["seg"][0]["fx"] == WLED_EFFECTS["solid"] == 0


@pytest.mark.parametrize("effect", ["solid", "breathe", "wave", "fire", "sparkle", "rainbow"])
def test_every_scene_effect_has_a_wled_id(effect: str) -> None:
    assert effect in WLED_EFFECTS


def test_transition_is_never_negative() -> None:
    assert to_wled_json(SphereState(), transition_s=0.0)["transition"] == 0
    assert to_wled_json(SphereState(), transition_s=-1.0)["transition"] == 0
    assert to_wled_json(SphereState(), transition_s=0.5)["transition"] == 5


def test_mqtt_payload_carries_state_and_transition() -> None:
    state = SphereState(color="#123456", effect="wave", brightness=0.5, speed=0.25)
    payload = to_payload(state, transition_s=1.5)

    assert payload["transition_s"] == 1.5
    assert payload["color"] == "#123456"
    assert payload["effect"] == "wave"
    assert payload["brightness"] == 0.5
    assert payload["speed"] == 0.25
    assert payload["color2"] is None
