"""Registry lookup, YAML overrides and builtin export."""

from __future__ import annotations

from pathlib import Path

import yaml

from gaia.scenes.models import Scene
from gaia.scenes.registry import SceneRegistry, builtin_scenes, export_builtins

BUILTIN_NAMES = {"idle", "fire", "ocean", "forest", "cosmos", "heart"}


def test_builtins_are_registered_by_default() -> None:
    registry = SceneRegistry()
    assert set(registry.names()) == BUILTIN_NAMES
    assert len(registry) == len(BUILTIN_NAMES)


def test_lookup_is_case_insensitive_and_trims() -> None:
    registry = SceneRegistry()
    scene = registry.get("  FiRe ")
    assert scene is not None
    assert scene.name == "fire"
    assert "OCEAN" in registry
    assert registry.get("nope") is None


def test_search_by_tag() -> None:
    registry = SceneRegistry()
    warm = {s.name for s in registry.search("Warm")}
    assert warm == {"fire", "heart"}
    assert registry.search("nonexistent-tag") == []


def test_yaml_overrides_builtin_of_same_name(tmp_path: Path) -> None:
    (tmp_path / "fire.yaml").write_text(
        yaml.safe_dump(
            {
                "description": "custom fire",
                "tags": ["custom"],
                "sphere": {"color": "#111111", "effect": "solid", "brightness": 0.1},
                "projection": {"cue": "custom-fire", "intensity": 0.2},
            }
        ),
        encoding="utf-8",
    )
    registry = SceneRegistry.from_dir(tmp_path)

    fire = registry.get("fire")
    assert fire is not None
    assert fire.description == "custom fire"
    assert fire.sphere.color == "#111111"
    assert fire.projection.cue == "custom-fire"
    # the other builtins survive
    assert set(registry.names()) == BUILTIN_NAMES


def test_yaml_can_add_a_new_scene(tmp_path: Path) -> None:
    (tmp_path / "storm.yaml").write_text(
        yaml.safe_dump({"description": "thunder", "sphere": {"color": "#333333"}}),
        encoding="utf-8",
    )
    registry = SceneRegistry.from_dir(tmp_path)
    storm = registry.get("storm")
    assert storm is not None
    assert storm.name == "storm"  # taken from the file stem
    assert storm.description == "thunder"


def test_broken_yaml_is_skipped(tmp_path: Path) -> None:
    (tmp_path / "broken.yaml").write_text("just a string", encoding="utf-8")
    (tmp_path / "invalid.yaml").write_text(
        yaml.safe_dump({"sphere": {"brightness": 5.0}}), encoding="utf-8"
    )
    registry = SceneRegistry.from_dir(tmp_path)
    assert set(registry.names()) == BUILTIN_NAMES


def test_missing_dir_falls_back_to_builtins(tmp_path: Path) -> None:
    registry = SceneRegistry.from_dir(tmp_path / "does-not-exist")
    assert set(registry.names()) == BUILTIN_NAMES


def test_export_builtins_round_trips(tmp_path: Path) -> None:
    written = export_builtins(tmp_path)
    assert {p.stem for p in written} == BUILTIN_NAMES

    body = yaml.safe_load((tmp_path / "fire.yaml").read_text(encoding="utf-8"))
    assert "name" not in body
    assert set(body) >= {"description", "tags", "sphere", "projection"}

    reloaded = SceneRegistry.from_dir(tmp_path)
    for original in builtin_scenes():
        assert reloaded.get(original.name) == original


def test_registry_accepts_explicit_scenes() -> None:
    registry = SceneRegistry([Scene(name="Only")])
    assert registry.names() == ["Only"]
    assert registry.get("only") is not None
