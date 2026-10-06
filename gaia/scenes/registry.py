"""Scene registry: builtin scenes plus YAML overrides."""

from __future__ import annotations

import logging
from pathlib import Path

import yaml

from gaia.scenes.models import ProjectionState, Scene, SphereState

logger = logging.getLogger(__name__)


def builtin_scenes() -> list[Scene]:
    """Return the scenes that ship with Gaia."""
    return [
        Scene(
            name="idle",
            description="A calm resting state — soft green breathing light.",
            tags=["calm", "rest", "default"],
            sphere=SphereState(color="#2E8B57", effect="breathe", brightness=0.4, speed=0.2),
            projection=ProjectionState(cue="idle", intensity=0.6),
        ),
        Scene(
            name="fire",
            description="Warm, flickering flame — passion, transformation, courage.",
            tags=["warm", "element", "energy", "transformation"],
            sphere=SphereState(
                color="#FF4500",
                color2="#FFD700",
                effect="fire",
                brightness=0.9,
                speed=0.8,
            ),
            projection=ProjectionState(cue="fire", intensity=1.0),
        ),
        Scene(
            name="ocean",
            description="Deep blue waves — flow, emotion, letting go.",
            tags=["cool", "element", "water", "flow"],
            sphere=SphereState(
                color="#0077BE",
                color2="#00CED1",
                effect="wave",
                brightness=0.7,
                speed=0.35,
            ),
            projection=ProjectionState(cue="ocean", intensity=0.9),
        ),
        Scene(
            name="forest",
            description="Green stillness — grounding, growth, breath.",
            tags=["earth", "element", "grounding", "nature"],
            sphere=SphereState(
                color="#228B22",
                color2="#9ACD32",
                effect="breathe",
                brightness=0.6,
                speed=0.25,
            ),
            projection=ProjectionState(cue="forest", intensity=0.85),
        ),
        Scene(
            name="cosmos",
            description="Starfield sparkle — vastness, wonder, perspective.",
            tags=["space", "wonder", "night"],
            sphere=SphereState(
                color="#4B0082",
                color2="#FFFFFF",
                effect="sparkle",
                brightness=0.55,
                speed=0.5,
            ),
            projection=ProjectionState(cue="cosmos", intensity=1.0),
        ),
        Scene(
            name="heart",
            description="Rose glow — love, compassion, connection.",
            tags=["warm", "love", "connection"],
            sphere=SphereState(
                color="#FF69B4",
                color2="#FF1493",
                effect="breathe",
                brightness=0.75,
                speed=0.3,
            ),
            projection=ProjectionState(cue="heart", intensity=0.95),
        ),
    ]


def export_builtins(scenes_dir: Path | str) -> list[Path]:
    """Write every builtin scene to ``scenes_dir/<name>.yaml``.

    The file name carries the scene name, so it is left out of the body — that
    is also how :meth:`SceneRegistry.load_dir` reads them back.
    """
    directory = Path(scenes_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for scene in builtin_scenes():
        body = scene.model_dump(exclude={"name"}, exclude_none=True)
        file = directory / f"{scene.name}.yaml"
        file.write_text(
            yaml.safe_dump(body, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        written.append(file)
    logger.info("Exported %d builtin scenes to %s", len(written), directory)
    return written


class SceneRegistry:
    """Holds all known scenes; YAML files override builtins with the same name."""

    def __init__(self, scenes: list[Scene] | None = None) -> None:
        self._scenes: dict[str, Scene] = {}
        for scene in scenes if scenes is not None else builtin_scenes():
            self.add(scene)

    @classmethod
    def from_dir(cls, scenes_dir: Path | str | None) -> SceneRegistry:
        """Build a registry from the builtins, then apply YAML overrides."""
        registry = cls()
        if scenes_dir is not None:
            registry.load_dir(scenes_dir)
        return registry

    def add(self, scene: Scene) -> None:
        """Register a scene, replacing any scene with the same (lowercased) name."""
        self._scenes[scene.name.lower()] = scene

    def load_dir(self, scenes_dir: Path | str) -> int:
        """Load every ``*.yaml``/``*.yml`` file in ``scenes_dir``. Returns the count."""
        path = Path(scenes_dir)
        if not path.is_dir():
            logger.warning("Scenes directory %s does not exist, using builtins only", path)
            return 0
        loaded = 0
        for file in sorted([*path.glob("*.yaml"), *path.glob("*.yml")]):
            try:
                data = yaml.safe_load(file.read_text(encoding="utf-8"))
            except (OSError, yaml.YAMLError):
                logger.exception("Could not read scene file %s", file)
                continue
            if not isinstance(data, dict):
                logger.warning("Scene file %s does not contain a mapping, skipping", file)
                continue
            data.setdefault("name", file.stem)
            try:
                scene = Scene.model_validate(data)
            except Exception:
                logger.exception("Invalid scene definition in %s", file)
                continue
            scene.name = scene.name.lower()
            self.add(scene)
            loaded += 1
        return loaded

    def get(self, name: str) -> Scene | None:
        """Look up a scene by name, case-insensitively."""
        return self._scenes.get(name.strip().lower())

    def list(self) -> list[Scene]:
        """Return all scenes, sorted by name."""
        return sorted(self._scenes.values(), key=lambda s: s.name)

    def search(self, tag: str) -> list[Scene]:
        """Return all scenes carrying ``tag`` (case-insensitive)."""
        needle = tag.strip().lower()
        return [s for s in self.list() if any(t.lower() == needle for t in s.tags)]

    def names(self) -> list[str]:
        """Return all scene names, sorted."""
        return [s.name for s in self.list()]

    def __len__(self) -> int:
        return len(self._scenes)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name.strip().lower() in self._scenes
