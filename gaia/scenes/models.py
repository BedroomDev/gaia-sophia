"""Pydantic models describing a scene and its device states."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SphereState(BaseModel):
    """Desired visual state of the sphere."""

    color: str = "#2E8B57"
    color2: str | None = None
    effect: str = "solid"  # solid|breathe|wave|fire|sparkle|rainbow
    brightness: float = Field(default=0.7, ge=0.0, le=1.0)
    speed: float = Field(default=0.5, ge=0.0, le=1.0)


class ProjectionState(BaseModel):
    """Desired state of the projection surface."""

    cue: str = "idle"
    intensity: float = Field(default=1.0, ge=0.0, le=1.0)
    params: dict[str, float | str] = Field(default_factory=dict)


class Scene(BaseModel):
    """A named combination of sphere and projection states."""

    name: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    sphere: SphereState = Field(default_factory=SphereState)
    projection: ProjectionState = Field(default_factory=ProjectionState)
