"""Gaia's heartbeat: vital signs, autonomous behaviours and the engine driving them."""

from __future__ import annotations

from gaia.heartbeat.behaviours import BEHAVIOURS, Behaviour, Context
from gaia.heartbeat.engine import HeartbeatEngine
from gaia.heartbeat.scheduler import create_scheduler
from gaia.heartbeat.vitals import Vitals, VitalsModel, mood_for, phase_for, target_bpm

__all__ = [
    "BEHAVIOURS",
    "Behaviour",
    "Context",
    "HeartbeatEngine",
    "Vitals",
    "VitalsModel",
    "create_scheduler",
    "mood_for",
    "phase_for",
    "target_bpm",
]
