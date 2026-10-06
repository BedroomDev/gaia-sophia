"""Talking to the ElevenLabs Conversational AI platform.

:mod:`gaia.elevenlabs.client` is the thin HTTP layer; :mod:`gaia.elevenlabs.sync`
is the ``gaia-agent`` CLI that keeps the agent in the dashboard and the files in
``agent/`` in step with each other.
"""

from __future__ import annotations

from gaia.elevenlabs.client import ElevenLabsClient, ElevenLabsError

__all__ = ["ElevenLabsClient", "ElevenLabsError"]
