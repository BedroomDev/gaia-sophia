"""Gaia's own mind: an LLM with her tools, and a conversation around it.

The voice pieces (:mod:`~gaia.conversation.audio`, :mod:`~gaia.conversation.stt`,
:mod:`~gaia.conversation.tts`, :mod:`~gaia.conversation.voice`) are deliberately
*not* imported here, so a machine with no audio stack can still import the brain.
"""

from __future__ import annotations

from gaia.conversation.brain import Brain, BrainReply
from gaia.conversation.session import TalkSession

__all__ = ["Brain", "BrainReply", "TalkSession"]
