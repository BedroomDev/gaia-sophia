"""One conversation, from hello to transcript.

A :class:`TalkSession` wraps the :class:`~gaia.conversation.brain.Brain` with
the things that happen *around* thinking: the heartbeat is told that somebody
came and that they left, and when they leave the whole exchange is written into
the knowledge directory in the same shape the ElevenLabs webhook writes its
transcripts — so tonight's conversation becomes part of the collective memory
on the next ingest, or straight away if the store is there.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import yaml

from gaia import services
from gaia.config import Settings
from gaia.conversation.brain import Brain, BrainReply
from gaia.services import Deps

logger = logging.getLogger(__name__)

#: How the two sides are named in the rendered transcript (as in the webhook).
VISITOR = "Visitor"
GAIA = "Gaia"

#: Front-matter ``source`` marking a transcript as coming from the text REPL.
SOURCE = "gaia-talk"

#: Filename suffix distinguishing a typed transcript from a spoken one.
LABEL = "repl"


class TalkSession:
    """A single conversation with Gaia, remembered on the way out.

    ``source`` and ``label`` say where it came from: they end up in the
    transcript's front matter and in its filename, so a spoken conversation and
    a typed one are told apart in the knowledge base.
    """

    def __init__(
        self,
        brain: Brain,
        deps: Deps,
        settings: Settings,
        source: str = SOURCE,
        label: str = LABEL,
    ) -> None:
        self.brain = brain
        self.deps = deps
        self.settings = settings
        self.source = source
        self.label = label
        self.turns: list[tuple[str, str]] = []
        self.started_at = datetime.now()
        self.transcript_path: Path | None = None

    async def start(self) -> None:
        """Tell Gaia somebody is here."""
        self.started_at = datetime.now()
        await services.notify(self.deps, "conversation_started")

    async def turn(self, text: str, on_sentence: Callable[[str], None] | None = None) -> BrainReply:
        """One exchange: the visitor says something, Gaia answers.

        With ``on_sentence`` the answer is streamed; if the turn is cancelled
        (barge-in), whatever she had already said still goes into the transcript.
        """
        if on_sentence is None:
            reply = await self.brain.respond(text)
        else:
            said: list[str] = []

            def relay(sentence: str) -> None:
                said.append(sentence)
                on_sentence(sentence)

            try:
                reply = await self.brain.respond(text, on_sentence=relay)
            except asyncio.CancelledError:
                self.turns.append((VISITOR, text))
                if said:
                    self.turns.append((GAIA, " ".join(said)))
                raise
        self.turns.append((VISITOR, text))
        self.turns.append((GAIA, reply.text))
        return reply

    async def end(self) -> Path | None:
        """Close the conversation and write it down; returns the transcript path."""
        await services.notify(self.deps, "conversation_ended", turns=len(self.turns))
        if not self.turns:
            logger.info("Nothing was said, so there is nothing to remember")
            return None
        path = self._write_transcript()
        self.transcript_path = path
        services.publish(self.deps, "conversation_logged", path=str(path))
        await self._ingest()
        await self.brain.aclose()
        return path

    # ------------------------------------------------------------- writing

    def _write_transcript(self) -> Path:
        """Render the conversation as an ingestable markdown document."""
        date = self.started_at.date().isoformat()
        clock = self.started_at.strftime("%H%M")
        front_matter = {
            "title": f"Conversation {date} {clock}",
            "date": date,
            "source": self.source,
            "turns": len(self.turns),
        }
        document = "\n".join(
            [
                "---",
                yaml.safe_dump(front_matter, sort_keys=False, allow_unicode=True).rstrip("\n"),
                "---",
                "",
                "## Transcript",
                "",
                self._render_transcript(),
                "",
            ]
        )
        path = (
            Path(self.settings.knowledge_dir) / "conversations" / f"{date}_{clock}-{self.label}.md"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(document, encoding="utf-8")
        logger.info("Wrote the conversation to %s", path)
        return path

    def _render_transcript(self) -> str:
        """``**Speaker:** text`` paragraphs, skipping anything that was silence."""
        return "\n\n".join(
            f"**{speaker}:** {text.strip()}" for speaker, text in self.turns if text.strip()
        )

    # -------------------------------------------------------------- ingest

    async def _ingest(self) -> None:
        """Make what was just said searchable, if there is a store to put it in."""
        store = self.deps.store
        embedder = getattr(self.deps.search, "embedder", None)
        if store is None or embedder is None:
            return
        from gaia.rag.ingest import incremental_ingest

        await incremental_ingest(store, embedder, self.settings)
