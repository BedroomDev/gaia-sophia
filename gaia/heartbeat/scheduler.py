"""Wiring the heartbeat's periodic work onto an APScheduler."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from apscheduler.schedulers.asyncio import AsyncIOScheduler

if TYPE_CHECKING:  # pragma: no cover - import cycle only matters to type checkers
    from gaia.heartbeat.engine import HeartbeatEngine

logger = logging.getLogger(__name__)

#: How often the vitals are recomputed, in seconds.
TICK_INTERVAL_S = 1.0

#: Job id of the vitals tick.
TICK_JOB_ID = "tick"


def create_scheduler(engine: HeartbeatEngine) -> AsyncIOScheduler:
    """Build the scheduler for ``engine``: one tick job plus one job per behaviour.

    The tick is registered even when the heartbeat is switched off — Gaia still
    knows how she is doing, she just does not act on it.
    """
    scheduler = AsyncIOScheduler()
    scheduler.add_job(
        engine.tick,
        "interval",
        seconds=TICK_INTERVAL_S,
        id=TICK_JOB_ID,
        max_instances=1,
        coalesce=True,
    )
    if not engine.settings.heartbeat_enabled:
        logger.info("Heartbeat disabled — scheduling vitals tick only")
        return scheduler

    for behaviour in engine.behaviours:
        if not behaviour.enabled_for(engine.settings):
            logger.debug("Behaviour %s is disabled by settings", behaviour.name)
            continue
        interval_s = behaviour.interval_for(engine.settings)
        scheduler.add_job(
            engine.run_behaviour,
            "interval",
            seconds=interval_s,
            args=[behaviour],
            id=behaviour.name,
            max_instances=1,
            coalesce=True,
            replace_existing=True,
        )
        logger.debug("Scheduled behaviour %s every %.2fs", behaviour.name, interval_s)
    return scheduler
