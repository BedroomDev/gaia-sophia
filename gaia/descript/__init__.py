"""Descript: where the gatherings' recordings and their transcripts live.

:mod:`~gaia.descript.client` is the one place that speaks Descript's REST API.
"""

from __future__ import annotations

from gaia.descript.client import (
    Composition,
    DescriptAuthError,
    DescriptClient,
    DescriptError,
    DescriptRateLimited,
    DriveStatus,
    FakeDescriptClient,
    Project,
    ProjectDetail,
)

__all__ = [
    "Composition",
    "DescriptAuthError",
    "DescriptClient",
    "DescriptError",
    "DescriptRateLimited",
    "DriveStatus",
    "FakeDescriptClient",
    "Project",
    "ProjectDetail",
]
