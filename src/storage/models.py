from __future__ import annotations

from enum import Enum


class RunStatus(str, Enum):
    """Lifecycle states persisted for a local video processing run."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
