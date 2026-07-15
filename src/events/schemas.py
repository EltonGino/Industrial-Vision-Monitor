from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field

from src.ppe.profile import PPEStatus


class EventSeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Event(BaseModel):
    event_id: str
    video_id: str
    timestamp: datetime = Field(default_factory=utc_now)
    frame: int = Field(ge=0)
    time_seconds: float = Field(ge=0.0)
    event_type: str
    severity: EventSeverity
    track_id: int | None = None
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    person_bbox: list[int] | None = Field(default=None, min_length=4, max_length=4)
    ppe_item: str | None = None
    ppe_status: PPEStatus | None = None
    screenshot_path: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
