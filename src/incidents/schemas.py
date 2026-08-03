from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from src.events.schemas import EventSeverity


class IncidentState(str, Enum):
    """Operator-facing lifecycle for one grouped safety condition."""

    PENDING = "pending"
    ACTIVE = "active"
    RESOLVED = "resolved"
    CLOSED = "closed"


class Incident(BaseModel):
    """Validated, run-local grouping of compatible raw audit events."""

    incident_id: str
    incident_type: str
    severity: EventSeverity
    track_id: int | None = None
    state: IncidentState
    start_frame: int = Field(ge=0)
    end_frame: int | None = Field(default=None, ge=0)
    start_time_seconds: float = Field(ge=0.0)
    end_time_seconds: float | None = Field(default=None, ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    event_count: int = Field(ge=1)
    resolution_reason: str | None = None
    ppe_item: str | None = None
    zone_name: str | None = None
    vehicle_class: str | None = None
    representative_screenshot_ids: list[str] = Field(default_factory=list)
    raw_event_ids: list[str] = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("incident_id", "incident_type")
    @classmethod
    def require_non_blank_identifier(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("incident identifiers and types must not be blank")
        return value

    @model_validator(mode="after")
    def validate_lifecycle(self) -> Incident:
        terminal = self.state in {IncidentState.RESOLVED, IncidentState.CLOSED}
        if terminal and (self.end_frame is None or self.end_time_seconds is None):
            raise ValueError("resolved and closed incidents require end frame and time")
        if not terminal and (self.end_frame is not None or self.end_time_seconds is not None):
            raise ValueError("pending and active incidents must not expose a terminal end")
        if self.end_frame is not None and self.end_frame < self.start_frame:
            raise ValueError("incident end_frame must not precede start_frame")
        if self.end_time_seconds is not None and self.end_time_seconds < self.start_time_seconds:
            raise ValueError("incident end_time_seconds must not precede start time")
        if self.event_count != len(self.raw_event_ids):
            raise ValueError("incident event_count must match raw_event_ids")
        if len(self.raw_event_ids) != len(set(self.raw_event_ids)):
            raise ValueError("incident raw_event_ids must be unique")
        if len(self.representative_screenshot_ids) != len(set(self.representative_screenshot_ids)):
            raise ValueError("representative screenshot IDs must be unique")
        if not set(self.representative_screenshot_ids).issubset(self.raw_event_ids):
            raise ValueError("representative screenshot IDs must refer to raw incident events")
        return self


class IncidentsArtifact(BaseModel):
    """Versioned contents of one run-scoped ``incidents.json`` artifact."""

    schema_version: Literal[1] = 1
    video_id: str
    raw_event_count: int = Field(ge=0)
    incidents: list[Incident] = Field(default_factory=list)

    @field_validator("video_id")
    @classmethod
    def require_video_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("video_id must not be blank")
        return value
