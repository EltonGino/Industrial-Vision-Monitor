from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, RootModel, model_validator


class DetectorName(str, Enum):
    MOCK = "mock"
    YOLO = "yolo"


class TrackerName(str, Enum):
    SIMPLE_IOU = "simple_iou"
    BYTETRACK = "bytetrack"
    IOU_ALIAS = "iou"

    @property
    def canonical(self) -> str:
        if self is TrackerName.IOU_ALIAS:
            return TrackerName.SIMPLE_IOU.value
        return self.value


class PersonPresetName(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    ACCURACY = "accuracy"


class AnnotationModeName(str, Enum):
    OPERATOR = "operator"
    DIAGNOSTIC = "diagnostic"


class ProcessingStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoLinks(BaseModel):
    self: str
    events: str
    workers: str
    metrics: str
    screenshots: str
    annotated_video: str
    detection_diagnostics: str
    incidents: str
    tracking_diagnostics: str


class ProcessVideoResponse(BaseModel):
    video_id: str
    status: ProcessingStatus
    links: VideoLinks


class VideoStatusResponse(BaseModel):
    video_id: str
    status: ProcessingStatus
    original_filename: str
    detector: str | None = None
    tracker: str | None = None
    max_frames: int | None = None
    processing_options: dict[str, Any] = Field(default_factory=dict)
    upload_size_bytes: int = Field(ge=1)
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: str | None = None
    result: dict[str, Any] | None = None
    links: VideoLinks


class EventsResponse(BaseModel):
    events: list[dict[str, Any]] = Field(default_factory=list)


class WorkersResponse(BaseModel):
    workers: list[dict[str, Any]] = Field(default_factory=list)


class MetricsResponse(RootModel[dict[str, Any]]):
    """Run metrics remain a plain JSON object while the pipeline schema evolves."""


class DetectionDiagnosticsResponse(RootModel[dict[str, Any]]):
    """Optional bounded diagnostics artifact for a completed processing run."""


class TrackingDiagnosticsResponse(RootModel[dict[str, Any]]):
    """Anonymous track-continuity diagnostics for a completed processing run."""


class IncidentState(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    RESOLVED = "resolved"
    CLOSED = "closed"


class IncidentRecord(BaseModel):
    incident_id: str = Field(min_length=1)
    incident_type: str = Field(min_length=1)
    severity: str = Field(min_length=1)
    state: IncidentState
    track_id: int | None = None
    ppe_item: str | None = None
    zone_name: str | None = None
    vehicle_class: str | None = None
    start_frame: int = Field(ge=0)
    end_frame: int | None = Field(default=None, ge=0)
    start_time_seconds: float = Field(ge=0.0)
    end_time_seconds: float | None = Field(default=None, ge=0.0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    event_count: int = Field(ge=1)
    representative_screenshot_ids: list[str] = Field(default_factory=list)
    raw_event_ids: list[str] = Field(default_factory=list)
    resolution_reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_timeline(self) -> IncidentRecord:
        if self.end_frame is not None and self.end_frame < self.start_frame:
            raise ValueError("incident end_frame cannot precede start_frame")
        if self.end_time_seconds is not None and self.end_time_seconds < self.start_time_seconds:
            raise ValueError("incident end_time_seconds cannot precede start_time_seconds")
        return self


class IncidentsResponse(BaseModel):
    schema_version: int = Field(default=1, ge=1)
    video_id: str
    raw_event_count: int = Field(default=0, ge=0)
    incidents: list[IncidentRecord] = Field(default_factory=list)


class ScreenshotMetadata(BaseModel):
    filename: str
    event_id: str | None = None
    event_type: str | None = None
    track_id: int | None = None
    severity: str | None = None
    frame: int | None = None
    time_seconds: float | None = None
    url: str
    size_bytes: int = Field(ge=0)


class ScreenshotsResponse(BaseModel):
    video_id: str
    screenshots: list[ScreenshotMetadata] = Field(default_factory=list)
