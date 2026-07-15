from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, RootModel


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
