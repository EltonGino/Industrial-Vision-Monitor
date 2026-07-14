from __future__ import annotations

from collections import Counter

from pydantic import BaseModel, Field

from src.events.schemas import Event
from src.ppe.profile import WorkerProfile


class ProcessingMetrics(BaseModel):
    video_id: str
    input_path: str
    annotated_video_path: str | None = None
    total_frames: int | None = Field(default=None, ge=0)
    processed_frames: int = Field(ge=0)
    frame_count: int = Field(ge=0)
    source_fps: float = Field(ge=0.0)
    duration_seconds: float = Field(ge=0.0)
    processing_time_seconds: float = Field(ge=0.0)
    average_fps: float = Field(ge=0.0)
    processing_fps: float = Field(ge=0.0)
    detection_fps: float = Field(ge=0.0)
    detector: str
    tracker: str
    workers_detected: int
    total_workers_detected: int
    events_total: int
    total_events: int
    alerts_by_severity: dict[str, int]
    severity_counts: dict[str, int]
    ppe_status_counts: dict[str, int]
    event_type_counts: dict[str, int]
    notes: list[str] = Field(default_factory=list)


def summarize_metrics(
    *,
    video_id: str,
    input_path: str,
    annotated_video_path: str | None,
    total_frames: int | None = None,
    frame_count: int,
    source_fps: float,
    elapsed_seconds: float,
    detection_seconds: float = 0.0,
    detector: str,
    tracker: str,
    workers: list[WorkerProfile],
    events: list[Event],
    notes: list[str] | None = None,
) -> ProcessingMetrics:
    severity_counts = Counter(str(event.severity.value) for event in events)
    event_type_counts = Counter(event.event_type for event in events)
    ppe_status_counts: Counter[str] = Counter()
    for worker in workers:
        for state in worker.ppe_profile.values():
            ppe_status_counts[str(state.status.value)] += 1

    duration_seconds = frame_count / source_fps if source_fps > 0 else 0.0
    processing_fps = frame_count / elapsed_seconds if elapsed_seconds > 0 else 0.0
    detection_fps = frame_count / detection_seconds if detection_seconds > 0 else 0.0
    alerts_by_severity = {
        severity: severity_counts.get(severity, 0)
        for severity in ("critical", "high", "medium", "low")
    }
    return ProcessingMetrics(
        video_id=video_id,
        input_path=input_path,
        annotated_video_path=annotated_video_path,
        total_frames=total_frames,
        processed_frames=frame_count,
        frame_count=frame_count,
        source_fps=source_fps,
        duration_seconds=duration_seconds,
        processing_time_seconds=elapsed_seconds,
        average_fps=processing_fps,
        processing_fps=processing_fps,
        detection_fps=detection_fps,
        detector=detector,
        tracker=tracker,
        workers_detected=len(workers),
        total_workers_detected=len(workers),
        events_total=len(events),
        total_events=len(events),
        alerts_by_severity=alerts_by_severity,
        severity_counts=dict(severity_counts),
        ppe_status_counts=dict(ppe_status_counts),
        event_type_counts=dict(event_type_counts),
        notes=notes or [],
    )
