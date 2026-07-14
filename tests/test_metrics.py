from __future__ import annotations

from src.analytics.metrics import summarize_metrics
from src.events.schemas import Event
from src.ppe.profile import WorkerProfile, default_ppe_profile


def test_metrics_include_target_and_compatibility_fields() -> None:
    worker = WorkerProfile(
        track_id=1,
        first_seen_frame=0,
        last_seen_frame=9,
        person_bbox=[0, 0, 100, 200],
        ppe_profile=default_ppe_profile(),
    )
    event = Event(
        event_id="evt_1",
        video_id="video",
        frame=9,
        time_seconds=0.9,
        event_type="missing_vest",
        severity="high",
    )

    metrics = summarize_metrics(
        video_id="video",
        input_path="input.mp4",
        annotated_video_path="annotated.mp4",
        total_frames=20,
        frame_count=10,
        source_fps=10,
        elapsed_seconds=2,
        detection_seconds=1,
        detector="mock",
        tracker="iou",
        workers=[worker],
        events=[event],
    )

    assert metrics.total_frames == 20
    assert metrics.processed_frames == metrics.frame_count == 10
    assert metrics.processing_time_seconds == 2
    assert metrics.average_fps == metrics.processing_fps == 5
    assert metrics.detection_fps == 10
    assert metrics.workers_detected == metrics.total_workers_detected == 1
    assert metrics.alerts_by_severity["high"] == 1
    assert metrics.event_type_counts == {"missing_vest": 1}
