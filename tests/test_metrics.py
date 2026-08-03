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
        peak_confirmed_tracks=1,
        person_detection={"raw_detections": 4, "accepted_detections": 3},
    )

    assert metrics.total_frames == 20
    assert metrics.processed_frames == metrics.frame_count == 10
    assert metrics.processing_time_seconds == 2
    assert metrics.average_fps == metrics.processing_fps == 5
    assert metrics.detection_fps == 10
    assert metrics.workers_detected == metrics.total_workers_detected == 1
    assert metrics.confirmed_track_ids_total == 1
    assert metrics.peak_confirmed_tracks == 1
    assert metrics.alerts_by_severity["high"] == 1
    assert metrics.event_type_counts == {"missing_vest": 1}
    assert metrics.person_detection == {"raw_detections": 4, "accepted_detections": 3}


def test_metrics_separate_cumulative_track_ids_from_peak_visible_tracks() -> None:
    workers = [
        WorkerProfile(
            track_id=track_id,
            first_seen_frame=track_id,
            last_seen_frame=track_id + 4,
            person_bbox=[0, 0, 20, 40],
            ppe_profile=default_ppe_profile(),
        )
        for track_id in (1, 2, 3)
    ]

    metrics = summarize_metrics(
        video_id="video",
        input_path="input.mp4",
        annotated_video_path=None,
        frame_count=10,
        source_fps=10,
        elapsed_seconds=1,
        detector="mock",
        tracker="iou",
        workers=workers,
        events=[],
        peak_confirmed_tracks=2,
    )

    assert metrics.confirmed_track_ids_total == 3
    assert metrics.total_workers_detected == 3
    assert metrics.peak_confirmed_tracks == 2


def test_metrics_keep_raw_events_separate_from_operator_incidents() -> None:
    metrics = summarize_metrics(
        video_id="video",
        input_path="input.mp4",
        annotated_video_path=None,
        frame_count=10,
        source_fps=10,
        elapsed_seconds=1,
        detector="mock",
        tracker="iou",
        workers=[],
        events=[],
        incidents=[
            {
                "incident_type": "missing_ppe",
                "severity": "high",
                "state": "active",
                "ppe_item": "vest",
            },
            {
                "incident_type": "restricted_zone_occupancy",
                "severity": "high",
                "state": "resolved",
            },
            {
                "incident_type": "dwell_violation",
                "severity": "medium",
                "state": "pending",
            },
        ],
        tracking_quality={"probable_fragmentation_count": 2, "identity_switches": None},
    )

    assert metrics.events_total == 0
    assert metrics.total_incidents == metrics.incidents_total == 3
    assert metrics.active_incidents == 1
    assert metrics.confirmed_missing_ppe_incidents == 1
    assert metrics.restricted_zone_incidents == 1
    assert metrics.tracking_quality == {
        "probable_fragmentation_count": 2,
        "identity_switches": None,
    }
