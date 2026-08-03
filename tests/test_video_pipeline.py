from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.video.process_video import _detector_effective_config, process_video


def _write_test_video(path: Path, frames: int = 20) -> None:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        10.0,
        (320, 240),
    )
    assert writer.isOpened()
    for index in range(frames):
        frame = np.full((240, 320, 3), 20 + index, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_pipeline_processes_complete_video_and_writes_run_contract(tmp_path: Path) -> None:
    input_path = tmp_path / "input.mp4"
    run_dir = tmp_path / "run"
    _write_test_video(input_path, frames=20)

    result = process_video(
        video_id="integration",
        input_path=input_path,
        output_path=run_dir / "annotated_video.mp4",
        events_path=run_dir / "events.json",
        workers_path=run_dir / "workers.json",
        metrics_path=run_dir / "metrics.json",
        screenshots_dir=run_dir / "screenshots",
        input_metadata_path=run_dir / "input_metadata.json",
        log_path=run_dir / "logs/processing.log",
        detector_name="mock",
        tracker_name="simple_iou",
    )

    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    workers = json.loads((run_dir / "workers.json").read_text(encoding="utf-8"))
    events = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))["events"]
    incidents = json.loads((run_dir / "incidents.json").read_text(encoding="utf-8"))
    tracking = json.loads(
        (run_dir / "tracking_diagnostics.json").read_text(encoding="utf-8")
    )

    assert result["frames"] == 20
    assert metrics["total_frames"] == metrics["processed_frames"] == 20
    assert metrics["confirmed_track_ids_total"] == metrics["total_workers_detected"]
    assert metrics["peak_confirmed_tracks"] <= metrics["confirmed_track_ids_total"]
    assert workers["video_id"] == "integration"
    assert any(event["event_type"] == "missing_vest" for event in events)
    assert incidents["raw_event_count"] == len(events)
    assert metrics["incidents_total"] == len(incidents["incidents"])
    missing_vest = next(
        incident
        for incident in incidents["incidents"]
        if incident["incident_type"] == "missing_ppe"
        and incident["ppe_item"] == "vest"
    )
    worker = next(item for item in workers["workers"] if item["track_id"] == 1)
    vest = worker["ppe_profile"]["vest"]
    assert vest["current_observation"]["status"] == "missing"
    assert vest["current_observation"]["reason"] == "explicit_negative_detection"
    assert vest["track_conclusion"]["status"] == "missing"
    assert vest["track_conclusion"]["end_reason"] == "processing_completed"
    assert vest["track_conclusion"]["ever_confirmed_missing"] is True
    assert vest["incident"]["incident_id"] == missing_vest["incident_id"]
    assert vest["incident"]["state"] == "active"
    assert tracking["summary"]["identity_switches"] is None
    assert tracking["summary"]["peak_confirmed_tracks_visible"] <= tracking["summary"][
        "confirmed_track_ids_total"
    ]
    assert list((run_dir / "screenshots").glob("*.jpg"))
    assert (run_dir / "annotated_video.mp4").stat().st_size > 0
    assert "status=completed" in (run_dir / "logs/processing.log").read_text(encoding="utf-8")


def test_pipeline_never_silently_replaces_missing_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        process_video(
            input_path=tmp_path / "missing.mp4",
            output_path=tmp_path / "annotated.mp4",
            events_path=tmp_path / "events.json",
            workers_path=tmp_path / "workers.json",
            metrics_path=tmp_path / "metrics.json",
            detector_name="mock",
        )

    assert not (tmp_path / "events.json").exists()


def test_detector_effective_config_discloses_only_allowed_class_thresholds() -> None:
    detector = SimpleNamespace(
        name="ppe-test",
        confidence_threshold=0.35,
        class_thresholds={"vest": 0.45, "person": 0.5, "vehicle": 0.45},
        output_classes=frozenset({"vest"}),
        absence_inference_items=frozenset(),
    )

    payload = _detector_effective_config(detector)

    assert payload["confidence_threshold"] == 0.35
    assert payload["output_classes"] == ["vest"]
    assert payload["class_thresholds"] == {"vest": 0.45}


def test_tentative_tracks_do_not_create_worker_profiles_or_safety_events(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "single-frame.mp4"
    run_dir = tmp_path / "run"
    _write_test_video(input_path, frames=1)

    process_video(
        video_id="tentative",
        input_path=input_path,
        output_path=run_dir / "annotated_video.mp4",
        events_path=run_dir / "events.json",
        workers_path=run_dir / "workers.json",
        metrics_path=run_dir / "metrics.json",
        detection_diagnostics_path=run_dir / "detection_diagnostics.json",
        detector_name="mock",
        tracker_name="simple_iou",
        enable_detection_diagnostics=True,
        diagnostic_frame=0,
    )

    workers = json.loads((run_dir / "workers.json").read_text(encoding="utf-8"))
    events = json.loads((run_dir / "events.json").read_text(encoding="utf-8"))["events"]
    diagnostics = json.loads((run_dir / "detection_diagnostics.json").read_text(encoding="utf-8"))

    assert workers["workers"] == []
    assert {event["event_type"] for event in events} == {"processing_completed"}
    assert diagnostics["frames"][0]["tentative_tracks"]
    assert diagnostics["frames"][0]["confirmed_tracks"] == []
