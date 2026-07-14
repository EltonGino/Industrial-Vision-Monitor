from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.video.process_video import process_video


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

    assert result["frames"] == 20
    assert metrics["total_frames"] == metrics["processed_frames"] == 20
    assert workers["video_id"] == "integration"
    assert any(event["event_type"] == "missing_vest" for event in events)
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
