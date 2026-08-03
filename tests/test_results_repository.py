from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from src.storage.models import RunStatus
from src.storage.repositories import (
    InvalidIdentifierError,
    InvalidStatusTransitionError,
    LocalResultsRepository,
    UploadTooLargeError,
)


def _repository(tmp_path: Path) -> LocalResultsRepository:
    return LocalResultsRepository(
        base_dir=tmp_path / "processed" / "runs",
        uploads_dir=tmp_path / "raw" / "uploads",
    )


def _create_queued_run(repository: LocalResultsRepository, video_id: str) -> None:
    upload_path, size = repository.write_upload(
        video_id,
        ".mp4",
        io.BytesIO(b"video-bytes"),
        max_bytes=1024,
    )
    repository.create_run(
        video_id=video_id,
        original_filename="camera.mp4",
        stored_filename=upload_path.name,
        content_type="video/mp4",
        upload_size_bytes=size,
        detector="mock",
        tracker="simple_iou",
        max_frames=12,
    )


def test_repository_isolates_runs_and_applies_status_transitions(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    _create_queued_run(repository, "video_one")
    _create_queued_run(repository, "video_two")

    repository.artifact_path("video_one", "events").write_text(
        json.dumps({"events": [{"video_id": "video_one"}]}),
        encoding="utf-8",
    )
    repository.transition_status("video_one", RunStatus.PROCESSING)
    completed = repository.transition_status("video_one", RunStatus.COMPLETED, result={"events": 1})

    assert completed["status"] == "completed"
    assert completed["started_at"] is not None
    assert completed["completed_at"] is not None
    assert (
        repository.read_json_artifact("video_one", "events")["events"][0]["video_id"] == "video_one"
    )
    assert not repository.artifact_path("video_two", "events").exists()

    with pytest.raises(InvalidStatusTransitionError):
        repository.transition_status("video_one", RunStatus.PROCESSING)


def test_repository_rejects_oversize_upload_and_removes_partial_file(tmp_path: Path) -> None:
    repository = _repository(tmp_path)

    with pytest.raises(UploadTooLargeError):
        repository.write_upload(
            "video_large",
            ".mp4",
            io.BytesIO(b"12345"),
            max_bytes=4,
            chunk_size=2,
        )

    assert not repository.upload_dir("video_large").exists()


@pytest.mark.parametrize("unsafe_id", ["../escape", "/absolute", "with.dot", ""])
def test_repository_rejects_unsafe_video_ids(tmp_path: Path, unsafe_id: str) -> None:
    repository = _repository(tmp_path)

    with pytest.raises(InvalidIdentifierError):
        repository.run_dir(unsafe_id)


def test_repository_rejects_unsafe_screenshot_filename(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    _create_queued_run(repository, "video_safe")

    with pytest.raises(InvalidIdentifierError):
        repository.screenshot_path("video_safe", "../secret.jpg")


def test_repository_allows_optional_detection_diagnostics_without_requiring_it(
    tmp_path: Path,
) -> None:
    repository = _repository(tmp_path)
    _create_queued_run(repository, "video_diagnostics")
    path = repository.artifact_path("video_diagnostics", "detection_diagnostics")
    path.write_text(json.dumps({"schema_version": 1}), encoding="utf-8")

    assert repository.read_json_artifact("video_diagnostics", "detection_diagnostics") == {
        "schema_version": 1
    }
    assert repository.required_results_exist("video_diagnostics") is False


def test_incident_and_tracking_artifacts_are_run_scoped(tmp_path: Path) -> None:
    repository = _repository(tmp_path)

    assert repository.artifact_path("video_safe", "incidents") == (
        tmp_path / "processed" / "runs" / "video_safe" / "incidents.json"
    )
    assert repository.artifact_path("video_safe", "tracking_diagnostics") == (
        tmp_path / "processed" / "runs" / "video_safe" / "tracking_diagnostics.json"
    )


def test_new_run_contract_can_require_valid_incidents_json(tmp_path: Path) -> None:
    repository = _repository(tmp_path)
    run_dir = repository.run_dir("video_contract")
    run_dir.mkdir(parents=True)
    for artifact in ("events", "workers", "metrics"):
        repository.artifact_path("video_contract", artifact).write_text("{}", encoding="utf-8")

    assert repository.required_results_exist("video_contract") is True
    assert (
        repository.required_results_exist(
            "video_contract", include_incidents=True, validate_json=True
        )
        is False
    )

    repository.artifact_path("video_contract", "incidents").write_text(
        '{"incidents": []}', encoding="utf-8"
    )
    assert (
        repository.required_results_exist(
            "video_contract", include_incidents=True, validate_json=True
        )
        is True
    )

    repository.artifact_path("video_contract", "incidents").write_text("not-json", encoding="utf-8")
    assert (
        repository.required_results_exist(
            "video_contract", include_incidents=True, validate_json=True
        )
        is False
    )
