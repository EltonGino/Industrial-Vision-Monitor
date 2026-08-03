from __future__ import annotations

import io
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from apps.api.main import app
from apps.api.services import processing
from apps.api.services.results import get_results_repository
from src.storage.models import RunStatus
from src.storage.repositories import LocalResultsRepository


@pytest.fixture
def repository(tmp_path: Path) -> LocalResultsRepository:
    return LocalResultsRepository(
        base_dir=tmp_path / "processed" / "runs",
        uploads_dir=tmp_path / "raw" / "uploads",
    )


@pytest.fixture
def client(repository: LocalResultsRepository) -> Iterator[TestClient]:
    app.dependency_overrides[get_results_repository] = lambda: repository
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _successful_background_task(
    repository: LocalResultsRepository,
    video_id: str,
    **options: object,
) -> None:
    repository.transition_status(video_id, RunStatus.PROCESSING)
    screenshot = repository.screenshots_dir(video_id) / "evt_000001.jpg"
    screenshot.write_bytes(b"jpeg-content")
    _write_json(
        repository.artifact_path(video_id, "events"),
        {
            "events": [
                {
                    "event_id": "evt_000001",
                    "video_id": video_id,
                    "event_type": "missing_helmet",
                    "track_id": 7,
                    "severity": "high",
                    "frame": 8,
                    "time_seconds": 0.5,
                    "screenshot_path": str(screenshot),
                }
            ]
        },
    )
    _write_json(repository.artifact_path(video_id, "workers"), {"workers": []})
    _write_json(repository.artifact_path(video_id, "metrics"), {"video_id": video_id})
    processing_options = options.get("processing_options")
    diagnostics_enabled = (
        isinstance(processing_options, dict)
        and processing_options.get("enable_detection_diagnostics") is True
    )
    if diagnostics_enabled:
        _write_json(
            repository.artifact_path(video_id, "detection_diagnostics"),
            {"schema_version": 1, "video_id": video_id, "frames": []},
        )
    repository.artifact_path(video_id, "annotated_video").write_bytes(b"mp4-content")
    repository.transition_status(
        video_id,
        RunStatus.COMPLETED,
        result={"events": 1, "workers": 0},
    )


def test_upload_enqueues_isolated_run_and_serves_its_artifacts(
    client: TestClient,
    repository: LocalResultsRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("apps.api.routes.videos.run_video_processing", _successful_background_task)

    response = client.post(
        "/videos/process",
        files={"file": ("../../camera.MP4", b"video-content", "video/mp4")},
        data={"detector": "mock", "tracker": "iou", "max_frames": "3"},
    )

    assert response.status_code == 202
    accepted = response.json()
    video_id = accepted["video_id"]
    assert accepted["status"] == "queued"
    assert accepted["links"]["screenshots"] == f"/videos/{video_id}/screenshots"
    assert accepted["links"]["detection_diagnostics"] == f"/videos/{video_id}/detection-diagnostics"
    assert accepted["links"]["incidents"] == f"/videos/{video_id}/incidents"
    assert accepted["links"]["tracking_diagnostics"] == (f"/videos/{video_id}/tracking-diagnostics")
    assert repository.upload_path(video_id, ".mp4").read_bytes() == b"video-content"

    summary = client.get(f"/videos/{video_id}")
    assert summary.status_code == 200
    assert summary.json()["status"] == "completed"
    assert summary.json()["original_filename"] == "camera.MP4"
    assert summary.json()["tracker"] == "simple_iou"

    events = client.get(f"/videos/{video_id}/events")
    assert events.status_code == 200
    assert events.json()["events"][0]["video_id"] == video_id
    assert client.get(f"/videos/{video_id}/workers").json() == {"workers": []}
    assert client.get(f"/videos/{video_id}/metrics").json() == {"video_id": video_id}

    screenshots = client.get(f"/videos/{video_id}/screenshots")
    assert screenshots.status_code == 200
    screenshot = screenshots.json()["screenshots"][0]
    assert screenshot["event_id"] == "evt_000001"
    assert screenshot["url"] == f"/videos/{video_id}/screenshots/evt_000001.jpg"
    assert client.get(screenshot["url"]).content == b"jpeg-content"
    assert client.get(f"/videos/{video_id}/annotated-video").content == b"mp4-content"
    assert client.get(f"/videos/{video_id}/detection-diagnostics").status_code == 404
    assert client.get(f"/videos/{video_id}/incidents").status_code == 404
    assert client.get(f"/videos/{video_id}/tracking-diagnostics").status_code == 404

    assert client.get("/videos/another_run/events").status_code == 404


def test_result_routes_return_conflict_while_run_is_queued(
    client: TestClient, repository: LocalResultsRepository
) -> None:
    upload_path, size = repository.write_upload(
        "video_queued", ".mp4", io.BytesIO(b"video"), max_bytes=100
    )
    repository.create_run(
        video_id="video_queued",
        original_filename="queued.mp4",
        stored_filename=upload_path.name,
        content_type="video/mp4",
        upload_size_bytes=size,
        detector=None,
        tracker=None,
        max_frames=None,
    )

    assert client.get("/videos/video_queued").json()["status"] == "queued"
    assert client.get("/videos/video_queued/events").status_code == 409
    assert client.get("/videos/video_queued/annotated-video").status_code == 409


def test_upload_rejects_unsupported_extension(client: TestClient) -> None:
    response = client.post(
        "/videos/process",
        files={"file": ("notes.txt", b"not-video", "text/plain")},
    )

    assert response.status_code == 415


def test_background_service_passes_run_options_and_marks_completion(
    repository: LocalResultsRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_id = "video_service"
    upload_path, size = repository.write_upload(
        video_id, ".mp4", io.BytesIO(b"video"), max_bytes=100
    )
    repository.create_run(
        video_id=video_id,
        original_filename="service.mp4",
        stored_filename=upload_path.name,
        content_type="video/mp4",
        upload_size_bytes=size,
        detector="yolo",
        tracker="bytetrack",
        max_frames=2,
    )
    received: dict[str, Any] = {}

    def fake_pipeline(**kwargs: Any) -> dict[str, object]:
        received.update(kwargs)
        _write_json(kwargs["events_path"], {"events": []})
        _write_json(kwargs["workers_path"], {"workers": []})
        _write_json(kwargs["metrics_path"], {"video_id": kwargs["video_id"]})
        _write_json(
            kwargs["incidents_path"],
            {
                "schema_version": 1,
                "video_id": kwargs["video_id"],
                "raw_event_count": 0,
                "incidents": [],
            },
        )
        _write_json(
            kwargs["tracking_diagnostics_path"],
            {"video_id": kwargs["video_id"], "tracking_quality": {}},
        )
        return {"events": 0, "workers": 0, "incidents": 0}

    monkeypatch.setattr(processing, "process_video", fake_pipeline)
    processing.run_video_processing(
        repository,
        video_id,
        detector_name="yolo",
        tracker_name="bytetrack",
        max_frames=2,
        processing_options={
            "person_preset": "accuracy",
            "camera_profile": "mendeley_te7",
            "person_confidence": 0.12,
            "enable_tiled_person_detection": True,
        },
    )

    assert repository.read_status(video_id)["status"] == "completed"
    assert received["video_id"] == video_id
    assert received["detector_name"] == "yolo"
    assert received["tracker_name"] == "bytetrack"
    assert received["screenshots_dir"] == repository.screenshots_dir(video_id)
    assert received["incidents_path"] == repository.artifact_path(video_id, "incidents")
    assert received["tracking_diagnostics_path"] == repository.artifact_path(
        video_id, "tracking_diagnostics"
    )
    assert received["person_preset"] == "accuracy"
    assert received["camera_profile"] == "mendeley_te7"
    assert received["person_confidence"] == 0.12
    assert received["enable_tiled_person_detection"] is True
    result = repository.read_status(video_id)["result"]
    assert result["incidents_available"] is True
    assert result["tracking_diagnostics_available"] is True


def test_api_accepts_optional_person_controls_and_persists_them(
    client: TestClient,
    repository: LocalResultsRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("apps.api.routes.videos.run_video_processing", _successful_background_task)

    response = client.post(
        "/videos/process",
        files={"file": ("camera.mp4", b"video-content", "video/mp4")},
        data={
            "detector": "yolo",
            "person_preset": "accuracy",
            "camera_profile": "mendeley_te7",
            "person_confidence": "0.12",
            "person_image_size": "1280",
            "enable_tiled_person_detection": "true",
            "tile_size": "640",
            "tile_overlap": "0.2",
            "enable_detection_diagnostics": "true",
            "diagnostic_frame": "7",
        },
    )

    assert response.status_code == 202
    summary = client.get(f"/videos/{response.json()['video_id']}").json()
    assert summary["processing_options"] == {
        "person_preset": "accuracy",
        "camera_profile": "mendeley_te7",
        "person_confidence": 0.12,
        "person_image_size": 1280,
        "enable_tiled_person_detection": True,
        "tile_size": 640,
        "tile_overlap": 0.2,
        "enable_detection_diagnostics": True,
        "diagnostic_frame": 7,
    }
    diagnostics = client.get(f"/videos/{response.json()['video_id']}/detection-diagnostics")
    assert diagnostics.status_code == 200
    assert diagnostics.json()["schema_version"] == 1


def test_incidents_route_validates_and_serves_run_scoped_artifact(
    client: TestClient,
    repository: LocalResultsRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("apps.api.routes.videos.run_video_processing", _successful_background_task)
    response = client.post(
        "/videos/process",
        files={"file": ("camera.mp4", b"video-content", "video/mp4")},
        data={"annotation_mode": "diagnostic"},
    )
    video_id = response.json()["video_id"]
    _write_json(
        repository.artifact_path(video_id, "incidents"),
        {
            "video_id": video_id,
            "incidents": [
                {
                    "incident_id": "inc_000001",
                    "incident_type": "missing_ppe",
                    "severity": "high",
                    "state": "active",
                    "track_id": 4,
                    "ppe_item": "vest",
                    "start_frame": 8,
                    "start_time_seconds": 0.8,
                    "event_count": 1,
                    "representative_screenshot_ids": ["evt_000001"],
                    "raw_event_ids": ["evt_000001"],
                }
            ],
        },
    )

    incidents = client.get(f"/videos/{video_id}/incidents")

    assert incidents.status_code == 200
    assert incidents.json()["incidents"][0]["ppe_item"] == "vest"
    assert client.get("/videos/another_run/incidents").status_code == 404
    assert client.get(f"/videos/{video_id}").json()["processing_options"] == {
        "annotation_mode": "diagnostic"
    }


def test_incidents_route_returns_conflict_while_run_is_queued(
    client: TestClient, repository: LocalResultsRepository
) -> None:
    upload_path, size = repository.write_upload(
        "video_incidents_queued", ".mp4", io.BytesIO(b"video"), max_bytes=100
    )
    repository.create_run(
        video_id="video_incidents_queued",
        original_filename="queued.mp4",
        stored_filename=upload_path.name,
        content_type="video/mp4",
        upload_size_bytes=size,
        detector=None,
        tracker=None,
        max_frames=None,
    )

    assert client.get("/videos/video_incidents_queued/incidents").status_code == 409


def test_api_rejects_invalid_person_control_bounds(client: TestClient) -> None:
    response = client.post(
        "/videos/process",
        files={"file": ("camera.mp4", b"video-content", "video/mp4")},
        data={"person_preset": "accuracy", "tile_overlap": "1.0"},
    )

    assert response.status_code == 422


def test_api_omits_disabled_camera_profile(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("apps.api.routes.videos.run_video_processing", _successful_background_task)

    response = client.post(
        "/videos/process",
        files={"file": ("camera.mp4", b"video-content", "video/mp4")},
        data={"camera_profile": "none"},
    )

    assert response.status_code == 202
    summary = client.get(f"/videos/{response.json()['video_id']}").json()
    assert "camera_profile" not in summary["processing_options"]


def test_api_rejects_unknown_camera_profile(client: TestClient) -> None:
    response = client.post(
        "/videos/process",
        files={"file": ("camera.mp4", b"video-content", "video/mp4")},
        data={"camera_profile": "another_camera"},
    )

    assert response.status_code == 422


def test_background_service_marks_failure_truthfully(
    client: TestClient,
    repository: LocalResultsRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_id = "video_failure"
    upload_path, size = repository.write_upload(
        video_id, ".mp4", io.BytesIO(b"video"), max_bytes=100
    )
    repository.create_run(
        video_id=video_id,
        original_filename="failure.mp4",
        stored_filename=upload_path.name,
        content_type="video/mp4",
        upload_size_bytes=size,
        detector=None,
        tracker=None,
        max_frames=None,
    )

    def failed_pipeline(**_: Any) -> dict[str, object]:
        raise RuntimeError("test pipeline error")

    monkeypatch.setattr(processing, "process_video", failed_pipeline)
    processing.run_video_processing(
        repository,
        video_id,
        detector_name=None,
        tracker_name=None,
        max_frames=None,
    )

    status = repository.read_status(video_id)
    assert status["status"] == "failed"
    assert "test pipeline error" in status["error"]
    assert "RuntimeError" in repository.processing_log_path(video_id).read_text(encoding="utf-8")
    assert client.get(f"/videos/{video_id}").json()["status"] == "failed"
    assert client.get(f"/videos/{video_id}/events").status_code == 409


def test_background_service_rejects_invalid_incident_artifact(
    repository: LocalResultsRepository,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    video_id = "video_invalid_incidents"
    upload_path, size = repository.write_upload(
        video_id, ".mp4", io.BytesIO(b"video"), max_bytes=100
    )
    repository.create_run(
        video_id=video_id,
        original_filename="invalid.mp4",
        stored_filename=upload_path.name,
        content_type="video/mp4",
        upload_size_bytes=size,
        detector=None,
        tracker=None,
        max_frames=None,
    )

    def invalid_pipeline(**kwargs: Any) -> dict[str, object]:
        _write_json(kwargs["events_path"], {"events": []})
        _write_json(kwargs["workers_path"], {"workers": []})
        _write_json(kwargs["metrics_path"], {"video_id": video_id})
        _write_json(
            kwargs["incidents_path"],
            {
                "schema_version": 1,
                "video_id": video_id,
                "raw_event_count": 1,
                "incidents": [{"incident_id": "incomplete"}],
            },
        )
        return {"events": 0, "workers": 0, "incidents": 1}

    monkeypatch.setattr(processing, "process_video", invalid_pipeline)
    processing.run_video_processing(
        repository,
        video_id,
        detector_name=None,
        tracker_name=None,
        max_frames=None,
    )

    status = repository.read_status(video_id)
    assert status["status"] == "failed"
    assert "ValidationError" in status["error"]
