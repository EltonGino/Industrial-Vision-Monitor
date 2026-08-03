from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import quote

from apps.api.schemas.video import VideoLinks
from src.storage.models import RunStatus
from src.storage.repositories import LocalResultsRepository
from src.utils.paths import project_path


class ResultsNotReadyError(RuntimeError):
    def __init__(self, status: str, error: str | None = None) -> None:
        self.status = status
        self.error = error
        detail = f"Run results are unavailable while status is {status}"
        if error:
            detail = f"{detail}: {error}"
        super().__init__(detail)


_repository = LocalResultsRepository(
    base_dir=project_path("data", "processed", "runs"),
    uploads_dir=project_path("data", "raw", "uploads"),
)


def get_results_repository() -> LocalResultsRepository:
    """FastAPI dependency for the server's local results repository."""

    return _repository


def video_links(video_id: str) -> VideoLinks:
    base = f"/videos/{video_id}"
    return VideoLinks(
        self=base,
        events=f"{base}/events",
        workers=f"{base}/workers",
        metrics=f"{base}/metrics",
        screenshots=f"{base}/screenshots",
        annotated_video=f"{base}/annotated-video",
        detection_diagnostics=f"{base}/detection-diagnostics",
        incidents=f"{base}/incidents",
        tracking_diagnostics=f"{base}/tracking-diagnostics",
    )


def video_summary(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    status = repository.read_status(video_id)
    public_fields = {
        "video_id",
        "status",
        "original_filename",
        "detector",
        "tracker",
        "max_frames",
        "processing_options",
        "upload_size_bytes",
        "created_at",
        "updated_at",
        "started_at",
        "completed_at",
        "error",
        "result",
    }
    return {
        **{key: value for key, value in status.items() if key in public_fields},
        "links": video_links(video_id).model_dump(),
    }


def events_payload(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    return repository.read_json_artifact(video_id, "events")


def workers_payload(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    return repository.read_json_artifact(video_id, "workers")


def metrics_payload(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    return repository.read_json_artifact(video_id, "metrics")


def detection_diagnostics_payload(
    repository: LocalResultsRepository, video_id: str
) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    return repository.read_json_artifact(video_id, "detection_diagnostics")


def incidents_payload(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    return repository.read_json_artifact(video_id, "incidents")


def tracking_diagnostics_payload(
    repository: LocalResultsRepository, video_id: str
) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    return repository.read_json_artifact(video_id, "tracking_diagnostics")


def screenshots_payload(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    ensure_results_ready(repository, video_id)
    events_by_filename = _events_by_screenshot_filename(repository, video_id)
    screenshots = []
    for path in repository.list_screenshots(video_id):
        event = events_by_filename.get(path.name, {})
        screenshots.append(
            {
                "filename": path.name,
                "event_id": event.get("event_id") or path.stem,
                "event_type": event.get("event_type"),
                "track_id": event.get("track_id"),
                "severity": event.get("severity"),
                "frame": event.get("frame"),
                "time_seconds": event.get("time_seconds"),
                "url": f"/videos/{video_id}/screenshots/{quote(path.name)}",
                "size_bytes": path.stat().st_size,
            }
        )
    return {"video_id": video_id, "screenshots": screenshots}


def ensure_results_ready(repository: LocalResultsRepository, video_id: str) -> dict[str, Any]:
    status = repository.read_status(video_id)
    state = status.get("status")
    if state != RunStatus.COMPLETED.value:
        raise ResultsNotReadyError(str(state), status.get("error"))
    return status


def _events_by_screenshot_filename(
    repository: LocalResultsRepository, video_id: str
) -> dict[str, dict[str, Any]]:
    try:
        payload = repository.read_json_artifact(video_id, "events")
    except Exception:
        return {}
    indexed: dict[str, dict[str, Any]] = {}
    events = payload.get("events", [])
    if not isinstance(events, list):
        return indexed
    for event in events:
        if not isinstance(event, dict):
            continue
        screenshot_path = event.get("screenshot_path")
        if isinstance(screenshot_path, str) and screenshot_path:
            filename = screenshot_path.replace("\\", "/").rsplit("/", 1)[-1]
            indexed[filename] = event
        event_id = event.get("event_id")
        if isinstance(event_id, str):
            for suffix in (".jpg", ".jpeg", ".png", ".webp"):
                indexed.setdefault(f"{event_id}{suffix}", event)
    return indexed


def screenshot_media_type(path: Path) -> str:
    return {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }[path.suffix.lower()]
