from __future__ import annotations

import re
import traceback
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from starlette.concurrency import run_in_threadpool

from src.incidents import IncidentsArtifact
from src.storage.models import RunStatus
from src.storage.repositories import VIDEO_SUFFIXES, LocalResultsRepository
from src.utils.config import load_app_config
from src.video.process_video import process_video

MAX_UPLOAD_BYTES = load_app_config().max_upload_mb * 1024 * 1024
MAX_FRAMES = 1_000_000


class UnsupportedVideoTypeError(ValueError):
    pass


def video_extension(filename: str | None) -> str:
    if not filename:
        raise UnsupportedVideoTypeError("The upload must include a filename")
    normalized = filename.replace("\\", "/").rsplit("/", 1)[-1]
    suffix = Path(normalized).suffix.lower()
    if suffix not in VIDEO_SUFFIXES:
        supported = ", ".join(sorted(VIDEO_SUFFIXES))
        raise UnsupportedVideoTypeError(
            f"Unsupported video extension; expected one of: {supported}"
        )
    return suffix


def safe_display_filename(filename: str, suffix: str) -> str:
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^a-zA-Z0-9._ -]+", "_", basename).strip(" .")
    if not cleaned:
        return f"upload{suffix}"
    return cleaned[-255:]


async def store_uploaded_video(
    repository: LocalResultsRepository,
    video_id: str,
    suffix: str,
    upload: UploadFile,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> tuple[Path, int]:
    """Persist UploadFile's spooled stream without loading it into application memory."""

    await upload.seek(0)
    return await run_in_threadpool(
        repository.write_upload,
        video_id,
        suffix,
        upload.file,
        max_bytes=max_bytes,
    )


def run_video_processing(
    repository: LocalResultsRepository,
    video_id: str,
    *,
    detector_name: str | None,
    tracker_name: str | None,
    max_frames: int | None,
    processing_options: Mapping[str, Any] | None = None,
) -> None:
    """Background task that owns truthful processing lifecycle transitions."""

    repository.transition_status(video_id, RunStatus.PROCESSING)
    try:
        status = repository.read_status(video_id)
        input_path = repository.stored_upload_path(video_id, status["stored_filename"])
        kwargs: dict[str, Any] = {
            "video_id": video_id,
            "input_path": input_path,
            "output_path": repository.artifact_path(video_id, "annotated_video"),
            "events_path": repository.artifact_path(video_id, "events"),
            "workers_path": repository.artifact_path(video_id, "workers"),
            "metrics_path": repository.artifact_path(video_id, "metrics"),
            "incidents_path": repository.artifact_path(video_id, "incidents"),
            "tracking_diagnostics_path": repository.artifact_path(video_id, "tracking_diagnostics"),
            "detection_diagnostics_path": repository.artifact_path(
                video_id, "detection_diagnostics"
            ),
            "screenshots_dir": repository.screenshots_dir(video_id),
            "log_path": repository.processing_log_path(video_id),
            "max_frames": max_frames,
        }
        if detector_name is not None:
            kwargs["detector_name"] = detector_name
        if tracker_name is not None:
            kwargs["tracker_name"] = tracker_name
        kwargs.update(processing_options or {})

        pipeline_result = process_video(**kwargs)
        if not repository.required_results_exist(
            video_id,
            include_incidents=True,
            validate_json=True,
        ):
            raise RuntimeError("Processing returned without all required JSON artifacts")
        IncidentsArtifact.model_validate(
            repository.read_json_artifact(video_id, "incidents")
        )
        result = {
            "events": int(pipeline_result.get("events", 0)),
            "workers": int(pipeline_result.get("workers", 0)),
            "incidents": int(pipeline_result.get("incidents", 0)),
            "incidents_available": True,
            "annotated_video_available": repository.artifact_path(
                video_id, "annotated_video"
            ).is_file(),
            "screenshots": len(repository.list_screenshots(video_id)),
            "detection_diagnostics_available": repository.artifact_path(
                video_id, "detection_diagnostics"
            ).is_file(),
            "tracking_diagnostics_available": repository.artifact_path(
                video_id, "tracking_diagnostics"
            ).is_file(),
        }
        repository.transition_status(video_id, RunStatus.COMPLETED, result=result)
    except Exception as exc:
        try:
            repository.write_processing_log(video_id, traceback.format_exc())
        except OSError:
            pass
        error = f"{type(exc).__name__}: {exc}"[:1000]
        repository.transition_status(video_id, RunStatus.FAILED, error=error)
