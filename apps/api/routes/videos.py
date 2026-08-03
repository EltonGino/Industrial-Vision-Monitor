from __future__ import annotations

from typing import Annotated, Literal, NoReturn

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from apps.api.schemas.video import (
    AnnotationModeName,
    DetectionDiagnosticsResponse,
    DetectorName,
    EventsResponse,
    IncidentsResponse,
    MetricsResponse,
    PersonPresetName,
    ProcessVideoResponse,
    ScreenshotsResponse,
    TrackerName,
    TrackingDiagnosticsResponse,
    VideoStatusResponse,
    WorkersResponse,
)
from apps.api.services.processing import (
    MAX_FRAMES,
    UnsupportedVideoTypeError,
    run_video_processing,
    safe_display_filename,
    store_uploaded_video,
    video_extension,
)
from apps.api.services.results import (
    ResultsNotReadyError,
    detection_diagnostics_payload,
    ensure_results_ready,
    events_payload,
    get_results_repository,
    incidents_payload,
    metrics_payload,
    screenshot_media_type,
    screenshots_payload,
    tracking_diagnostics_payload,
    video_links,
    video_summary,
    workers_payload,
)
from src.storage.repositories import (
    ArtifactNotFoundError,
    CorruptArtifactError,
    EmptyUploadError,
    InvalidIdentifierError,
    LocalResultsRepository,
    RepositoryError,
    RunNotFoundError,
    UploadTooLargeError,
)

router = APIRouter(prefix="/videos", tags=["videos"])
RepositoryDependency = Annotated[LocalResultsRepository, Depends(get_results_repository)]


@router.post("/process", response_model=ProcessVideoResponse, status_code=202)
async def process_video_endpoint(
    background_tasks: BackgroundTasks,
    repository: RepositoryDependency,
    file: Annotated[UploadFile, File(description="Video file to process")],
    detector: Annotated[DetectorName | None, Form()] = None,
    tracker: Annotated[TrackerName | None, Form()] = None,
    max_frames: Annotated[int | None, Form(ge=1, le=MAX_FRAMES)] = None,
    person_preset: Annotated[PersonPresetName | None, Form()] = None,
    person_confidence: Annotated[float | None, Form(ge=0.0, le=1.0)] = None,
    person_image_size: Annotated[int | None, Form(ge=320, le=4096)] = None,
    camera_profile: Annotated[Literal["none", "mendeley_te7"] | None, Form()] = None,
    enable_tiled_person_detection: Annotated[bool | None, Form()] = None,
    tile_size: Annotated[int | None, Form(ge=128, le=4096)] = None,
    tile_overlap: Annotated[float | None, Form(ge=0.0, le=0.9)] = None,
    enable_detection_diagnostics: Annotated[bool, Form()] = False,
    diagnostic_frame: Annotated[int | None, Form(ge=0, lt=MAX_FRAMES)] = None,
    annotation_mode: Annotated[AnnotationModeName | None, Form()] = None,
) -> ProcessVideoResponse:
    try:
        suffix = video_extension(file.filename)
    except UnsupportedVideoTypeError as exc:
        await file.close()
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    video_id = repository.generate_video_id()
    canonical_tracker = tracker.canonical if tracker is not None else None
    detector_name = detector.value if detector is not None else None
    processing_options = {
        key: value
        for key, value in {
            "person_preset": person_preset.value if person_preset is not None else None,
            "person_confidence": person_confidence,
            "person_image_size": person_image_size,
            "camera_profile": (camera_profile if camera_profile not in {None, "none"} else None),
            "enable_tiled_person_detection": enable_tiled_person_detection,
            "tile_size": tile_size,
            "tile_overlap": tile_overlap,
            "enable_detection_diagnostics": enable_detection_diagnostics or None,
            "diagnostic_frame": diagnostic_frame,
            "annotation_mode": annotation_mode.value if annotation_mode is not None else None,
        }.items()
        if value is not None
    }
    try:
        stored_path, size = await store_uploaded_video(repository, video_id, suffix, file)
        repository.create_run(
            video_id=video_id,
            original_filename=safe_display_filename(file.filename or "", suffix),
            stored_filename=stored_path.name,
            content_type=file.content_type,
            upload_size_bytes=size,
            detector=detector_name,
            tracker=canonical_tracker,
            max_frames=max_frames,
            processing_options=processing_options,
        )
    except UploadTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except EmptyUploadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, RepositoryError) as exc:
        repository.delete_upload(video_id)
        raise HTTPException(status_code=500, detail="Unable to persist the video upload") from exc
    finally:
        await file.close()

    background_tasks.add_task(
        run_video_processing,
        repository,
        video_id,
        detector_name=detector_name,
        tracker_name=canonical_tracker,
        max_frames=max_frames,
        processing_options=processing_options,
    )
    return ProcessVideoResponse(
        video_id=video_id,
        status="queued",
        links=video_links(video_id),
    )


@router.get("/{video_id}", response_model=VideoStatusResponse)
def get_video(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return video_summary(repository, video_id)
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get("/{video_id}/events", response_model=EventsResponse)
def get_video_events(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return events_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get("/{video_id}/metrics", response_model=MetricsResponse)
def get_video_metrics(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return metrics_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get(
    "/{video_id}/detection-diagnostics",
    response_model=DetectionDiagnosticsResponse,
)
def get_detection_diagnostics(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return detection_diagnostics_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get("/{video_id}/incidents", response_model=IncidentsResponse)
def get_video_incidents(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return incidents_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get(
    "/{video_id}/tracking-diagnostics",
    response_model=TrackingDiagnosticsResponse,
)
def get_tracking_diagnostics(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return tracking_diagnostics_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get("/{video_id}/workers", response_model=WorkersResponse)
def get_video_workers(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return workers_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get("/{video_id}/screenshots", response_model=ScreenshotsResponse)
def get_video_screenshots(video_id: str, repository: RepositoryDependency) -> dict[str, object]:
    try:
        return screenshots_payload(repository, video_id)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)


@router.get("/{video_id}/screenshots/{filename}", response_class=FileResponse)
def get_screenshot(video_id: str, filename: str, repository: RepositoryDependency) -> FileResponse:
    try:
        ensure_results_ready(repository, video_id)
        path = repository.screenshot_path(video_id, filename)
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)
    return FileResponse(path, media_type=screenshot_media_type(path))


@router.get("/{video_id}/annotated-video", response_class=FileResponse)
def get_annotated_video(video_id: str, repository: RepositoryDependency) -> FileResponse:
    try:
        ensure_results_ready(repository, video_id)
        path = repository.artifact_path(video_id, "annotated_video")
        if not path.is_file():
            raise ArtifactNotFoundError(f"Annotated video is not available for run {video_id}")
    except ResultsNotReadyError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RepositoryError as exc:
        _raise_repository_http_error(exc)
    return FileResponse(path, media_type="video/mp4")


def _raise_repository_http_error(exc: RepositoryError) -> NoReturn:
    if isinstance(exc, RunNotFoundError | ArtifactNotFoundError | InvalidIdentifierError):
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if isinstance(exc, CorruptArtifactError):
        raise HTTPException(status_code=500, detail="Stored run data is invalid") from exc
    raise HTTPException(status_code=500, detail="Unable to access stored run data") from exc
