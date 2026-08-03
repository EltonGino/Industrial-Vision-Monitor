from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from src.storage.models import RunStatus

VIDEO_ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}$")
SCREENSHOT_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
VIDEO_SUFFIXES = frozenset({".avi", ".m4v", ".mkv", ".mov", ".mp4", ".webm"})


class RepositoryError(RuntimeError):
    """Base error for local result repository operations."""


class InvalidIdentifierError(RepositoryError):
    """Raised when a run ID or artifact name is unsafe."""


class RunNotFoundError(RepositoryError):
    """Raised when a requested run does not exist."""


class RunAlreadyExistsError(RepositoryError):
    """Raised when a generated run ID unexpectedly collides."""


class InvalidStatusTransitionError(RepositoryError):
    """Raised when a run lifecycle transition is invalid."""


class ArtifactNotFoundError(RepositoryError):
    """Raised when a run artifact is unavailable."""


class CorruptArtifactError(RepositoryError):
    """Raised when a persisted JSON document cannot be decoded."""


class UploadTooLargeError(RepositoryError):
    """Raised when an upload exceeds the configured byte limit."""


class EmptyUploadError(RepositoryError):
    """Raised when an uploaded file has no content."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalResultsRepository:
    """Safe local persistence for uploaded videos and per-run artifacts.

    Paths supplied by API clients are never accepted. All storage locations are
    derived from a server-generated run ID and a small artifact allowlist.
    """

    _ARTIFACT_FILENAMES = {
        "events": "events.json",
        "metrics": "metrics.json",
        "workers": "workers.json",
        "incidents": "incidents.json",
        "tracking_diagnostics": "tracking_diagnostics.json",
        "annotated_video": "annotated_video.mp4",
        "detection_diagnostics": "detection_diagnostics.json",
        "input_metadata": "input_metadata.json",
        "status": "status.json",
    }
    _ALLOWED_TRANSITIONS = {
        RunStatus.QUEUED: {RunStatus.PROCESSING, RunStatus.FAILED},
        RunStatus.PROCESSING: {RunStatus.COMPLETED, RunStatus.FAILED},
        RunStatus.COMPLETED: set(),
        RunStatus.FAILED: set(),
    }

    def __init__(
        self,
        base_dir: Path = Path("data/processed/runs"),
        uploads_dir: Path = Path("data/raw/uploads"),
    ) -> None:
        self.base_dir = Path(base_dir).resolve()
        self.uploads_dir = Path(uploads_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def generate_video_id(self) -> str:
        """Return a unique, URL-safe ID without creating client-controlled paths."""

        for _ in range(10):
            video_id = f"video_{uuid4().hex}"
            if not self.run_dir(video_id).exists() and not self.upload_dir(video_id).exists():
                return video_id
        raise RepositoryError("Unable to allocate a unique video ID")

    def run_dir(self, video_id: str) -> Path:
        return self._safe_child(self.base_dir, self._validate_video_id(video_id))

    def upload_dir(self, video_id: str) -> Path:
        return self._safe_child(self.uploads_dir, self._validate_video_id(video_id))

    def upload_path(self, video_id: str, suffix: str) -> Path:
        normalized_suffix = suffix.lower()
        if normalized_suffix not in VIDEO_SUFFIXES:
            raise InvalidIdentifierError(f"Unsupported video extension: {suffix}")
        filename = f"{self._validate_video_id(video_id)}{normalized_suffix}"
        return self._safe_child(self.upload_dir(video_id), filename)

    def stored_upload_path(self, video_id: str, filename: str) -> Path:
        """Resolve a repository-authored upload filename and reject tampered status data."""

        if Path(filename).name != filename:
            raise InvalidIdentifierError("Unsafe stored upload filename")
        expected = self.upload_path(video_id, Path(filename).suffix)
        if filename != expected.name:
            raise InvalidIdentifierError("Stored upload filename does not match its run")
        return expected

    def write_upload(
        self,
        video_id: str,
        suffix: str,
        source: BinaryIO,
        *,
        max_bytes: int,
        chunk_size: int = 1024 * 1024,
    ) -> tuple[Path, int]:
        """Stream an upload to an atomic destination while enforcing a hard size limit."""

        if max_bytes < 1:
            raise ValueError("max_bytes must be positive")
        destination = self.upload_path(video_id, suffix)
        destination.parent.mkdir(parents=True, exist_ok=False)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=".upload-", suffix=".tmp", dir=destination.parent
        )
        temporary_path = Path(temporary_name)
        size = 0
        try:
            with os.fdopen(descriptor, "wb") as handle:
                while chunk := source.read(chunk_size):
                    size += len(chunk)
                    if size > max_bytes:
                        raise UploadTooLargeError(f"Upload exceeds the {max_bytes}-byte size limit")
                    handle.write(chunk)
                if size == 0:
                    raise EmptyUploadError("Uploaded video is empty")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, destination)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            self.delete_upload(video_id)
            raise
        return destination, size

    def create_run(
        self,
        *,
        video_id: str,
        original_filename: str,
        stored_filename: str,
        content_type: str | None,
        upload_size_bytes: int,
        detector: str | None,
        tracker: str | None,
        max_frames: int | None,
        processing_options: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create an isolated run directory and persist its queued state."""

        run_dir = self.run_dir(video_id)
        with self._lock:
            try:
                run_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError as exc:
                raise RunAlreadyExistsError(f"Run already exists: {video_id}") from exc
            self.screenshots_dir(video_id).mkdir()
            self.logs_dir(video_id).mkdir()
            now = _utc_now()
            metadata = {
                "video_id": video_id,
                "original_filename": original_filename,
                "stored_filename": stored_filename,
                "content_type": content_type,
                "upload_size_bytes": upload_size_bytes,
                "detector": detector,
                "tracker": tracker,
                "max_frames": max_frames,
                "processing_options": dict(processing_options or {}),
                "created_at": now,
            }
            status = {
                **metadata,
                "status": RunStatus.QUEUED.value,
                "updated_at": now,
                "started_at": None,
                "completed_at": None,
                "error": None,
                "result": None,
            }
            try:
                self._write_json_atomic(self.artifact_path(video_id, "input_metadata"), metadata)
                self._write_json_atomic(self.status_path(video_id), status)
            except Exception:
                shutil.rmtree(run_dir, ignore_errors=True)
                raise
            return status

    def read_status(self, video_id: str) -> dict[str, Any]:
        path = self.status_path(video_id)
        if not path.is_file():
            raise RunNotFoundError(f"Run not found: {video_id}")
        return self._read_json(path)

    def transition_status(
        self,
        video_id: str,
        status: RunStatus,
        *,
        error: str | None = None,
        result: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically apply a valid run lifecycle transition."""

        with self._lock:
            payload = self.read_status(video_id)
            try:
                current = RunStatus(payload["status"])
            except (KeyError, ValueError) as exc:
                raise CorruptArtifactError(f"Invalid status document for run {video_id}") from exc
            if status not in self._ALLOWED_TRANSITIONS[current]:
                raise InvalidStatusTransitionError(
                    f"Cannot transition run {video_id} from {current.value} to {status.value}"
                )

            now = _utc_now()
            payload["status"] = status.value
            payload["updated_at"] = now
            if status is RunStatus.PROCESSING:
                payload["started_at"] = now
                payload["error"] = None
            elif status in {RunStatus.COMPLETED, RunStatus.FAILED}:
                payload["completed_at"] = now
                payload["error"] = error if status is RunStatus.FAILED else None
                payload["result"] = dict(result) if result is not None else None
            self._write_json_atomic(self.status_path(video_id), payload)
            return payload

    def status_path(self, video_id: str) -> Path:
        return self.artifact_path(video_id, "status")

    def artifact_path(self, video_id: str, artifact: str) -> Path:
        try:
            filename = self._ARTIFACT_FILENAMES[artifact]
        except KeyError as exc:
            raise InvalidIdentifierError(f"Unknown artifact: {artifact}") from exc
        return self._safe_child(self.run_dir(video_id), filename)

    def read_json_artifact(self, video_id: str, artifact: str) -> dict[str, Any]:
        path = self.artifact_path(video_id, artifact)
        if not path.is_file():
            raise ArtifactNotFoundError(f"{artifact} is not available for run {video_id}")
        return self._read_json(path)

    def screenshots_dir(self, video_id: str) -> Path:
        return self._safe_child(self.run_dir(video_id), "screenshots")

    def logs_dir(self, video_id: str) -> Path:
        return self._safe_child(self.run_dir(video_id), "logs")

    def processing_log_path(self, video_id: str) -> Path:
        return self._safe_child(self.logs_dir(video_id), "processing.log")

    def write_processing_log(self, video_id: str, content: str) -> None:
        path = self.processing_log_path(video_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def list_screenshots(self, video_id: str) -> list[Path]:
        directory = self.screenshots_dir(video_id)
        if not directory.is_dir():
            return []
        screenshots: list[Path] = []
        for candidate in directory.iterdir():
            if candidate.suffix.lower() not in SCREENSHOT_SUFFIXES:
                continue
            try:
                path = self._safe_child(directory, candidate.name)
            except InvalidIdentifierError:
                continue
            if path.is_file():
                screenshots.append(path)
        return sorted(screenshots)

    def screenshot_path(self, video_id: str, filename: str) -> Path:
        if Path(filename).name != filename or filename in {"", ".", ".."}:
            raise InvalidIdentifierError("Unsafe screenshot filename")
        if Path(filename).suffix.lower() not in SCREENSHOT_SUFFIXES:
            raise InvalidIdentifierError("Unsupported screenshot extension")
        path = self._safe_child(self.screenshots_dir(video_id), filename)
        if not path.is_file():
            raise ArtifactNotFoundError(
                f"Screenshot {filename} is not available for run {video_id}"
            )
        return path

    def required_results_exist(
        self,
        video_id: str,
        *,
        include_incidents: bool = False,
        validate_json: bool = False,
    ) -> bool:
        """Check the run contract while keeping pre-incident runs compatible.

        New processing calls opt into the incident artifact and JSON decoding.
        Historical callers retain the original three-artifact presence check.
        """

        artifacts = ["events", "workers", "metrics"]
        if include_incidents:
            artifacts.append("incidents")
        if not all(self.artifact_path(video_id, name).is_file() for name in artifacts):
            return False
        if not validate_json:
            return True
        try:
            for artifact in artifacts:
                self.read_json_artifact(video_id, artifact)
        except RepositoryError:
            return False
        return True

    def delete_upload(self, video_id: str) -> None:
        directory = self.upload_dir(video_id)
        if directory.exists():
            shutil.rmtree(directory)

    @staticmethod
    def _validate_video_id(video_id: str) -> str:
        if not VIDEO_ID_PATTERN.fullmatch(video_id):
            raise InvalidIdentifierError("Invalid video ID")
        return video_id

    @staticmethod
    def _safe_child(root: Path, *parts: str) -> Path:
        resolved_root = root.resolve()
        candidate = resolved_root.joinpath(*parts).resolve()
        try:
            candidate.relative_to(resolved_root)
        except ValueError as exc:
            raise InvalidIdentifierError("Path escapes its storage root") from exc
        return candidate

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            raise CorruptArtifactError(f"Unable to read JSON artifact: {path.name}") from exc
        if not isinstance(payload, dict):
            raise CorruptArtifactError(f"Expected a JSON object in {path.name}")
        return payload

    @staticmethod
    def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{path.name}-", suffix=".tmp", dir=path.parent
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_path, path)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise
