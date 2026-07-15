from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.evaluation.frames import OpenCvFrameLoader, portable_path, resolve_local_path
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
    make_frame_id,
)


@dataclass(frozen=True, slots=True)
class FrameExtractionSummary:
    manifest_path: Path
    images_dir: Path
    created_drafts: int
    existing_entries: int
    total_entries: int


def extract_person_evaluation_frames(
    *,
    source_video: Path,
    frame_indexes: list[int] | tuple[int, ...],
    manifest_path: Path,
    images_dir: Path,
    root_dir: Path,
    manifest_name: str = "Local person detection evaluation",
    overwrite_images: bool = False,
    cv2_module: Any | None = None,
) -> FrameExtractionSummary:
    """Extract selected images and add empty draft entries without inventing boxes."""

    if not frame_indexes:
        raise ValueError("At least one frame index is required.")
    if any(index < 0 for index in frame_indexes):
        raise ValueError("Frame indexes must be non-negative.")
    selected_indexes = sorted(set(frame_indexes))
    source_path = resolve_local_path(source_video, root_dir)
    if not source_path.is_file():
        raise FileNotFoundError(f"Evaluation source video does not exist: {source_path}")
    stored_source = portable_path(source_path, root_dir)

    if manifest_path.is_file():
        manifest = PersonEvaluationManifest.load(manifest_path)
    else:
        manifest = PersonEvaluationManifest(name=manifest_name, frames=())
    existing_by_key = {(entry.source_video, entry.frame_index): entry for entry in manifest.frames}
    entries = list(manifest.frames)
    entry_index_by_key = {
        (entry.source_video, entry.frame_index): index
        for index, entry in enumerate(manifest.frames)
    }
    created = 0
    existing = 0
    images_dir.mkdir(parents=True, exist_ok=True)
    cv2 = cv2_module or _import_cv2()

    with OpenCvFrameLoader(root_dir, cv2_module=cv2) as loader:
        for frame_index in selected_indexes:
            key = (stored_source, frame_index)
            existing_entry = existing_by_key.get(key)
            if existing_entry is not None:
                existing += 1
                if overwrite_images:
                    source_entry = replace(existing_entry, image_path=None)
                    frame = loader.load(source_entry)
                    height, width = int(frame.shape[0]), int(frame.shape[1])
                    image_path = (
                        resolve_local_path(existing_entry.image_path, root_dir)
                        if existing_entry.image_path
                        else images_dir / f"{existing_entry.frame_id}.jpg"
                    )
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(image_path), frame):
                        raise RuntimeError(
                            f"Could not write extracted evaluation frame: {image_path}"
                        )
                    refreshed = replace(
                        existing_entry,
                        image_path=portable_path(image_path, root_dir),
                        width=width,
                        height=height,
                    )
                    entries[entry_index_by_key[key]] = refreshed
                    existing_by_key[key] = refreshed
                continue
            frame_id = make_frame_id(stored_source, frame_index)
            draft_without_image = PersonEvaluationFrame(
                frame_id=frame_id,
                source_video=stored_source,
                frame_index=frame_index,
            )
            frame = loader.load(draft_without_image)
            height, width = int(frame.shape[0]), int(frame.shape[1])
            image_path = images_dir / f"{frame_id}.jpg"
            if overwrite_images or not image_path.exists():
                if not cv2.imwrite(str(image_path), frame):
                    raise RuntimeError(f"Could not write extracted evaluation frame: {image_path}")
            entry = PersonEvaluationFrame(
                frame_id=frame_id,
                source_video=stored_source,
                frame_index=frame_index,
                annotation_status=AnnotationStatus.DRAFT,
                person_boxes=(),
                image_path=portable_path(image_path, root_dir),
                width=width,
                height=height,
            )
            entries.append(entry)
            existing_by_key[key] = entry
            entry_index_by_key[key] = len(entries) - 1
            created += 1

    updated = PersonEvaluationManifest(
        name=manifest.name,
        frames=tuple(sorted(entries, key=lambda value: (value.source_video, value.frame_index))),
        schema_version=manifest.schema_version,
        metadata=manifest.metadata,
    )
    updated.save(manifest_path)
    return FrameExtractionSummary(
        manifest_path=manifest_path,
        images_dir=images_dir,
        created_drafts=created,
        existing_entries=existing,
        total_entries=len(updated.frames),
    )


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - setup installs OpenCV
        raise RuntimeError("OpenCV is required to extract person evaluation frames.") from exc
    return cv2
