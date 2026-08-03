from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.evaluation.frames import (
    OpenCvFrameLoader,
    portable_path,
    resolve_local_path,
    sha256_file,
)
from src.evaluation.manifest import AnnotationStatus, PersonEvaluationFrame, make_frame_id
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
)


@dataclass(frozen=True, slots=True)
class PPEFrameExtractionSummary:
    manifest_path: Path
    images_dir: Path
    source_sha256: str
    split: DatasetSplit
    group_id: str
    created_drafts: int
    existing_entries: int
    total_entries: int


def extract_ppe_evaluation_frames(
    *,
    source_video: Path,
    frame_indexes: list[int] | tuple[int, ...],
    split: DatasetSplit,
    group_id: str,
    manifest_path: Path,
    images_dir: Path,
    root_dir: Path,
    manifest_name: str = "Local PPE evaluation",
    overwrite_images: bool = False,
    cv2_module: Any | None = None,
) -> PPEFrameExtractionSummary:
    """Extract selected images as PPE drafts without inventing workers or evidence."""

    if not frame_indexes:
        raise ValueError("At least one frame index is required.")
    if any(index < 0 for index in frame_indexes):
        raise ValueError("Frame indexes must be non-negative.")
    if not group_id.strip():
        raise ValueError("group_id must not be empty.")
    selected_indexes = sorted(set(frame_indexes))
    source_path = resolve_local_path(source_video, root_dir)
    if not source_path.is_file():
        raise FileNotFoundError(f"Evaluation source video does not exist: {source_path}")
    stored_source = portable_path(source_path, root_dir)
    source_sha256 = sha256_file(source_path)

    if manifest_path.is_file():
        manifest = PPEEvaluationManifest.load(manifest_path)
    else:
        manifest = PPEEvaluationManifest(
            name=manifest_name,
            annotation_status=AnnotationStatus.DRAFT,
            frames=(),
        )

    entries = list(manifest.frames)
    existing_by_content = {
        ((entry.source_sha256 or entry.source_video), entry.frame_index): index
        for index, entry in enumerate(entries)
    }
    created = 0
    existing = 0
    review_invalidated = False
    images_dir.mkdir(parents=True, exist_ok=True)
    cv2 = cv2_module or _import_cv2()

    with OpenCvFrameLoader(root_dir, cv2_module=cv2) as loader:
        for frame_index in selected_indexes:
            content_key = (source_sha256, frame_index)
            existing_index = existing_by_content.get(content_key)
            if existing_index is not None:
                entry = entries[existing_index]
                if entry.split is not split or entry.group_id != group_id:
                    raise ValueError(
                        f"Frame {frame_index} from this source already belongs to split "
                        f"'{entry.split.value}' and group '{entry.group_id}'."
                    )
                existing += 1
                if overwrite_images:
                    frame = loader.load(
                        PersonEvaluationFrame(
                            frame_id=entry.frame_id,
                            source_video=entry.source_video,
                            frame_index=entry.frame_index,
                        )
                    )
                    height, width = int(frame.shape[0]), int(frame.shape[1])
                    image_path = resolve_local_path(entry.image_path, root_dir)
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(image_path), frame):
                        raise RuntimeError(
                            f"Could not write extracted PPE evaluation frame: {image_path}"
                        )
                    image_sha256 = sha256_file(image_path)
                    changed = entry.image_sha256 != image_sha256
                    entries[existing_index] = replace(
                        entry,
                        width=width,
                        height=height,
                        image_sha256=image_sha256,
                        annotation_status=(
                            AnnotationStatus.DRAFT if changed else entry.annotation_status
                        ),
                    )
                    review_invalidated = review_invalidated or changed
                continue

            frame_id = make_frame_id(stored_source, frame_index)
            source_reference = PersonEvaluationFrame(
                frame_id=frame_id,
                source_video=stored_source,
                frame_index=frame_index,
            )
            frame = loader.load(source_reference)
            height, width = int(frame.shape[0]), int(frame.shape[1])
            image_path = images_dir / f"{frame_id}.jpg"
            if overwrite_images or not image_path.exists():
                if not cv2.imwrite(str(image_path), frame):
                    raise RuntimeError(
                        f"Could not write extracted PPE evaluation frame: {image_path}"
                    )
            entry = PPEEvaluationFrame(
                frame_id=frame_id,
                annotation_status=AnnotationStatus.DRAFT,
                split=split,
                group_id=group_id,
                source_video=stored_source,
                source_sha256=source_sha256,
                frame_index=frame_index,
                image_path=portable_path(image_path, root_dir),
                image_sha256=sha256_file(image_path),
                width=width,
                height=height,
                workers=(),
                ppe_evidence=(),
            )
            entries.append(entry)
            existing_by_content[content_key] = len(entries) - 1
            created += 1

    updated = PPEEvaluationManifest(
        name=manifest.name,
        annotation_status=(
            AnnotationStatus.DRAFT if created or review_invalidated else manifest.annotation_status
        ),
        frames=tuple(
            sorted(
                entries,
                key=lambda value: (
                    value.split.value,
                    value.group_id,
                    value.source_video,
                    value.frame_index,
                ),
            )
        ),
        schema_version=manifest.schema_version,
        metadata=manifest.metadata,
    )
    updated.save(manifest_path)
    return PPEFrameExtractionSummary(
        manifest_path=manifest_path,
        images_dir=images_dir,
        source_sha256=source_sha256,
        split=split,
        group_id=group_id,
        created_drafts=created,
        existing_entries=existing,
        total_entries=len(updated.frames),
    )


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - setup installs OpenCV
        raise RuntimeError("OpenCV is required to extract PPE evaluation frames.") from exc
    return cv2
