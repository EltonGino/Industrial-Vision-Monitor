from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any

PERSON_MANIFEST_SCHEMA_VERSION = "1.0"


class AnnotationStatus(str, Enum):
    DRAFT = "draft"
    COMPLETE = "complete"


@dataclass(frozen=True, slots=True)
class PersonBox:
    """A manually supplied person box in xyxy pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if not all(isfinite(value) for value in (self.x1, self.y1, self.x2, self.y2)):
            raise ValueError("Person box coordinates must be finite.")
        if min(self.x1, self.y1, self.x2, self.y2) < 0:
            raise ValueError("Person box coordinates must be non-negative.")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Person boxes must have positive width and height.")

    @classmethod
    def from_sequence(cls, value: object) -> PersonBox:
        if not isinstance(value, list | tuple) or len(value) != 4:
            raise ValueError("Each person box must be a four-value xyxy array.")
        try:
            return cls(*(float(coordinate) for coordinate in value))
        except (TypeError, ValueError) as exc:
            raise ValueError("Person box coordinates must be numeric.") from exc

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]

    @property
    def height(self) -> float:
        return self.y2 - self.y1


@dataclass(frozen=True, slots=True)
class PersonEvaluationFrame:
    frame_id: str
    source_video: str
    frame_index: int
    annotation_status: AnnotationStatus = AnnotationStatus.DRAFT
    person_boxes: tuple[PersonBox, ...] = ()
    image_path: str | None = None
    width: int | None = None
    height: int | None = None

    def __post_init__(self) -> None:
        if not self.frame_id.strip():
            raise ValueError("frame_id must not be empty.")
        if not self.source_video.strip():
            raise ValueError("source_video must not be empty.")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative.")
        if (self.width is None) != (self.height is None):
            raise ValueError("Frame width and height must either both be set or both be omitted.")
        if self.width is not None and (self.width < 1 or self.height is None or self.height < 1):
            raise ValueError("Frame width and height must be positive.")
        if self.width is not None and self.height is not None:
            for box in self.person_boxes:
                if box.x2 > self.width or box.y2 > self.height:
                    raise ValueError(f"Person box exceeds frame dimensions for {self.frame_id}.")

    @classmethod
    def from_dict(cls, payload: object) -> PersonEvaluationFrame:
        if not isinstance(payload, dict):
            raise ValueError("Each manifest frame must be an object.")
        try:
            boxes = tuple(
                PersonBox.from_sequence(value) for value in payload.get("person_boxes", [])
            )
            return cls(
                frame_id=str(payload["frame_id"]),
                source_video=str(payload["source_video"]),
                frame_index=int(payload["frame_index"]),
                annotation_status=AnnotationStatus(payload.get("annotation_status", "draft")),
                person_boxes=boxes,
                image_path=(str(payload["image_path"]) if payload.get("image_path") else None),
                width=(int(payload["width"]) if payload.get("width") is not None else None),
                height=(int(payload["height"]) if payload.get("height") is not None else None),
            )
        except KeyError as exc:
            raise ValueError(f"Manifest frame is missing required field: {exc.args[0]}") from exc
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid manifest frame: {exc}") from exc

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "frame_id": self.frame_id,
            "source_video": self.source_video,
            "frame_index": self.frame_index,
            "annotation_status": self.annotation_status.value,
            "person_boxes": [box.as_list() for box in self.person_boxes],
        }
        if self.image_path is not None:
            payload["image_path"] = self.image_path
        if self.width is not None and self.height is not None:
            payload["width"] = self.width
            payload["height"] = self.height
        return payload


@dataclass(frozen=True, slots=True)
class PersonEvaluationManifest:
    name: str
    frames: tuple[PersonEvaluationFrame, ...]
    schema_version: str = PERSON_MANIFEST_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != PERSON_MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported person manifest schema version '{self.schema_version}'; "
                f"expected '{PERSON_MANIFEST_SCHEMA_VERSION}'."
            )
        if not self.name.strip():
            raise ValueError("Manifest name must not be empty.")
        frame_ids = [frame.frame_id for frame in self.frames]
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("Manifest frame_id values must be unique.")
        source_frames = [(frame.source_video, frame.frame_index) for frame in self.frames]
        if len(source_frames) != len(set(source_frames)):
            raise ValueError("A source video/frame index may appear only once in a manifest.")

    @classmethod
    def from_dict(cls, payload: object) -> PersonEvaluationManifest:
        if not isinstance(payload, dict):
            raise ValueError("Person evaluation manifest must be a JSON object.")
        try:
            raw_frames = payload.get("frames", [])
            if not isinstance(raw_frames, list):
                raise ValueError("Manifest frames must be an array.")
            metadata = payload.get("metadata", {})
            if not isinstance(metadata, dict):
                raise ValueError("Manifest metadata must be an object.")
            return cls(
                schema_version=str(payload.get("schema_version", "")),
                name=str(payload["name"]),
                frames=tuple(PersonEvaluationFrame.from_dict(item) for item in raw_frames),
                metadata=dict(metadata),
            )
        except KeyError as exc:
            raise ValueError(f"Manifest is missing required field: {exc.args[0]}") from exc

    @classmethod
    def load(cls, path: Path) -> PersonEvaluationManifest:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Person evaluation manifest does not exist: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"Person evaluation manifest is invalid JSON: {path}: {exc}") from exc
        return cls.from_dict(payload)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "metadata": self.metadata,
            "frames": [frame.as_dict() for frame in self.frames],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


def make_frame_id(source_video: str | Path, frame_index: int) -> str:
    """Create a stable, filesystem-safe ID from source identity and frame index."""

    source = Path(source_video)
    normalized = source.as_posix()
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:10]
    safe_stem = "".join(character if character.isalnum() else "_" for character in source.stem)
    safe_stem = safe_stem.strip("_") or "video"
    return f"{safe_stem}_{digest}_frame_{frame_index:08d}"
