from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any

from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.ppe.profile import PPE_ITEMS, PPEStatus

PPE_MANIFEST_SCHEMA_VERSION = "1.0"

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_POSITIVE_CLASSES = {item: item for item in PPE_ITEMS}
_NEGATIVE_CLASSES = {
    "no_helmet": "helmet",
    "no_vest": "vest",
    "no_gloves": "gloves",
    "no_boots": "boots",
    "no_goggles": "goggles",
}
PPE_CANONICAL_CLASS_NAMES = tuple((*_POSITIVE_CLASSES, *_NEGATIVE_CLASSES))


class DatasetSplit(str, Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


class PPEVisibility(str, Enum):
    VISIBLE = "visible"
    PARTIALLY_VISIBLE = "partially_visible"
    NOT_VISIBLE = "not_visible"


@dataclass(frozen=True, slots=True)
class PPEItemAnnotation:
    status: PPEStatus
    visibility: PPEVisibility

    def __post_init__(self) -> None:
        if not isinstance(self.status, PPEStatus):
            raise ValueError("PPE annotation status must be a PPEStatus value.")
        if not isinstance(self.visibility, PPEVisibility):
            raise ValueError("PPE annotation visibility must be a PPEVisibility value.")
        if self.visibility is PPEVisibility.NOT_VISIBLE and self.status is not PPEStatus.UNKNOWN:
            raise ValueError("A non-visible PPE region must have explicit status 'unknown'.")

    @classmethod
    def from_dict(cls, payload: object) -> PPEItemAnnotation:
        values = _require_mapping(payload, "PPE item annotation")
        _validate_keys(values, required={"status", "visibility"}, context="PPE item annotation")
        try:
            return cls(
                status=PPEStatus(_require_string(values["status"], "PPE status")),
                visibility=PPEVisibility(_require_string(values["visibility"], "PPE visibility")),
            )
        except ValueError as exc:
            raise ValueError(f"Invalid PPE item annotation: {exc}") from exc

    def as_dict(self) -> dict[str, str]:
        return {"status": self.status.value, "visibility": self.visibility.value}


@dataclass(frozen=True, slots=True)
class PPEWorkerAnnotation:
    worker_id: str
    bbox: PersonBox
    ppe: dict[str, PPEItemAnnotation]

    def __post_init__(self) -> None:
        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise ValueError("worker_id must not be empty.")
        if not isinstance(self.bbox, PersonBox):
            raise ValueError("Worker bbox must be a PersonBox.")
        if not isinstance(self.ppe, dict) or not all(
            isinstance(item, str) and isinstance(annotation, PPEItemAnnotation)
            for item, annotation in self.ppe.items()
        ):
            raise ValueError("Worker PPE annotations must map item names to PPEItemAnnotation.")
        unsupported = sorted(set(self.ppe) - set(PPE_ITEMS))
        if unsupported:
            raise ValueError(f"Unsupported PPE item(s): {', '.join(unsupported)}.")

    @classmethod
    def from_dict(cls, payload: object) -> PPEWorkerAnnotation:
        values = _require_mapping(payload, "worker annotation")
        _validate_keys(values, required={"worker_id", "bbox", "ppe"}, context="worker annotation")
        raw_ppe = _require_mapping(values["ppe"], "worker PPE annotations")
        return cls(
            worker_id=_require_identifier(values["worker_id"], "worker_id"),
            bbox=PersonBox.from_sequence(values["bbox"]),
            ppe={
                _require_string(item, "PPE item name"): PPEItemAnnotation.from_dict(annotation)
                for item, annotation in raw_ppe.items()
            },
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "worker_id": self.worker_id,
            "bbox": self.bbox.as_list(),
            "ppe": {item: self.ppe[item].as_dict() for item in PPE_ITEMS if item in self.ppe},
        }


@dataclass(frozen=True, slots=True)
class PPEEvidenceBox:
    evidence_id: str
    owner_worker_id: str
    class_name: str
    bbox: PersonBox
    annotation_source: str = "manual"

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ValueError("evidence_id must not be empty.")
        if not isinstance(self.owner_worker_id, str) or not self.owner_worker_id.strip():
            raise ValueError("Evidence owner_worker_id must not be empty.")
        if self.class_name not in PPE_CANONICAL_CLASS_NAMES:
            expected = ", ".join(PPE_CANONICAL_CLASS_NAMES)
            raise ValueError(
                f"Unsupported canonical PPE class_name '{self.class_name}'. Expected: {expected}."
            )
        if self.annotation_source != "manual":
            raise ValueError("Ground-truth PPE evidence must declare annotation_source 'manual'.")
        if not isinstance(self.bbox, PersonBox):
            raise ValueError("PPE evidence bbox must be a PersonBox.")

    @property
    def item(self) -> str:
        return _POSITIVE_CLASSES.get(self.class_name) or _NEGATIVE_CLASSES[self.class_name]

    @property
    def status(self) -> PPEStatus:
        return PPEStatus.PRESENT if self.class_name in _POSITIVE_CLASSES else PPEStatus.MISSING

    @classmethod
    def from_dict(cls, payload: object) -> PPEEvidenceBox:
        values = _require_mapping(payload, "PPE evidence box")
        _validate_keys(
            values,
            required={
                "evidence_id",
                "owner_worker_id",
                "class_name",
                "bbox",
                "annotation_source",
            },
            context="PPE evidence box",
        )
        return cls(
            evidence_id=_require_string(values["evidence_id"], "evidence_id"),
            owner_worker_id=_require_identifier(values["owner_worker_id"], "owner_worker_id"),
            class_name=_require_string(values["class_name"], "class_name"),
            bbox=PersonBox.from_sequence(values["bbox"]),
            annotation_source=_require_string(values["annotation_source"], "annotation_source"),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "owner_worker_id": self.owner_worker_id,
            "class_name": self.class_name,
            "bbox": self.bbox.as_list(),
            "annotation_source": self.annotation_source,
        }


@dataclass(frozen=True, slots=True)
class PPEEvaluationFrame:
    frame_id: str
    annotation_status: AnnotationStatus
    split: DatasetSplit
    group_id: str
    source_video: str
    frame_index: int
    image_path: str
    width: int
    height: int
    workers: tuple[PPEWorkerAnnotation, ...] = ()
    ppe_evidence: tuple[PPEEvidenceBox, ...] = ()
    source_sha256: str | None = None
    image_sha256: str | None = None
    timestamp_seconds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.annotation_status, AnnotationStatus):
            raise ValueError("Frame annotation_status must be an AnnotationStatus value.")
        if not isinstance(self.split, DatasetSplit):
            raise ValueError("Frame split must be a DatasetSplit value.")
        for field_name, value in (
            ("frame_id", self.frame_id),
            ("group_id", self.group_id),
            ("source_video", self.source_video),
            ("image_path", self.image_path),
        ):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} must not be empty.")
        if isinstance(self.frame_index, bool) or not isinstance(self.frame_index, int):
            raise ValueError("frame_index must be an integer.")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative.")
        if (
            isinstance(self.width, bool)
            or isinstance(self.height, bool)
            or not isinstance(self.width, int)
            or not isinstance(self.height, int)
        ):
            raise ValueError("Frame width and height must be integers.")
        if self.width < 1 or self.height < 1:
            raise ValueError("Frame width and height must be positive.")
        if self.timestamp_seconds is not None:
            if (
                isinstance(self.timestamp_seconds, bool)
                or not isinstance(self.timestamp_seconds, int | float)
                or not isfinite(self.timestamp_seconds)
                or self.timestamp_seconds < 0
            ):
                raise ValueError("timestamp_seconds must be finite and non-negative when provided.")
        if self.source_sha256 is not None:
            if not isinstance(self.source_sha256, str) or not _SHA256_PATTERN.fullmatch(
                self.source_sha256
            ):
                raise ValueError("source_sha256 must be a lowercase 64-character SHA-256 digest.")
        if self.image_sha256 is not None:
            if not isinstance(self.image_sha256, str) or not _SHA256_PATTERN.fullmatch(
                self.image_sha256
            ):
                raise ValueError("image_sha256 must be a lowercase 64-character SHA-256 digest.")
        if self.annotation_status is AnnotationStatus.COMPLETE and (
            self.source_sha256 is None or self.image_sha256 is None
        ):
            raise ValueError(
                "Complete PPE frames require source_sha256 and image_sha256 so identical source "
                "content cannot cross splits and reviewed image bytes cannot change unnoticed."
            )

        if not all(isinstance(worker, PPEWorkerAnnotation) for worker in self.workers):
            raise ValueError("Frame workers must contain PPEWorkerAnnotation values.")
        if not all(isinstance(evidence, PPEEvidenceBox) for evidence in self.ppe_evidence):
            raise ValueError("Frame PPE evidence must contain PPEEvidenceBox values.")
        worker_ids = [worker.worker_id for worker in self.workers]
        if len(worker_ids) != len(set(worker_ids)):
            raise ValueError(f"Worker IDs must be unique within frame {self.frame_id}.")
        evidence_ids = [evidence.evidence_id for evidence in self.ppe_evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(f"Evidence IDs must be unique within frame {self.frame_id}.")

        workers_by_id = {worker.worker_id: worker for worker in self.workers}
        for worker in self.workers:
            _validate_box_in_frame(worker.bbox, self.width, self.height, self.frame_id)
            if self.annotation_status is AnnotationStatus.COMPLETE:
                missing = [item for item in PPE_ITEMS if item not in worker.ppe]
                if missing:
                    raise ValueError(
                        f"Complete frame {self.frame_id} worker {worker.worker_id} is missing "
                        f"explicit PPE annotation(s): {', '.join(missing)}."
                    )

        for evidence in self.ppe_evidence:
            _validate_box_in_frame(evidence.bbox, self.width, self.height, self.frame_id)
            owner = workers_by_id.get(evidence.owner_worker_id)
            if owner is None:
                raise ValueError(
                    f"Evidence {evidence.evidence_id} refers to unknown worker "
                    f"{evidence.owner_worker_id} in frame {self.frame_id}."
                )
            annotation = owner.ppe.get(evidence.item)
            if annotation is None:
                raise ValueError(
                    f"Evidence {evidence.evidence_id} has no {evidence.item} annotation on its "
                    "owner."
                )
            if annotation.status is PPEStatus.UNKNOWN:
                raise ValueError(
                    f"Evidence {evidence.evidence_id} cannot be authored for explicit UNKNOWN "
                    f"{evidence.item} status."
                )
            if annotation.status is not evidence.status:
                raise ValueError(
                    f"Evidence {evidence.evidence_id} class_name conflicts with its owner's "
                    f"{evidence.item} status."
                )
            _validate_evidence_owner_geometry(evidence, owner, self.frame_id)

    @classmethod
    def from_dict(cls, payload: object) -> PPEEvaluationFrame:
        values = _require_mapping(payload, "PPE evaluation frame")
        required = {
            "frame_id",
            "annotation_status",
            "split",
            "group_id",
            "source_video",
            "frame_index",
            "image_path",
            "width",
            "height",
            "workers",
            "ppe_evidence",
        }
        optional = {"source_sha256", "image_sha256", "timestamp_seconds"}
        _validate_keys(values, required=required, optional=optional, context="PPE evaluation frame")
        raw_workers = _require_list(values["workers"], "frame workers")
        raw_evidence = _require_list(values["ppe_evidence"], "frame PPE evidence")
        try:
            return cls(
                frame_id=_require_string(values["frame_id"], "frame_id"),
                annotation_status=AnnotationStatus(
                    _require_string(values["annotation_status"], "annotation_status")
                ),
                split=DatasetSplit(_require_string(values["split"], "split")),
                group_id=_require_string(values["group_id"], "group_id"),
                source_video=_require_string(values["source_video"], "source_video"),
                frame_index=_require_integer(values["frame_index"], "frame_index"),
                image_path=_require_string(values["image_path"], "image_path"),
                width=_require_integer(values["width"], "width"),
                height=_require_integer(values["height"], "height"),
                workers=tuple(PPEWorkerAnnotation.from_dict(item) for item in raw_workers),
                ppe_evidence=tuple(PPEEvidenceBox.from_dict(item) for item in raw_evidence),
                source_sha256=(
                    _require_string(values["source_sha256"], "source_sha256")
                    if values.get("source_sha256") is not None
                    else None
                ),
                image_sha256=(
                    _require_string(values["image_sha256"], "image_sha256")
                    if values.get("image_sha256") is not None
                    else None
                ),
                timestamp_seconds=(
                    _require_number(values["timestamp_seconds"], "timestamp_seconds")
                    if values.get("timestamp_seconds") is not None
                    else None
                ),
            )
        except ValueError as exc:
            raise ValueError(f"Invalid PPE evaluation frame: {exc}") from exc

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "frame_id": self.frame_id,
            "annotation_status": self.annotation_status.value,
            "split": self.split.value,
            "group_id": self.group_id,
            "source_video": self.source_video,
            "frame_index": self.frame_index,
            "image_path": self.image_path,
            "width": self.width,
            "height": self.height,
            "workers": [worker.as_dict() for worker in self.workers],
            "ppe_evidence": [evidence.as_dict() for evidence in self.ppe_evidence],
        }
        if self.source_sha256 is not None:
            payload["source_sha256"] = self.source_sha256
        if self.image_sha256 is not None:
            payload["image_sha256"] = self.image_sha256
        if self.timestamp_seconds is not None:
            payload["timestamp_seconds"] = self.timestamp_seconds
        return payload


@dataclass(frozen=True, slots=True)
class PPEEvaluationManifest:
    name: str
    annotation_status: AnnotationStatus
    frames: tuple[PPEEvaluationFrame, ...]
    schema_version: str = PPE_MANIFEST_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.schema_version, str)
            or self.schema_version != PPE_MANIFEST_SCHEMA_VERSION
        ):
            raise ValueError(
                f"Unsupported PPE manifest schema version '{self.schema_version}'; "
                f"expected '{PPE_MANIFEST_SCHEMA_VERSION}'."
            )
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Manifest name must not be empty.")
        if not isinstance(self.annotation_status, AnnotationStatus):
            raise ValueError("Manifest annotation_status must be an AnnotationStatus value.")
        if not isinstance(self.metadata, dict):
            raise ValueError("Manifest metadata must be an object.")
        if not all(isinstance(frame, PPEEvaluationFrame) for frame in self.frames):
            raise ValueError("Manifest frames must contain PPEEvaluationFrame values.")
        try:
            json.dumps(self.metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Manifest metadata must be JSON serializable.") from exc
        if self.annotation_status is AnnotationStatus.COMPLETE:
            draft_frames = [
                frame.frame_id
                for frame in self.frames
                if frame.annotation_status is not AnnotationStatus.COMPLETE
            ]
            if draft_frames:
                raise ValueError(
                    "A complete PPE manifest cannot contain draft frames: "
                    + ", ".join(draft_frames[:3])
                )

        frame_ids = [frame.frame_id for frame in self.frames]
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("Manifest frame_id values must be unique.")
        source_frames = [(frame.source_video, frame.frame_index) for frame in self.frames]
        if len(source_frames) != len(set(source_frames)):
            raise ValueError("A source video/frame index may appear only once in a manifest.")

        _validate_split_isolation(
            self.frames, key_name="group_id", key=lambda frame: frame.group_id
        )
        _validate_split_isolation(
            self.frames,
            key_name="source_video",
            key=lambda frame: frame.source_video,
        )
        _validate_split_isolation(
            tuple(frame for frame in self.frames if frame.source_sha256 is not None),
            key_name="source_sha256",
            key=lambda frame: frame.source_sha256 or "",
        )

    @classmethod
    def from_dict(cls, payload: object) -> PPEEvaluationManifest:
        values = _require_mapping(payload, "PPE evaluation manifest")
        _validate_keys(
            values,
            required={"schema_version", "name", "annotation_status", "frames"},
            optional={"metadata"},
            context="PPE evaluation manifest",
        )
        raw_frames = _require_list(values["frames"], "manifest frames")
        metadata = _require_mapping(values.get("metadata", {}), "manifest metadata")
        try:
            return cls(
                schema_version=_require_string(values["schema_version"], "schema_version"),
                name=_require_string(values["name"], "manifest name"),
                annotation_status=AnnotationStatus(
                    _require_string(values["annotation_status"], "annotation_status")
                ),
                frames=tuple(PPEEvaluationFrame.from_dict(item) for item in raw_frames),
                metadata=dict(metadata),
            )
        except ValueError as exc:
            raise ValueError(f"Invalid PPE evaluation manifest: {exc}") from exc

    @classmethod
    def load(cls, path: Path) -> PPEEvaluationManifest:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"PPE evaluation manifest does not exist: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"PPE evaluation manifest is invalid JSON: {path}: {exc}") from exc
        return cls.from_dict(payload)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "annotation_status": self.annotation_status.value,
            "metadata": self.metadata,
            "frames": [frame.as_dict() for frame in self.frames],
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f".{path.name}.tmp")
        temporary.write_text(
            json.dumps(self.as_dict(), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)


def ppe_manifest_sha256(manifest: PPEEvaluationManifest) -> str:
    """Hash canonical annotation content independently of JSON whitespace or file location."""

    encoded = json.dumps(
        _canonical_hash_value(manifest.as_dict()),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _canonical_hash_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _canonical_hash_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_canonical_hash_value(item) for item in value]
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int | float):
        return float(value)
    return value


def _validate_split_isolation(
    frames: tuple[PPEEvaluationFrame, ...],
    *,
    key_name: str,
    key: Any,
) -> None:
    splits_by_key: dict[str, DatasetSplit] = {}
    for frame in frames:
        value = key(frame)
        prior = splits_by_key.setdefault(value, frame.split)
        if prior is not frame.split:
            raise ValueError(
                f"{key_name} '{value}' spans dataset splits '{prior.value}' and "
                f"'{frame.split.value}'. Source groups must remain in one split."
            )


def _validate_box_in_frame(box: PersonBox, width: int, height: int, frame_id: str) -> None:
    if box.x2 > width or box.y2 > height:
        raise ValueError(f"Box exceeds frame dimensions for {frame_id}.")


def _validate_evidence_owner_geometry(
    evidence: PPEEvidenceBox,
    owner: PPEWorkerAnnotation,
    frame_id: str,
) -> None:
    """Reject PPE labels spatially unrelated to their declared worker.

    A box centered inside the person box is accepted. Small limb/equipment protrusions are also
    accepted when the evidence still overlaps the person meaningfully and its center remains
    within a ten-percent expansion of the worker box.
    """

    box = evidence.bbox
    worker = owner.bbox
    center_x = (box.x1 + box.x2) / 2.0
    center_y = (box.y1 + box.y2) / 2.0
    center_inside = worker.x1 <= center_x <= worker.x2 and worker.y1 <= center_y <= worker.y2
    intersection_width = max(0.0, min(box.x2, worker.x2) - max(box.x1, worker.x1))
    intersection_height = max(0.0, min(box.y2, worker.y2) - max(box.y1, worker.y1))
    intersection_ratio = (intersection_width * intersection_height) / (
        (box.x2 - box.x1) * (box.y2 - box.y1)
    )
    margin_x = (worker.x2 - worker.x1) * 0.10
    margin_y = worker.height * 0.10
    center_near = (
        worker.x1 - margin_x <= center_x <= worker.x2 + margin_x
        and worker.y1 - margin_y <= center_y <= worker.y2 + margin_y
    )
    if center_inside or (center_near and intersection_ratio >= 0.25):
        return
    raise ValueError(
        f"Evidence {evidence.evidence_id} is spatially unrelated to owner "
        f"{owner.worker_id} in frame {frame_id}. Move the evidence box, correct its owner, or "
        "leave the item unknown."
    )


def _require_mapping(value: object, context: str) -> dict[Any, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object.")
    return value


def _require_list(value: object, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be an array.")
    return value


def _require_string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string.")
    return value


def _require_identifier(value: object, context: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise ValueError(f"{context} must be a non-empty string or integer.")
    normalized = str(value)
    if not normalized.strip():
        raise ValueError(f"{context} must not be empty.")
    return normalized


def _require_integer(value: object, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{context} must be an integer.")
    return value


def _require_number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{context} must be numeric.")
    result = float(value)
    if result != result or result in (float("inf"), float("-inf")):
        raise ValueError(f"{context} must be finite.")
    return result


def _validate_keys(
    values: dict[Any, Any],
    *,
    required: set[str],
    context: str,
    optional: set[str] | None = None,
) -> None:
    if not all(isinstance(key, str) for key in values):
        raise ValueError(f"{context} keys must be strings.")
    allowed = required | (optional or set())
    missing = sorted(required - set(values))
    if missing:
        raise ValueError(f"{context} is missing required field(s): {', '.join(missing)}.")
    unknown = sorted(set(values) - allowed)
    if unknown:
        raise ValueError(f"{context} contains unknown field(s): {', '.join(unknown)}.")
