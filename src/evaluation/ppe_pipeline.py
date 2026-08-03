from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.manifest import AnnotationStatus
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationManifest,
)
from src.evaluation.ppe_metrics import (
    PPEEvaluationReport,
    PPEFramePrediction,
    evaluate_ppe_predictions,
)
from src.evaluation.serialization import write_json_report

PPE_PREDICTION_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class PPEPredictionSet:
    manifest_name: str
    frames: tuple[PPEFramePrediction, ...]
    schema_version: str = PPE_PREDICTION_SCHEMA_VERSION
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.schema_version, str)
            or self.schema_version != PPE_PREDICTION_SCHEMA_VERSION
        ):
            raise ValueError(
                f"Unsupported PPE prediction schema version '{self.schema_version}'; "
                f"expected '{PPE_PREDICTION_SCHEMA_VERSION}'."
            )
        if not isinstance(self.manifest_name, str) or not self.manifest_name.strip():
            raise ValueError("Prediction manifest_name must not be empty.")
        if not all(isinstance(frame, PPEFramePrediction) for frame in self.frames):
            raise ValueError("Prediction frames must contain PPEFramePrediction values.")
        if not isinstance(self.metadata, dict):
            raise ValueError("Prediction metadata must be an object.")
        frame_ids = [frame.frame_id for frame in self.frames]
        if len(frame_ids) != len(set(frame_ids)):
            raise ValueError("PPE prediction frame_id values must be unique.")
        try:
            json.dumps(self.metadata, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Prediction metadata must be JSON serializable.") from exc

    @classmethod
    def from_dict(cls, payload: object) -> PPEPredictionSet:
        if not isinstance(payload, dict) or not all(isinstance(key, str) for key in payload):
            raise ValueError("PPE prediction set must be a JSON object.")
        required = {"schema_version", "manifest_name", "frames"}
        allowed = required | {"metadata"}
        missing = sorted(required - set(payload))
        unknown = sorted(set(payload) - allowed)
        if missing:
            raise ValueError(
                f"PPE prediction set is missing required field(s): {', '.join(missing)}."
            )
        if unknown:
            raise ValueError(f"PPE prediction set contains unknown field(s): {', '.join(unknown)}.")
        raw_frames = payload["frames"]
        if not isinstance(raw_frames, list):
            raise ValueError("PPE prediction frames must be an array.")
        metadata = payload.get("metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("PPE prediction metadata must be an object.")
        schema_version = payload["schema_version"]
        manifest_name = payload["manifest_name"]
        if not isinstance(schema_version, str):
            raise ValueError("PPE prediction schema_version must be a string.")
        if not isinstance(manifest_name, str):
            raise ValueError("PPE prediction manifest_name must be a string.")
        return cls(
            schema_version=schema_version,
            manifest_name=manifest_name,
            frames=tuple(PPEFramePrediction.from_dict(frame) for frame in raw_frames),
            metadata=dict(metadata),
        )

    @classmethod
    def load(cls, path: Path) -> PPEPredictionSet:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"PPE prediction file does not exist: {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"PPE prediction file is invalid JSON: {path}: {exc}") from exc
        return cls.from_dict(payload)

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "manifest_name": self.manifest_name,
            "metadata": self.metadata,
            "frames": [frame.as_dict() for frame in self.frames],
        }

    def save(self, path: Path) -> None:
        write_json_report(path, self.as_dict())

    def by_frame_id(self) -> dict[str, PPEFramePrediction]:
        return {frame.frame_id: frame for frame in self.frames}


def select_ppe_manifest_splits(
    manifest: PPEEvaluationManifest,
    splits: tuple[DatasetSplit, ...] | list[DatasetSplit],
) -> PPEEvaluationManifest:
    """Return an immutable split subset while preserving annotation provenance."""

    selected = tuple(dict.fromkeys(splits))
    if not selected:
        raise ValueError("At least one PPE dataset split must be selected.")
    if not all(isinstance(split, DatasetSplit) for split in selected):
        raise ValueError("PPE dataset splits must be DatasetSplit values.")
    selected_frames = tuple(frame for frame in manifest.frames if frame.split in selected)
    if not selected_frames:
        raise ValueError("The PPE manifest has no frames in the selected split(s).")
    draft_ids = [
        frame.frame_id
        for frame in selected_frames
        if frame.annotation_status is not AnnotationStatus.COMPLETE
    ]
    if draft_ids:
        raise ValueError(
            "Selected PPE split(s) contain draft frame records: " + ", ".join(draft_ids[:3])
        )
    return PPEEvaluationManifest(
        schema_version=manifest.schema_version,
        name=manifest.name,
        annotation_status=AnnotationStatus.COMPLETE,
        frames=selected_frames,
        metadata={**manifest.metadata, "selected_splits": [split.value for split in selected]},
    )


def run_ppe_evaluation(
    *,
    manifest: PPEEvaluationManifest,
    predictions: PPEPredictionSet,
    worker_iou_threshold: float = 0.5,
    evidence_iou_threshold: float = 0.25,
    splits: tuple[DatasetSplit, ...] | list[DatasetSplit] | None = None,
    effective_config: dict[str, Any] | None = None,
) -> PPEEvaluationReport:
    if predictions.manifest_name != manifest.name:
        raise ValueError(
            f"Predictions target manifest '{predictions.manifest_name}', not '{manifest.name}'."
        )
    selected_manifest = (
        select_ppe_manifest_splits(manifest, splits) if splits is not None else manifest
    )
    selected_ids = {frame.frame_id for frame in selected_manifest.frames}
    selected_predictions = {
        frame_id: prediction
        for frame_id, prediction in predictions.by_frame_id().items()
        if frame_id in selected_ids
    }
    config = dict(effective_config or {})
    config.update(
        {
            "prediction_metadata": predictions.metadata,
            "selected_splits": (
                [split.value for split in dict.fromkeys(splits)] if splits is not None else None
            ),
        }
    )
    return evaluate_ppe_predictions(
        selected_manifest,
        selected_predictions,
        worker_iou_threshold=worker_iou_threshold,
        evidence_iou_threshold=evidence_iou_threshold,
        effective_config=config,
    )


def evaluate_ppe_files(
    *,
    manifest_path: Path,
    predictions_path: Path,
    report_path: Path,
    worker_iou_threshold: float = 0.5,
    evidence_iou_threshold: float = 0.25,
    splits: tuple[DatasetSplit, ...] | list[DatasetSplit] | None = None,
) -> PPEEvaluationReport:
    manifest = PPEEvaluationManifest.load(manifest_path)
    predictions = PPEPredictionSet.load(predictions_path)
    report = run_ppe_evaluation(
        manifest=manifest,
        predictions=predictions,
        worker_iou_threshold=worker_iou_threshold,
        evidence_iou_threshold=evidence_iou_threshold,
        splits=splits,
    )
    write_json_report(report_path, report.as_dict())
    return report
