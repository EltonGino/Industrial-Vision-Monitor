from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from src.detection.base import Detection
from src.evaluation.config import PersonEvaluationConfig
from src.evaluation.frames import OpenCvFrameLoader
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)
from src.evaluation.matching import PersonPrediction, match_person_boxes
from src.evaluation.metrics import PersonEvaluationReport, evaluate_person_predictions
from src.evaluation.serialization import to_jsonable
from src.evaluation.visualization import write_person_comparison_image


class PersonDetector(Protocol):
    config: object

    def detect(self, frame: Any, frame_index: int) -> list[Detection]: ...


@dataclass(frozen=True, slots=True)
class LoadedEvaluationFrame:
    annotation: PersonEvaluationFrame
    image: Any

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        return int(self.image.shape[1])


def load_evaluation_frames(
    manifest: PersonEvaluationManifest,
    loader: OpenCvFrameLoader,
) -> tuple[LoadedEvaluationFrame, ...]:
    loaded_frames: list[LoadedEvaluationFrame] = []
    for entry in manifest.frames:
        loaded = LoadedEvaluationFrame(entry, loader.load(entry))
        if (
            entry.width is not None
            and entry.height is not None
            and (loaded.width != entry.width or loaded.height != entry.height)
        ):
            raise ValueError(
                f"Loaded dimensions {loaded.width}x{loaded.height} do not match manifest "
                f"dimensions {entry.width}x{entry.height} for {entry.frame_id}."
            )
        loaded_frames.append(loaded)
    return tuple(loaded_frames)


def run_person_evaluation(
    *,
    manifest: PersonEvaluationManifest,
    loaded_frames: tuple[LoadedEvaluationFrame, ...] | list[LoadedEvaluationFrame],
    detector: PersonDetector,
    config: PersonEvaluationConfig,
    comparison_dir: Path | None = None,
) -> PersonEvaluationReport:
    draft_ids = [
        entry.frame_id
        for entry in manifest.frames
        if entry.annotation_status is not AnnotationStatus.COMPLETE
    ]
    if draft_ids:
        raise ValueError(
            f"Manifest contains {len(draft_ids)} draft frame(s). "
            "Complete manual annotations before running model inference."
        )
    if len(loaded_frames) != len(manifest.frames):
        raise ValueError("Loaded frame count does not match the evaluation manifest.")
    loaded_by_id = {item.annotation.frame_id: item for item in loaded_frames}
    if len(loaded_by_id) != len(loaded_frames):
        raise ValueError("Loaded evaluation frames must have unique frame IDs.")

    predictions_by_frame: dict[str, tuple[PersonPrediction, ...]] = {}
    frame_heights: dict[str, int] = {}
    for entry in manifest.frames:
        try:
            loaded = loaded_by_id[entry.frame_id]
        except KeyError as exc:
            raise ValueError(f"Loaded evaluation frame is missing: {entry.frame_id}") from exc
        predictions = detections_to_person_predictions(
            detector.detect(loaded.image, entry.frame_index)
        )
        predictions_by_frame[entry.frame_id] = predictions
        frame_heights[entry.frame_id] = loaded.height

        if comparison_dir is not None:
            matching = match_person_boxes(
                entry.person_boxes,
                predictions,
                iou_threshold=config.iou_threshold,
            )
            write_person_comparison_image(
                frame=loaded.image,
                ground_truth=entry.person_boxes,
                predictions=predictions,
                matching=matching,
                output_path=comparison_dir / f"{entry.frame_id}.jpg",
            )

    effective = to_jsonable(getattr(detector, "config", {}))
    if not isinstance(effective, dict):
        effective = {"value": effective}
    return evaluate_person_predictions(
        manifest,
        predictions_by_frame,
        config,
        frame_heights=frame_heights,
        effective_config=effective,
    )


def detections_to_person_predictions(
    detections: list[Detection] | tuple[Detection, ...],
) -> tuple[PersonPrediction, ...]:
    predictions: list[PersonPrediction] = []
    for detection in detections:
        if detection.class_name != "person":
            continue
        predictions.append(
            PersonPrediction(
                bbox=PersonBox.from_sequence(detection.bbox),
                confidence=float(detection.confidence),
            )
        )
    return tuple(predictions)
