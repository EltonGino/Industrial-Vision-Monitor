from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from src.evaluation.config import PersonEvaluationConfig
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationManifest,
)
from src.evaluation.matching import BoxMatch, PersonPrediction, match_person_boxes

PERSON_EVALUATION_REPORT_VERSION = "1.0"
SIZE_BUCKET_DESCRIPTION = (
    "Ground-truth person box height divided by frame height: "
    "small < small_max_height_ratio; medium < medium_max_height_ratio; otherwise large."
)


@dataclass(frozen=True, slots=True)
class CountMetrics:
    ground_truth_persons: int
    detected_persons: int
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class SizeRecall:
    ground_truth: int
    matched: int
    missed: int
    recall: float


@dataclass(frozen=True, slots=True)
class FramePersonMetrics:
    frame_id: str
    source_video: str
    frame_index: int
    ground_truth_count: int
    prediction_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    missed_detections: int
    matches: tuple[BoxMatch, ...]


@dataclass(frozen=True, slots=True)
class PersonEvaluationReport:
    report_version: str
    manifest_name: str
    manifest_schema_version: str
    evaluated_frames: int
    iou_threshold: float
    small_max_height_ratio: float
    medium_max_height_ratio: float
    size_bucket_definition: str
    counts: CountMetrics
    recall_by_size: dict[str, SizeRecall]
    frames: tuple[FramePersonMetrics, ...]
    effective_config: dict[str, Any]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def calculate_count_metrics(
    true_positives: int,
    false_positives: int,
    false_negatives: int,
) -> CountMetrics:
    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives
    precision = true_positives / precision_denominator if precision_denominator else 0.0
    recall = true_positives / recall_denominator if recall_denominator else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return CountMetrics(
        ground_truth_persons=true_positives + false_negatives,
        detected_persons=true_positives + false_positives,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def evaluate_person_predictions(
    manifest: PersonEvaluationManifest,
    predictions_by_frame: dict[str, tuple[PersonPrediction, ...] | list[PersonPrediction]],
    config: PersonEvaluationConfig,
    *,
    frame_heights: dict[str, int] | None = None,
    effective_config: dict[str, Any] | None = None,
) -> PersonEvaluationReport:
    """Score person predictions against complete, manually authored annotations."""

    if not manifest.frames:
        raise ValueError("At least one complete manual annotation frame is required.")
    draft_ids = [
        frame.frame_id
        for frame in manifest.frames
        if frame.annotation_status is not AnnotationStatus.COMPLETE
    ]
    if draft_ids:
        preview = ", ".join(draft_ids[:3])
        suffix = "..." if len(draft_ids) > 3 else ""
        raise ValueError(
            f"Manifest contains {len(draft_ids)} draft frame(s): {preview}{suffix}. "
            "Complete manual annotations before evaluating."
        )

    frame_results: list[FramePersonMetrics] = []
    total_true_positives = 0
    total_false_positives = 0
    total_false_negatives = 0
    size_counts = {
        "small": {"ground_truth": 0, "matched": 0},
        "medium": {"ground_truth": 0, "matched": 0},
        "large": {"ground_truth": 0, "matched": 0},
    }

    for frame in manifest.frames:
        predictions = tuple(predictions_by_frame.get(frame.frame_id, ()))
        matching = match_person_boxes(
            frame.person_boxes,
            predictions,
            iou_threshold=config.iou_threshold,
        )
        true_positives = len(matching.matches)
        false_positives = len(matching.unmatched_predictions)
        false_negatives = len(matching.unmatched_ground_truth)
        total_true_positives += true_positives
        total_false_positives += false_positives
        total_false_negatives += false_negatives

        matched_ground_truth = {match.ground_truth_index for match in matching.matches}
        height = frame.height or (frame_heights or {}).get(frame.frame_id)
        if height is None or height < 1:
            raise ValueError(
                f"Frame height is required for approximate size recall: {frame.frame_id}."
            )
        for index, box in enumerate(frame.person_boxes):
            bucket = _size_bucket(box, height, config)
            size_counts[bucket]["ground_truth"] += 1
            if index in matched_ground_truth:
                size_counts[bucket]["matched"] += 1

        frame_results.append(
            FramePersonMetrics(
                frame_id=frame.frame_id,
                source_video=frame.source_video,
                frame_index=frame.frame_index,
                ground_truth_count=len(frame.person_boxes),
                prediction_count=len(predictions),
                true_positives=true_positives,
                false_positives=false_positives,
                false_negatives=false_negatives,
                missed_detections=false_negatives,
                matches=matching.matches,
            )
        )

    recall_by_size: dict[str, SizeRecall] = {}
    for bucket, values in size_counts.items():
        ground_truth = values["ground_truth"]
        matched = values["matched"]
        recall_by_size[bucket] = SizeRecall(
            ground_truth=ground_truth,
            matched=matched,
            missed=ground_truth - matched,
            recall=matched / ground_truth if ground_truth else 0.0,
        )

    return PersonEvaluationReport(
        report_version=PERSON_EVALUATION_REPORT_VERSION,
        manifest_name=manifest.name,
        manifest_schema_version=manifest.schema_version,
        evaluated_frames=len(manifest.frames),
        iou_threshold=config.iou_threshold,
        small_max_height_ratio=config.small_max_height_ratio,
        medium_max_height_ratio=config.medium_max_height_ratio,
        size_bucket_definition=SIZE_BUCKET_DESCRIPTION,
        counts=calculate_count_metrics(
            total_true_positives,
            total_false_positives,
            total_false_negatives,
        ),
        recall_by_size=recall_by_size,
        frames=tuple(frame_results),
        effective_config=effective_config or {},
    )


def _size_bucket(
    box: PersonBox,
    frame_height: int,
    config: PersonEvaluationConfig,
) -> str:
    ratio = box.height / frame_height
    if ratio < config.small_max_height_ratio:
        return "small"
    if ratio < config.medium_max_height_ratio:
        return "medium"
    return "large"
