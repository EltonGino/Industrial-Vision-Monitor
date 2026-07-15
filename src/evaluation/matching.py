from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from src.evaluation.manifest import PersonBox


@dataclass(frozen=True, slots=True)
class PersonPrediction:
    bbox: PersonBox
    confidence: float

    def __post_init__(self) -> None:
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Prediction confidence must be between 0 and 1.")


@dataclass(frozen=True, slots=True)
class BoxMatch:
    ground_truth_index: int
    prediction_index: int
    iou: float


@dataclass(frozen=True, slots=True)
class BoxMatchingResult:
    matches: tuple[BoxMatch, ...]
    unmatched_ground_truth: tuple[int, ...]
    unmatched_predictions: tuple[int, ...]


def box_iou(first: PersonBox, second: PersonBox) -> float:
    intersection_width = max(0.0, min(first.x2, second.x2) - max(first.x1, second.x1))
    intersection_height = max(0.0, min(first.y2, second.y2) - max(first.y1, second.y1))
    intersection = intersection_width * intersection_height
    first_area = (first.x2 - first.x1) * (first.y2 - first.y1)
    second_area = (second.x2 - second.x1) * (second.y2 - second.y1)
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def match_person_boxes(
    ground_truth: tuple[PersonBox, ...] | list[PersonBox],
    predictions: tuple[PersonPrediction, ...] | list[PersonPrediction],
    *,
    iou_threshold: float,
) -> BoxMatchingResult:
    """Greedily match highest-IoU pairs with deterministic index tie-breaks."""

    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be greater than 0 and at most 1.")
    candidates: list[tuple[float, int, int]] = []
    for ground_truth_index, expected in enumerate(ground_truth):
        for prediction_index, prediction in enumerate(predictions):
            iou = box_iou(expected, prediction.bbox)
            if iou >= iou_threshold:
                candidates.append((iou, ground_truth_index, prediction_index))

    used_ground_truth: set[int] = set()
    used_predictions: set[int] = set()
    matches: list[BoxMatch] = []
    for iou, ground_truth_index, prediction_index in sorted(
        candidates, key=lambda value: (-value[0], value[1], value[2])
    ):
        if ground_truth_index in used_ground_truth or prediction_index in used_predictions:
            continue
        used_ground_truth.add(ground_truth_index)
        used_predictions.add(prediction_index)
        matches.append(BoxMatch(ground_truth_index, prediction_index, iou))

    return BoxMatchingResult(
        matches=tuple(sorted(matches, key=lambda value: value.ground_truth_index)),
        unmatched_ground_truth=tuple(
            index for index in range(len(ground_truth)) if index not in used_ground_truth
        ),
        unmatched_predictions=tuple(
            index for index in range(len(predictions)) if index not in used_predictions
        ),
    )
