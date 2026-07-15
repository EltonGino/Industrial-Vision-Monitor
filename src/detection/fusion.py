from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.detection.base import Detection
from src.detection.results import RejectedDetection


@dataclass(frozen=True)
class PersonFusionResult:
    kept: tuple[Detection, ...]
    removed: tuple[RejectedDetection, ...]


def person_class_aware_nms(
    detections: list[Detection] | tuple[Detection, ...],
    *,
    iou_threshold: float = 0.5,
    containment_threshold: float = 0.9,
) -> PersonFusionResult:
    """Deterministically suppress overlapping person boxes and merge provenance.

    Suppression applies only within the canonical ``person`` class; non-person inputs are
    preserved unchanged. Complete boxes are ranked ahead of strongly contained cross-pass
    fragments; remaining candidates are ranked by confidence, area, geometry, and stable
    metadata so results do not depend on pass completion order. The winning confidence and
    geometry are never averaged.
    """

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("Person NMS IoU threshold must be between 0 and 1.")
    if not 0.0 <= containment_threshold <= 1.0:
        raise ValueError("Person NMS containment threshold must be between 0 and 1.")
    untouched = tuple(detection for detection in detections if detection.class_name != "person")
    people = tuple(detection for detection in detections if detection.class_name == "person")
    contained_fragments = _contained_fragment_indexes(people, containment_threshold)
    ranked = tuple(
        detection
        for index, detection in sorted(
            enumerate(people),
            key=lambda item: (item[0] in contained_fragments, *_rank_key(item[1])),
        )
    )
    kept: list[Detection] = []
    suppressed_by_index: dict[int, list[Detection]] = {}
    removed: list[RejectedDetection] = []

    for candidate in ranked:
        suppressor_index: int | None = None
        overlap = 0.0
        containment = 0.0
        suppression_method = "iou"
        for index, winner in enumerate(kept):
            score = bbox_iou(candidate.bbox, winner.bbox)
            if score > iou_threshold:
                suppressor_index = index
                overlap = score
                break
            containment_score = bbox_intersection_over_smaller(candidate.bbox, winner.bbox)
            if (
                containment_score >= containment_threshold
                and containment_score > 0.0
                and _different_inference_sources(candidate, winner)
            ):
                suppressor_index = index
                overlap = score
                containment = containment_score
                suppression_method = "containment"
                break
        if suppressor_index is None:
            kept.append(candidate)
            continue

        winner = kept[suppressor_index]
        suppressed_by_index.setdefault(suppressor_index, []).append(candidate)
        removed.append(
            RejectedDetection(
                reason=(
                    "nms_containment_suppressed"
                    if suppression_method == "containment"
                    else "nms_suppressed"
                ),
                class_name=candidate.class_name,
                confidence=candidate.confidence,
                bbox=tuple(candidate.bbox),
                detail=(
                    f"Suppressed by person box {winner.bbox} at intersection-over-smaller "
                    f"{containment:.4f} (IoU {overlap:.4f})."
                    if suppression_method == "containment"
                    else f"Suppressed by person box {winner.bbox} at IoU {overlap:.4f}."
                ),
                metadata={
                    "iou": overlap,
                    "intersection_over_smaller": containment,
                    "suppression_method": suppression_method,
                    "kept_bbox": list(winner.bbox),
                    "kept_confidence": winner.confidence,
                },
                detection=candidate,
            )
        )

    fused_people = tuple(
        _with_merged_provenance(winner, suppressed_by_index.get(index, ()))
        for index, winner in enumerate(kept)
    )
    return PersonFusionResult(kept=(*fused_people, *untouched), removed=tuple(removed))


def bbox_iou(first: list[int], second: list[int]) -> float:
    intersection, first_area, second_area = _intersection_and_areas(first, second)
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def bbox_intersection_over_smaller(first: list[int], second: list[int]) -> float:
    """Return intersection divided by the smaller box area.

    Unlike IoU, this remains high when a truncated duplicate is almost entirely inside a
    more complete box. It is therefore useful only as a conservative cross-pass fusion
    signal; same-pass candidates continue to use the detector's normal IoU semantics.
    """

    intersection, first_area, second_area = _intersection_and_areas(first, second)
    smaller_area = min(first_area, second_area)
    return intersection / smaller_area if smaller_area > 0 else 0.0


def _intersection_and_areas(
    first: list[int], second: list[int]
) -> tuple[int, int, int]:
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(0, first[2] - first[0]) * max(0, first[3] - first[1])
    second_area = max(0, second[2] - second[0]) * max(0, second[3] - second[1])
    return intersection, first_area, second_area


def _contained_fragment_indexes(
    detections: tuple[Detection, ...], containment_threshold: float
) -> set[int]:
    """Identify smaller cross-pass boxes so complete boxes are ranked first.

    Confidence remains the primary ranking signal for ordinary IoU NMS. The special
    ordering applies only when a smaller box is conservatively contained by a candidate
    from a different inference pass, preventing a high-confidence crop fragment from
    suppressing the more complete person geometry before containment fusion can run.
    """

    fragments: set[int] = set()
    for candidate_index, candidate in enumerate(detections):
        if candidate.area <= 0:
            continue
        for container_index, container in enumerate(detections):
            if candidate_index == container_index or container.area <= candidate.area:
                continue
            if not _different_inference_sources(candidate, container):
                continue
            score = bbox_intersection_over_smaller(candidate.bbox, container.bbox)
            if score >= containment_threshold and score > 0.0:
                fragments.add(candidate_index)
                break
    return fragments


def _different_inference_sources(first: Detection, second: Detection) -> bool:
    first_source = _inference_source(first)
    second_source = _inference_source(second)
    return (
        first_source is not None
        and second_source is not None
        and first_source != second_source
    )


def _inference_source(detection: Detection) -> tuple[str, str] | None:
    source_kind = detection.metadata.get("source_kind")
    source_id = detection.metadata.get("source_id")
    if source_kind is None or source_id is None:
        return None
    return str(source_kind), str(source_id)


def _rank_key(detection: Detection) -> tuple[Any, ...]:
    return (
        -detection.confidence,
        -detection.area,
        tuple(detection.bbox),
        _stable_metadata(detection.metadata),
    )


def _with_merged_provenance(
    winner: Detection, suppressed: tuple[Detection, ...] | list[Detection]
) -> Detection:
    metadata = dict(winner.metadata)
    provenance: list[dict[str, Any]] = []
    for detection in (winner, *suppressed):
        for entry in _provenance_entries(detection):
            if entry not in provenance:
                provenance.append(entry)
    metadata["provenance"] = provenance
    metadata["fusion_count"] = len(provenance)
    metadata["nms_suppressed_count"] = len(suppressed)
    return Detection(winner.class_name, winner.confidence, list(winner.bbox), metadata)


def _provenance_entries(detection: Detection) -> list[dict[str, Any]]:
    configured = detection.metadata.get("provenance")
    if isinstance(configured, list) and all(isinstance(entry, dict) for entry in configured):
        return [dict(entry) for entry in configured]
    return [
        {
            key: detection.metadata[key]
            for key in (
                "detector",
                "detector_key",
                "source_kind",
                "source_id",
                "raw_class_name",
            )
            if key in detection.metadata
        }
    ]


def _stable_metadata(metadata: dict[str, Any]) -> str:
    return json.dumps(metadata, sort_keys=True, default=str, separators=(",", ":"))
