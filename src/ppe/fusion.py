from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from src.detection.base import Detection
from src.detection.fusion import bbox_intersection_over_smaller, bbox_iou
from src.detection.results import RejectedDetection

_PRIVATE_MODEL_METADATA_KEYS = frozenset(
    {
        "compatibility_key",
        "detector_key",
        "model_config",
        "model_path",
        "model_revision",
        "model_sha256",
    }
)
_PROVENANCE_METADATA_KEYS = (
    "detector",
    "frame_index",
    "source_kind",
    "source_id",
    "source_track_id",
    "crop_bbox",
    "local_bbox",
    "crop_frame_clipped",
    "crop_boundary_touches",
    "raw_class_name",
)


@dataclass(frozen=True)
class PPEFusionConfig:
    """Spatial duplicate thresholds for one frame of PPE evidence."""

    iou_threshold: float = 0.55
    containment_threshold: float = 0.85
    provenance_limit: int = 16

    def __post_init__(self) -> None:
        if not 0.0 <= self.iou_threshold <= 1.0:
            raise ValueError("PPE fusion IoU threshold must be between 0 and 1.")
        if not 0.0 <= self.containment_threshold <= 1.0:
            raise ValueError("PPE fusion containment threshold must be between 0 and 1.")
        if self.provenance_limit < 1:
            raise ValueError("PPE fusion provenance_limit must be at least 1.")


@dataclass(frozen=True)
class PPEFusionResult:
    kept: tuple[Detection, ...]
    removed: tuple[RejectedDetection, ...]


def fuse_ppe_detections(
    detections: list[Detection] | tuple[Detection, ...],
    *,
    config: PPEFusionConfig | None = None,
) -> PPEFusionResult:
    """Fuse duplicate same-class PPE boxes without combining opposite evidence.

    Exact canonical class equality is intentional: for example, ``vest`` and ``no_vest``
    remain separate observations for downstream conflict handling. IoU can remove an ordinary
    duplicate from one source, while containment is limited to different inference views so a
    model's distinct same-view spatial items are not broadly collapsed.
    """

    selected = config or PPEFusionConfig()
    ranked = sorted(detections, key=_rank_key)
    kept: list[Detection] = []
    suppressed: dict[int, list[Detection]] = {}
    removed: list[RejectedDetection] = []

    for candidate in ranked:
        suppressor_index: int | None = None
        method = "iou"
        overlap = 0.0
        containment = 0.0
        for index, winner in enumerate(kept):
            if candidate.class_name != winner.class_name:
                continue
            overlap = bbox_iou(candidate.bbox, winner.bbox)
            containment = bbox_intersection_over_smaller(candidate.bbox, winner.bbox)
            if overlap >= selected.iou_threshold and overlap > 0.0:
                suppressor_index = index
                break
            if (
                containment >= selected.containment_threshold
                and containment > 0.0
                and _different_sources(candidate, winner)
            ):
                suppressor_index = index
                method = "containment"
                break

        if suppressor_index is None:
            kept.append(candidate)
            continue

        winner = kept[suppressor_index]
        suppressed.setdefault(suppressor_index, []).append(candidate)
        removed.append(
            RejectedDetection(
                reason="ppe_fusion_suppressed",
                class_name=candidate.class_name,
                confidence=candidate.confidence,
                bbox=tuple(candidate.bbox),
                detail=(f"Suppressed by same-class PPE box {winner.bbox} using {method} fusion."),
                metadata={
                    **_public_detection_metadata(candidate.metadata),
                    "ppe_provenance": _provenance_entries(candidate)[: selected.provenance_limit],
                    "suppression_method": method,
                    "iou": overlap,
                    "intersection_over_smaller": containment,
                    "kept_bbox": list(winner.bbox),
                    "kept_confidence": winner.confidence,
                },
                detection=candidate,
            )
        )

    fused = tuple(
        _with_provenance(winner, suppressed.get(index, ()), selected.provenance_limit)
        for index, winner in enumerate(kept)
    )
    return PPEFusionResult(kept=fused, removed=tuple(removed))


def _rank_key(detection: Detection) -> tuple[Any, ...]:
    return (
        -detection.confidence,
        -detection.area,
        tuple(detection.bbox),
        json.dumps(detection.metadata, sort_keys=True, default=str, separators=(",", ":")),
    )


def _different_sources(first: Detection, second: Detection) -> bool:
    first_source = _source(first)
    second_source = _source(second)
    return first_source is not None and second_source is not None and first_source != second_source


def _source(detection: Detection) -> tuple[str, str] | None:
    source_kind = detection.metadata.get("source_kind")
    source_id = detection.metadata.get("source_id")
    if source_kind is None or source_id is None:
        return None
    return str(source_kind), str(source_id)


def _with_provenance(
    winner: Detection,
    suppressed: tuple[Detection, ...] | list[Detection],
    limit: int,
) -> Detection:
    provenance: list[dict[str, Any]] = []
    seen: set[str] = set()
    total_unique = 0
    for detection in (winner, *suppressed):
        for entry in _provenance_entries(detection):
            stable_entry = json.dumps(entry, sort_keys=True, default=str, separators=(",", ":"))
            if stable_entry in seen:
                continue
            seen.add(stable_entry)
            total_unique += 1
            if len(provenance) < limit:
                provenance.append(entry)

    metadata = _public_detection_metadata(winner.metadata)
    metadata["ppe_provenance"] = provenance
    metadata["ppe_fusion_count"] = total_unique
    metadata["ppe_provenance_truncated"] = total_unique > len(provenance)
    metadata["ppe_nms_suppressed_count"] = len(suppressed)
    return Detection(winner.class_name, winner.confidence, list(winner.bbox), metadata)


def _provenance_entries(detection: Detection) -> list[dict[str, Any]]:
    configured = detection.metadata.get("ppe_provenance")
    if isinstance(configured, list) and all(isinstance(entry, dict) for entry in configured):
        return [_compact_provenance_entry(detection, entry) for entry in configured]
    return [_compact_provenance_entry(detection, detection.metadata)]


def _compact_provenance_entry(
    detection: Detection,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    entry = {
        "class_name": str(metadata.get("class_name", detection.class_name)),
        "confidence": float(metadata.get("confidence", detection.confidence)),
    }
    entry.update({key: metadata[key] for key in _PROVENANCE_METADATA_KEYS if key in metadata})
    return entry


def _public_detection_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in metadata.items()
        if str(key) not in _PRIVATE_MODEL_METADATA_KEYS
    }
