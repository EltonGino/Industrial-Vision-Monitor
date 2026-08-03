from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.detection.base import Detection

ImageSize = int | tuple[int, int] | None


@dataclass(frozen=True)
class DetectionView:
    """One image and its provenance for ordered detector batch inference."""

    image: Any
    frame_index: int
    source_kind: str = "full_frame"
    source_id: str = "full_frame"


@dataclass(frozen=True)
class DetectionRequest:
    """Effective settings and frame identity for one detector invocation."""

    frame_index: int
    frame_size: tuple[int, int] | None
    frame_token: int
    detector_key: str
    confidence_threshold: float
    candidate_confidence_floor: float
    image_size: ImageSize
    output_classes: frozenset[str] | None
    source_kind: str = "full_frame"
    source_id: str = "full_frame"

    def can_seed(self, expected: DetectionRequest) -> bool:
        """Return whether this result contains every candidate needed by ``expected``.

        A lower-confidence seed can safely serve a stricter request because candidates can
        be filtered again. Image size, model identity, frame identity, and class coverage
        must otherwise match exactly.
        """

        if (
            self.frame_index != expected.frame_index
            or self.frame_size != expected.frame_size
            or self.frame_token != expected.frame_token
            or self.detector_key != expected.detector_key
            or self.image_size != expected.image_size
            or self.source_kind != "full_frame"
            or expected.source_kind != "full_frame"
            or self.confidence_threshold > expected.confidence_threshold
            or self.candidate_confidence_floor > expected.candidate_confidence_floor
        ):
            return False
        if expected.output_classes is None:
            return self.output_classes is None
        return self.output_classes is None or expected.output_classes.issubset(self.output_classes)


@dataclass(frozen=True)
class RejectedDetection:
    """A detector candidate excluded from canonical output, with an actionable reason."""

    reason: str
    class_name: str | None = None
    confidence: float | None = None
    bbox: tuple[int, int, int, int] | None = None
    detail: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    detection: Detection | None = None


@dataclass(frozen=True)
class DetailedDetectionResult:
    """Accepted and rejected candidates produced by a single model pass."""

    accepted: tuple[Detection, ...]
    rejected: tuple[RejectedDetection, ...]
    request: DetectionRequest

    @property
    def detections(self) -> tuple[Detection, ...]:
        """Compatibility alias used by diagnostics and composite pipelines."""

        return self.accepted


def detector_compatibility_key(detector: Any) -> str:
    configured = getattr(detector, "compatibility_key", None)
    if isinstance(configured, str) and configured:
        return configured
    name = str(getattr(detector, "name", type(detector).__qualname__))
    return f"{type(detector).__module__}.{type(detector).__qualname__}:{name}:{id(detector)}"


def detailed_result_from_detections(
    detector: Any,
    frame: Any,
    frame_index: int,
    detections: list[Detection] | tuple[Detection, ...],
    *,
    confidence_threshold: float = 0.0,
    image_size: ImageSize = None,
    output_classes: frozenset[str] | None = None,
    source_kind: str = "full_frame",
    source_id: str = "full_frame",
) -> DetailedDetectionResult:
    """Wrap an already-computed complete pass, primarily for deterministic detectors.

    Callers must provide the threshold at which the supplied output was complete. Real
    YOLO callers should use ``YoloDetector.detect_detailed`` so model-side filtering and
    image-size compatibility remain truthful.
    """

    shape = getattr(frame, "shape", None)
    frame_size = (
        (int(shape[1]), int(shape[0]))
        if shape is not None and len(shape) >= 2 and int(shape[0]) > 0 and int(shape[1]) > 0
        else None
    )
    request = DetectionRequest(
        frame_index=frame_index,
        frame_size=frame_size,
        frame_token=id(frame),
        detector_key=detector_compatibility_key(detector),
        confidence_threshold=float(confidence_threshold),
        candidate_confidence_floor=float(confidence_threshold),
        image_size=image_size,
        output_classes=output_classes,
        source_kind=source_kind,
        source_id=source_id,
    )
    return DetailedDetectionResult(accepted=tuple(detections), rejected=(), request=request)
