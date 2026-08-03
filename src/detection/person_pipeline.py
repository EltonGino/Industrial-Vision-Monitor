from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.detection.base import Detection, Detector
from src.detection.config import PersonFixtureExclusionConfig, PersonPipelineConfig
from src.detection.fusion import person_class_aware_nms
from src.detection.geometry import (
    CropRegion,
    clip_bbox,
    clip_detection,
    extract_crop,
    frame_size_from_image,
    generate_overlapping_tiles,
    map_bbox_to_frame,
    map_detection_to_frame,
    resolve_roi,
)
from src.detection.results import (
    DetailedDetectionResult,
    DetectionRequest,
    ImageSize,
    RejectedDetection,
    detailed_result_from_detections,
    detector_compatibility_key,
)


@dataclass(frozen=True)
class PersonPassResult:
    pass_name: str
    source_kind: str
    source_id: str
    elapsed_seconds: float
    accepted: tuple[Detection, ...]
    rejected: tuple[RejectedDetection, ...]
    request: DetectionRequest
    reused_seed: bool = False


@dataclass(frozen=True)
class PersonPipelineResult:
    detections: tuple[Detection, ...]
    person_detections: tuple[Detection, ...]
    rejected: tuple[RejectedDetection, ...]
    fusion_removed: tuple[RejectedDetection, ...]
    pass_results: tuple[PersonPassResult, ...]
    pass_timings: dict[str, float]
    effective_config: PersonPipelineConfig
    tiled_enabled: bool
    reused_seed: bool

    @property
    def accepted(self) -> tuple[Detection, ...]:
        return self.person_detections


class PersonDetectionPipeline(Detector):
    """Dedicated person inference across full-frame, tile, and configured ROI passes."""

    name = "person-detection-pipeline"

    def __init__(self, detector: Detector, config: PersonPipelineConfig) -> None:
        self.detector = detector
        self.config = config

    @property
    def compatibility_key(self) -> str:
        camera_profile = self.config.camera_profile or "no-camera-profile"
        return (
            f"{self.name}:{detector_compatibility_key(self.detector)}:"
            f"{self.config.preset.value}:{camera_profile}"
        )

    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        return list(self.detect_detailed(frame, frame_index).detections)

    def expected_full_frame_request(
        self,
        frame: Any,
        frame_index: int,
        *,
        collect_confidence_rejections: bool = False,
    ) -> DetectionRequest:
        builder = getattr(self.detector, "build_request", None)
        if callable(builder):
            return builder(
                frame,
                frame_index,
                confidence_threshold=self.config.confidence_threshold,
                image_size=self.config.image_size,
                output_classes=("person",),
                source_kind="full_frame",
                source_id="full_frame",
                collect_confidence_rejections=collect_confidence_rejections,
            )
        frame_size = frame_size_from_image(frame)
        return DetectionRequest(
            frame_index=frame_index,
            frame_size=frame_size,
            frame_token=id(frame),
            detector_key=detector_compatibility_key(self.detector),
            confidence_threshold=0.0,
            candidate_confidence_floor=0.0,
            image_size=None,
            output_classes=frozenset({"person"}),
            source_kind="full_frame",
            source_id="full_frame",
        )

    def seed_from_detections(
        self,
        frame: Any,
        frame_index: int,
        detections: list[Detection] | tuple[Detection, ...],
    ) -> DetailedDetectionResult:
        """Wrap complete output already produced by this exact generic/mock detector instance."""

        return detailed_result_from_detections(
            self.detector,
            frame,
            frame_index,
            detections,
            confidence_threshold=0.0,
            image_size=None,
            output_classes=None,
        )

    def detect_detailed(
        self,
        frame: Any,
        frame_index: int,
        *,
        seeded_full_frame: DetailedDetectionResult | None = None,
        collect_confidence_rejections: bool = False,
    ) -> PersonPipelineResult:
        frame_size = frame_size_from_image(frame)
        requires_geometry = (
            self.config.tiling.enabled
            or (self.config.roi_enabled and any(roi.enabled for roi in self.config.rois))
            or bool(self.config.fixture_exclusions)
        )
        if frame_size is None and requires_geometry:
            raise ValueError(
                "Tile, ROI, and camera fixture exclusion person passes require an image with "
                "a valid shape."
            )

        pass_results: list[PersonPassResult] = []
        rejected: list[RejectedDetection] = []
        candidates: list[Detection] = []
        reused_seed = False
        base_non_person = self._seeded_non_person_detections(
            seeded_full_frame, frame, frame_index, frame_size
        )

        if self.config.full_frame:
            expected = self.expected_full_frame_request(
                frame,
                frame_index,
                collect_confidence_rejections=collect_confidence_rejections,
            )
            if seeded_full_frame is not None and seeded_full_frame.request.can_seed(expected):
                full_result = seeded_full_frame
                elapsed = 0.0
                reused_seed = True
            else:
                started = time.perf_counter()
                full_result = self._invoke_detector(
                    frame,
                    frame_index,
                    confidence_threshold=self.config.confidence_threshold,
                    image_size=self.config.image_size,
                    source_kind="full_frame",
                    source_id="full_frame",
                    collect_confidence_rejections=collect_confidence_rejections,
                )
                elapsed = time.perf_counter() - started
            if not base_non_person and full_result.request.output_classes is None:
                base_non_person = self._seeded_non_person_detections(
                    full_result, frame, frame_index, frame_size
                )
            accepted, pass_rejected = self._normalise_pass(
                full_result,
                source_kind="full_frame",
                source_id="full_frame",
                confidence_threshold=self.config.confidence_threshold,
                frame_size=frame_size,
            )
            pass_result = PersonPassResult(
                pass_name="full_frame",
                source_kind="full_frame",
                source_id="full_frame",
                elapsed_seconds=elapsed,
                accepted=accepted,
                rejected=tuple((*full_result.rejected, *pass_rejected)),
                request=expected if reused_seed else full_result.request,
                reused_seed=reused_seed,
            )
            pass_results.append(pass_result)
            candidates.extend(accepted)
            rejected.extend(pass_result.rejected)

        if self.config.tiling.enabled:
            assert frame_size is not None
            for region in generate_overlapping_tiles(
                frame_size, self.config.tiling.size, self.config.tiling.overlap
            ):
                result = self._run_crop_pass(
                    frame,
                    frame_index,
                    frame_size,
                    region,
                    confidence_threshold=self.config.confidence_threshold,
                    image_size=self.config.image_size,
                    collect_confidence_rejections=collect_confidence_rejections,
                )
                pass_results.append(result)
                candidates.extend(result.accepted)
                rejected.extend(result.rejected)

        if self.config.roi_enabled:
            if frame_size is None and any(roi.enabled for roi in self.config.rois):
                raise ValueError("ROI person passes require an image with a valid shape.")
            for roi in self.config.rois:
                if not roi.enabled:
                    continue
                assert frame_size is not None
                region = resolve_roi(roi, frame_size)
                if region is None:  # disabled ROIs are filtered above; kept for type narrowing
                    continue
                result = self._run_crop_pass(
                    frame,
                    frame_index,
                    frame_size,
                    region,
                    confidence_threshold=(
                        roi.confidence_threshold
                        if roi.confidence_threshold is not None
                        else self.config.confidence_threshold
                    ),
                    image_size=roi.image_size or self.config.image_size,
                    collect_confidence_rejections=collect_confidence_rejections,
                )
                pass_results.append(result)
                candidates.extend(result.accepted)
                rejected.extend(result.rejected)

        filtered_candidates, fixture_rejected = self._filter_camera_fixture_exclusions(
            candidates,
            frame_size,
        )
        rejected.extend(fixture_rejected)
        fusion = person_class_aware_nms(
            filtered_candidates,
            iou_threshold=self.config.nms_iou_threshold,
            containment_threshold=self.config.nms_containment_threshold,
        )
        timings = {result.pass_name: result.elapsed_seconds for result in pass_results}
        final_detections = (*fusion.kept, *base_non_person)
        return PersonPipelineResult(
            detections=final_detections,
            person_detections=fusion.kept,
            rejected=tuple(rejected),
            fusion_removed=fusion.removed,
            pass_results=tuple(pass_results),
            pass_timings=timings,
            effective_config=self.config,
            tiled_enabled=self.config.tiling.enabled,
            reused_seed=reused_seed,
        )

    def _filter_camera_fixture_exclusions(
        self,
        detections: list[Detection],
        frame_size: tuple[int, int] | None,
    ) -> tuple[list[Detection], list[RejectedDetection]]:
        """Reject mapped person boxes covered by an explicit camera fixture region."""

        if not self.config.fixture_exclusions:
            return detections, []
        if frame_size is None:  # guarded at the start of detect_detailed
            raise ValueError("Camera fixture exclusions require an image with a valid shape.")

        frame_width, frame_height = frame_size
        resolved_regions: list[tuple[PersonFixtureExclusionConfig, tuple[int, int, int, int]]] = []
        for region in self.config.fixture_exclusions:
            x1, y1, x2, y2 = region.rectangle
            resolved = clip_bbox(
                (
                    x1 * frame_width,
                    y1 * frame_height,
                    x2 * frame_width,
                    y2 * frame_height,
                ),
                frame_size,
            )
            if resolved is None:  # normalized positive-area regions should always resolve
                continue
            resolved_regions.append((region, resolved))

        accepted: list[Detection] = []
        rejected: list[RejectedDetection] = []
        for detection in detections:
            detection_area = _bbox_area(tuple(detection.bbox))
            if detection_area <= 0:
                accepted.append(detection)
                continue
            matched = False
            for region, region_bbox in resolved_regions:
                coverage = _intersection_area(tuple(detection.bbox), region_bbox) / detection_area
                if coverage < region.coverage_threshold:
                    continue
                metadata = {
                    **detection.metadata,
                    "camera_profile": self.config.camera_profile,
                    "exclusion_region": region.name,
                    "coverage": coverage,
                    "coverage_threshold": region.coverage_threshold,
                    "region_bbox": list(region_bbox),
                }
                rejected.append(
                    RejectedDetection(
                        reason="camera_exclusion_region",
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        bbox=tuple(detection.bbox),
                        detail=(
                            f"Person box coverage {coverage:.4f} meets camera fixture "
                            f"exclusion '{region.name}' threshold "
                            f"{region.coverage_threshold:.4f}."
                        ),
                        metadata=metadata,
                        detection=Detection(
                            detection.class_name,
                            detection.confidence,
                            list(detection.bbox),
                            metadata,
                        ),
                    )
                )
                matched = True
                break
            if not matched:
                accepted.append(detection)
        return accepted, rejected

    def _seeded_non_person_detections(
        self,
        seed: DetailedDetectionResult | None,
        frame: Any,
        frame_index: int,
        frame_size: tuple[int, int] | None,
    ) -> tuple[Detection, ...]:
        if seed is None or (
            seed.request.frame_index != frame_index
            or seed.request.frame_token != id(frame)
            or seed.request.frame_size != frame_size
        ):
            return ()
        preserved: list[Detection] = []
        for detection in seed.accepted:
            if detection.class_name == "person":
                continue
            clipped = clip_detection(detection, frame_size) if frame_size is not None else detection
            if clipped is not None:
                preserved.append(clipped)
        return tuple(preserved)

    def _run_crop_pass(
        self,
        frame: Any,
        frame_index: int,
        frame_size: tuple[int, int],
        region: CropRegion,
        *,
        confidence_threshold: float,
        image_size: ImageSize,
        collect_confidence_rejections: bool,
    ) -> PersonPassResult:
        crop = extract_crop(frame, region)
        started = time.perf_counter()
        native = self._invoke_detector(
            crop,
            frame_index,
            confidence_threshold=confidence_threshold,
            image_size=image_size,
            source_kind=region.kind,
            source_id=region.name,
            collect_confidence_rejections=collect_confidence_rejections,
        )
        elapsed = time.perf_counter() - started
        local_accepted, normalisation_rejected = self._normalise_pass(
            native,
            source_kind=region.kind,
            source_id=region.name,
            confidence_threshold=confidence_threshold,
            frame_size=(region.width, region.height),
        )
        mapped: list[Detection] = []
        mapping_rejected: list[RejectedDetection] = []
        for detection in local_accepted:
            internal_boundary_sides = _internal_tile_boundary_sides(detection, region, frame_size)
            if internal_boundary_sides:
                mapping_rejected.append(
                    RejectedDetection(
                        reason="tile_internal_boundary",
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        bbox=tuple(detection.bbox),
                        detail=(
                            "Tile person box touches internal crop boundary side(s): "
                            f"{', '.join(internal_boundary_sides)}."
                        ),
                        metadata={
                            **detection.metadata,
                            "internal_boundary_sides": list(internal_boundary_sides),
                            "tile_bbox": list(region.bbox),
                            "frame_size": list(frame_size),
                        },
                        detection=detection,
                    )
                )
                continue
            full_frame_detection = map_detection_to_frame(detection, region, frame_size)
            if full_frame_detection is None:
                mapping_rejected.append(
                    RejectedDetection(
                        reason=(
                            "outside_polygon_roi"
                            if region.polygon is not None
                            else "invalid_mapped_bbox"
                        ),
                        class_name=detection.class_name,
                        confidence=detection.confidence,
                        bbox=tuple(detection.bbox),
                        detail=f"Detection could not be mapped from {region.kind} '{region.name}'.",
                        metadata=dict(detection.metadata),
                        detection=detection,
                    )
                )
                continue
            mapped.append(full_frame_detection)
        all_rejected = tuple(
            _map_rejection_to_frame(rejection, region, frame_size)
            for rejection in (*native.rejected, *normalisation_rejected, *mapping_rejected)
        )
        return PersonPassResult(
            pass_name=f"{region.kind}:{region.name}",
            source_kind=region.kind,
            source_id=region.name,
            elapsed_seconds=elapsed,
            accepted=tuple(mapped),
            rejected=all_rejected,
            request=native.request,
        )

    def _invoke_detector(
        self,
        frame: Any,
        frame_index: int,
        *,
        confidence_threshold: float,
        image_size: ImageSize,
        source_kind: str,
        source_id: str,
        collect_confidence_rejections: bool,
    ) -> DetailedDetectionResult:
        detailed = getattr(self.detector, "detect_detailed", None)
        if callable(detailed):
            return detailed(
                frame,
                frame_index,
                confidence_threshold=confidence_threshold,
                image_size=image_size,
                output_classes=("person",),
                source_kind=source_kind,
                source_id=source_id,
                collect_confidence_rejections=collect_confidence_rejections,
            )
        detections = self.detector.detect(frame, frame_index)
        return detailed_result_from_detections(
            self.detector,
            frame,
            frame_index,
            detections,
            confidence_threshold=0.0,
            image_size=None,
            output_classes=None,
            source_kind=source_kind,
            source_id=source_id,
        )

    def _normalise_pass(
        self,
        result: DetailedDetectionResult,
        *,
        source_kind: str,
        source_id: str,
        confidence_threshold: float,
        frame_size: tuple[int, int] | None,
    ) -> tuple[tuple[Detection, ...], tuple[RejectedDetection, ...]]:
        accepted: list[Detection] = []
        rejected: list[RejectedDetection] = []
        for detection in result.accepted:
            if detection.class_name != "person":
                rejected.append(
                    _rejection(
                        detection,
                        "output_not_allowed",
                        "Dedicated person passes accept only canonical person detections.",
                    )
                )
                continue
            if detection.confidence < confidence_threshold:
                rejected.append(
                    _rejection(
                        detection,
                        "confidence_below_threshold",
                        f"Confidence is below the person threshold {confidence_threshold:.4f}.",
                    )
                )
                continue
            clipped = clip_detection(detection, frame_size) if frame_size is not None else detection
            if clipped is None:
                rejected.append(
                    _rejection(
                        detection,
                        "outside_frame_or_empty",
                        "Person box is empty or outside its inference image.",
                    )
                )
                continue
            metadata = dict(clipped.metadata)
            metadata.update(
                {
                    "detector_key": detector_compatibility_key(self.detector),
                    "source_kind": source_kind,
                    "source_id": source_id,
                }
            )
            metadata["provenance"] = [
                {
                    "detector": metadata.get("detector", self.detector.name),
                    "detector_key": metadata["detector_key"],
                    "source_kind": source_kind,
                    "source_id": source_id,
                }
            ]
            accepted.append(Detection("person", clipped.confidence, list(clipped.bbox), metadata))
        return tuple(accepted), tuple(rejected)


def _rejection(detection: Detection, reason: str, detail: str) -> RejectedDetection:
    return RejectedDetection(
        reason=reason,
        class_name=detection.class_name,
        confidence=detection.confidence,
        bbox=tuple(detection.bbox),
        detail=detail,
        metadata=dict(detection.metadata),
        detection=detection,
    )


def _internal_tile_boundary_sides(
    detection: Detection,
    region: CropRegion,
    frame_size: tuple[int, int],
) -> tuple[str, ...]:
    """Return crop edges that truncate a tile detection inside the source frame."""

    if region.kind != "tile":
        return ()
    x1, y1, x2, y2 = detection.bbox
    frame_width, frame_height = frame_size
    crop_left, crop_top, crop_right, crop_bottom = region.bbox
    sides: list[str] = []
    if x1 <= 0 and crop_left > 0:
        sides.append("left")
    if y1 <= 0 and crop_top > 0:
        sides.append("top")
    if x2 >= region.width and crop_right < frame_width:
        sides.append("right")
    if y2 >= region.height and crop_bottom < frame_height:
        sides.append("bottom")
    return tuple(sides)


def _map_rejection_to_frame(
    rejection: RejectedDetection,
    region: CropRegion,
    frame_size: tuple[int, int],
) -> RejectedDetection:
    local_bbox = (
        rejection.bbox
        if rejection.bbox is not None
        else tuple(rejection.detection.bbox)
        if rejection.detection is not None
        else None
    )
    mapped_bbox = (
        map_bbox_to_frame(local_bbox, region, frame_size) if local_bbox is not None else None
    )
    metadata = {
        **rejection.metadata,
        "source_kind": region.kind,
        "source_id": region.name,
        "crop_bbox": list(region.bbox),
    }
    if local_bbox is not None:
        metadata["local_bbox"] = list(local_bbox)
    mapped_detection = None
    if rejection.detection is not None and mapped_bbox is not None:
        detection_metadata = dict(rejection.detection.metadata)
        detection_metadata.update(metadata)
        mapped_detection = Detection(
            rejection.detection.class_name,
            rejection.detection.confidence,
            list(mapped_bbox),
            detection_metadata,
        )
    return RejectedDetection(
        reason=rejection.reason,
        class_name=rejection.class_name,
        confidence=rejection.confidence,
        bbox=mapped_bbox,
        detail=rejection.detail,
        metadata=metadata,
        detection=mapped_detection,
    )


def _bbox_area(bbox: tuple[int, int, int, int]) -> int:
    return max(0, bbox[2] - bbox[0]) * max(0, bbox[3] - bbox[1])


def _intersection_area(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> int:
    width = max(0, min(first[2], second[2]) - max(first[0], second[0]))
    height = max(0, min(first[3], second[3]) - max(first[1], second[1]))
    return width * height
