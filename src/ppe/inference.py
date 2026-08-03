from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.detection.base import Detection, Detector
from src.detection.geometry import (
    CropRegion,
    clip_bbox,
    clip_detection,
    extract_crop,
    frame_size_from_image,
    map_detection_to_frame,
)
from src.detection.results import (
    DetailedDetectionResult,
    DetectionView,
    RejectedDetection,
    detailed_result_from_detections,
)
from src.ppe.fusion import PPEFusionConfig, PPEFusionResult, fuse_ppe_detections
from src.tracking.base import Track

PPE_OUTPUT_CLASSES = (
    "helmet",
    "vest",
    "gloves",
    "boots",
    "goggles",
    "no_helmet",
    "no_vest",
    "no_gloves",
    "no_boots",
    "no_goggles",
)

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


@dataclass(frozen=True)
class WorkerCropConfig:
    enabled: bool = True
    padding_x_ratio: float = 0.20
    padding_top_ratio: float = 0.20
    padding_bottom_ratio: float = 0.20
    min_person_width_px: int = 24
    min_person_height_px: int = 80
    max_crops_per_frame: int = 12
    boundary_margin_px: int = 1

    def __post_init__(self) -> None:
        for name, value in {
            "padding_x_ratio": self.padding_x_ratio,
            "padding_top_ratio": self.padding_top_ratio,
            "padding_bottom_ratio": self.padding_bottom_ratio,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"PPE worker-crop {name} must be between 0 and 1.")
        if self.min_person_width_px < 1:
            raise ValueError("PPE worker-crop min_person_width_px must be at least 1.")
        if self.min_person_height_px < 1:
            raise ValueError("PPE worker-crop min_person_height_px must be at least 1.")
        if self.max_crops_per_frame < 0:
            raise ValueError("PPE worker-crop max_crops_per_frame must be non-negative.")
        if self.boundary_margin_px < 0:
            raise ValueError("PPE worker-crop boundary_margin_px must be non-negative.")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> WorkerCropConfig:
        values = payload or {}
        return cls(
            enabled=bool(values.get("enabled", True)),
            padding_x_ratio=float(values.get("padding_x_ratio", 0.20)),
            padding_top_ratio=float(values.get("padding_top_ratio", 0.20)),
            padding_bottom_ratio=float(values.get("padding_bottom_ratio", 0.20)),
            min_person_width_px=int(values.get("min_person_width_px", 24)),
            min_person_height_px=int(values.get("min_person_height_px", 80)),
            max_crops_per_frame=int(values.get("max_crops_per_frame", 12)),
            boundary_margin_px=int(values.get("boundary_margin_px", 1)),
        )


def resolve_worker_crop_region(
    person_bbox: Sequence[float | int],
    frame_size: tuple[int, int],
    config: WorkerCropConfig,
    *,
    name: str,
) -> tuple[CropRegion, bool] | None:
    """Resolve the padded worker crop used by both production inference and training export."""

    if len(person_bbox) != 4:
        raise ValueError("PPE worker crop requires one xyxy person box.")
    x1, y1, x2, y2 = (float(value) for value in person_bbox)
    width = x2 - x1
    height = y2 - y1
    if width < config.min_person_width_px or height < config.min_person_height_px:
        return None
    raw = (
        x1 - width * config.padding_x_ratio,
        y1 - height * config.padding_top_ratio,
        x2 + width * config.padding_x_ratio,
        y2 + height * config.padding_bottom_ratio,
    )
    clipped = clip_bbox(raw, frame_size)
    if clipped is None:
        return None
    frame_width, frame_height = frame_size
    frame_clipped = raw[0] < 0 or raw[1] < 0 or raw[2] > frame_width or raw[3] > frame_height
    return CropRegion(name=name, kind="worker_crop", bbox=clipped), frame_clipped


@dataclass(frozen=True)
class PPEInferenceConfig:
    full_frame_enabled: bool = True
    worker_crops: WorkerCropConfig = field(default_factory=WorkerCropConfig)
    batch_size: int = 4
    image_size: int = 640
    confidence_threshold: float | None = None
    fusion: PPEFusionConfig = field(default_factory=PPEFusionConfig)

    def __post_init__(self) -> None:
        if not self.full_frame_enabled and (
            not self.worker_crops.enabled or self.worker_crops.max_crops_per_frame == 0
        ):
            raise ValueError("PPE inference must enable a full-frame or worker-crop view.")
        if self.batch_size < 1:
            raise ValueError("PPE inference batch_size must be at least 1.")
        if not 320 <= self.image_size <= 4096:
            raise ValueError("PPE inference image_size must be between 320 and 4096.")
        if self.confidence_threshold is not None and not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("PPE inference confidence_threshold must be between 0 and 1.")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any] | None) -> PPEInferenceConfig:
        values = payload or {}
        worker_payload = values.get("worker_crops", {})
        if not isinstance(worker_payload, Mapping):
            raise ValueError("PPE inference worker_crops must be a mapping.")
        fusion_payload = values.get("fusion", {})
        if not isinstance(fusion_payload, Mapping):
            raise ValueError("PPE inference fusion must be a mapping.")
        raw_confidence = values.get("confidence_threshold")
        return cls(
            full_frame_enabled=bool(values.get("full_frame_enabled", True)),
            worker_crops=WorkerCropConfig.from_mapping(worker_payload),
            batch_size=int(values.get("batch_size", 4)),
            image_size=int(values.get("image_size", 640)),
            confidence_threshold=(None if raw_confidence is None else float(raw_confidence)),
            fusion=PPEFusionConfig(
                iou_threshold=float(fusion_payload.get("iou_threshold", 0.55)),
                containment_threshold=float(fusion_payload.get("containment_threshold", 0.85)),
                provenance_limit=int(fusion_payload.get("provenance_limit", 16)),
            ),
        )


@dataclass(frozen=True)
class PPEPassResult:
    source_kind: str
    source_id: str
    source_track_id: int | None
    crop_bbox: tuple[int, int, int, int] | None
    crop_frame_clipped: bool
    accepted: tuple[Detection, ...]
    rejected: tuple[RejectedDetection, ...]


@dataclass(frozen=True)
class PPEInferenceResult:
    detections: tuple[Detection, ...]
    raw_detections: tuple[Detection, ...]
    fusion_removed: tuple[RejectedDetection, ...]
    rejected: tuple[RejectedDetection, ...]
    pass_results: tuple[PPEPassResult, ...]
    selected_track_ids: tuple[int, ...]
    skipped_track_ids: tuple[int, ...]
    detector_calls: int
    used_batch_inference: bool

    @property
    def accepted(self) -> tuple[Detection, ...]:
        return self.detections


@dataclass(frozen=True)
class _PPEView:
    image: Any
    source_kind: str
    source_id: str
    source_track_id: int | None = None
    region: CropRegion | None = None
    crop_frame_clipped: bool = False


class WorkerCropPPEPipeline:
    """Run PPE inference on a full frame and bounded crops of confirmed workers."""

    def __init__(
        self,
        detector: Detector,
        config: PPEInferenceConfig | None = None,
        *,
        output_classes: Sequence[str] = PPE_OUTPUT_CLASSES,
    ) -> None:
        self.detector = detector
        self.config = config or PPEInferenceConfig()
        configured_output = getattr(detector, "output_classes", None)
        requested = tuple(dict.fromkeys(str(item) for item in output_classes))
        self.output_classes = (
            tuple(item for item in requested if item in configured_output)
            if configured_output is not None
            else requested
        )
        if not self.output_classes:
            raise ValueError("PPE inference output class allowlist must not be empty.")

    def detect(
        self,
        frame: Any,
        frame_index: int,
        confirmed_tracks: Sequence[Track],
    ) -> PPEInferenceResult:
        if frame_index < 0:
            raise ValueError("PPE inference frame_index must be non-negative.")
        frame_size = frame_size_from_image(frame)
        if frame_size is None:
            raise ValueError("PPE worker-crop inference requires an image with a valid shape.")

        views, selected_ids, skipped_ids = self._build_views(
            frame,
            frame_size,
            confirmed_tracks,
        )
        native_results, detector_calls, used_batch = self._invoke_views(views, frame_index)
        pass_results: list[PPEPassResult] = []
        raw: list[Detection] = []
        rejected: list[RejectedDetection] = []
        for view, native in zip(views, native_results, strict=True):
            mapped = tuple(
                detection
                for detection in (
                    self._map_detection(item, view, frame_size) for item in native.accepted
                )
                if detection is not None
            )
            pass_results.append(
                PPEPassResult(
                    source_kind=view.source_kind,
                    source_id=view.source_id,
                    source_track_id=view.source_track_id,
                    crop_bbox=view.region.bbox if view.region is not None else None,
                    crop_frame_clipped=view.crop_frame_clipped,
                    accepted=mapped,
                    rejected=tuple(native.rejected),
                )
            )
            raw.extend(mapped)
            rejected.extend(native.rejected)

        fusion: PPEFusionResult = fuse_ppe_detections(raw, config=self.config.fusion)
        return PPEInferenceResult(
            detections=fusion.kept,
            raw_detections=tuple(raw),
            fusion_removed=fusion.removed,
            rejected=tuple(rejected),
            pass_results=tuple(pass_results),
            selected_track_ids=selected_ids,
            skipped_track_ids=skipped_ids,
            detector_calls=detector_calls,
            used_batch_inference=used_batch,
        )

    def _build_views(
        self,
        frame: Any,
        frame_size: tuple[int, int],
        tracks: Sequence[Track],
    ) -> tuple[list[_PPEView], tuple[int, ...], tuple[int, ...]]:
        track_ids = [track.track_id for track in tracks]
        if len(track_ids) != len(set(track_ids)):
            raise ValueError("PPE worker-crop inference requires unique confirmed track IDs.")

        views: list[_PPEView] = []
        if self.config.full_frame_enabled:
            views.append(
                _PPEView(
                    image=frame,
                    source_kind="full_frame",
                    source_id="ppe_full_frame",
                )
            )

        selected: list[int] = []
        skipped: list[int] = []
        seen_crop_boxes: set[tuple[int, int, int, int]] = set()
        crop_limit = self.config.worker_crops.max_crops_per_frame
        for track in sorted(tracks, key=lambda item: item.track_id):
            region_and_clipping = self._worker_region(track, frame_size)
            if not self.config.worker_crops.enabled or region_and_clipping is None:
                skipped.append(track.track_id)
                continue
            if len(selected) >= crop_limit:
                skipped.append(track.track_id)
                continue
            region, frame_clipped = region_and_clipping
            if region.bbox in seen_crop_boxes:
                skipped.append(track.track_id)
                continue
            seen_crop_boxes.add(region.bbox)
            selected.append(track.track_id)
            views.append(
                _PPEView(
                    image=extract_crop(frame, region),
                    source_kind="worker_crop",
                    source_id=f"track_{track.track_id}",
                    source_track_id=track.track_id,
                    region=region,
                    crop_frame_clipped=frame_clipped,
                )
            )
        return views, tuple(selected), tuple(skipped)

    def _worker_region(
        self,
        track: Track,
        frame_size: tuple[int, int],
    ) -> tuple[CropRegion, bool] | None:
        return resolve_worker_crop_region(
            track.bbox,
            frame_size,
            self.config.worker_crops,
            name=f"track_{track.track_id}",
        )

    def _invoke_views(
        self,
        views: Sequence[_PPEView],
        frame_index: int,
    ) -> tuple[tuple[DetailedDetectionResult, ...], int, bool]:
        if not views:
            return (), 0, False
        batch_method = getattr(self.detector, "detect_batch_detailed", None)
        if callable(batch_method):
            results = self._invoke_detector_batch(batch_method, views, frame_index)
            if len(results) != len(views):
                raise RuntimeError(
                    "PPE detector batch result count did not match its input view count."
                )
            model_calls = (len(views) + self.config.batch_size - 1) // self.config.batch_size
            return results, model_calls, True

        sequential = tuple(self._invoke_detector(view, frame_index) for view in views)
        return sequential, len(sequential), False

    def _invoke_detector_batch(
        self,
        batch_method: Any,
        views: Sequence[_PPEView],
        frame_index: int,
    ) -> tuple[DetailedDetectionResult, ...]:
        """Invoke the shared batch contract; kept isolated while the adapter stays optional."""

        return tuple(
            batch_method(
                [
                    DetectionView(
                        image=view.image,
                        frame_index=frame_index,
                        source_kind=view.source_kind,
                        source_id=view.source_id,
                    )
                    for view in views
                ],
                confidence_threshold=self.config.confidence_threshold,
                image_size=self.config.image_size,
                output_classes=self.output_classes,
                batch_size=self.config.batch_size,
            )
        )

    def _invoke_detector(
        self,
        view: _PPEView,
        frame_index: int,
    ) -> DetailedDetectionResult:
        detailed = getattr(self.detector, "detect_detailed", None)
        if callable(detailed):
            return detailed(
                view.image,
                frame_index,
                confidence_threshold=self.config.confidence_threshold,
                image_size=self.config.image_size,
                output_classes=self.output_classes,
                source_kind=view.source_kind,
                source_id=view.source_id,
            )
        allowed = frozenset(self.output_classes)
        detections = tuple(
            detection
            for detection in self.detector.detect(view.image, frame_index)
            if detection.class_name in allowed
        )
        return detailed_result_from_detections(
            self.detector,
            view.image,
            frame_index,
            detections,
            confidence_threshold=0.0,
            image_size=self.config.image_size,
            output_classes=allowed,
            source_kind=view.source_kind,
            source_id=view.source_id,
        )

    def _map_detection(
        self,
        detection: Detection,
        view: _PPEView,
        frame_size: tuple[int, int],
    ) -> Detection | None:
        if detection.class_name not in self.output_classes:
            return None
        if view.region is None:
            clipped = clip_detection(detection, frame_size)
            if clipped is None:
                return None
            metadata = {
                **_public_detection_metadata(clipped.metadata),
                "source_kind": view.source_kind,
                "source_id": view.source_id,
                "crop_boundary_touches": [],
            }
            metadata["ppe_provenance"] = [_provenance_entry(clipped, metadata)]
            return Detection(
                clipped.class_name,
                clipped.confidence,
                list(clipped.bbox),
                metadata,
            )

        crop_size = (view.region.width, view.region.height)
        local = clip_detection(detection, crop_size)
        if local is None:
            return None
        boundary_touches = _crop_boundary_touches(
            local.bbox,
            crop_size,
            self.config.worker_crops.boundary_margin_px,
        )
        mapped = map_detection_to_frame(local, view.region, frame_size)
        if mapped is None:
            return None
        metadata = {
            **_public_detection_metadata(mapped.metadata),
            "source_kind": "worker_crop",
            "source_id": view.source_id,
            "source_track_id": view.source_track_id,
            "crop_bbox": list(view.region.bbox),
            "local_bbox": list(local.bbox),
            "crop_frame_clipped": view.crop_frame_clipped,
            "crop_boundary_touches": list(boundary_touches),
        }
        metadata["ppe_provenance"] = [_provenance_entry(mapped, metadata)]
        return Detection(mapped.class_name, mapped.confidence, list(mapped.bbox), metadata)


def _crop_boundary_touches(
    bbox: list[int],
    crop_size: tuple[int, int],
    margin_px: int,
) -> tuple[str, ...]:
    x1, y1, x2, y2 = bbox
    width, height = crop_size
    sides: list[str] = []
    if x1 <= margin_px:
        sides.append("left")
    if y1 <= margin_px:
        sides.append("top")
    if x2 >= width - margin_px:
        sides.append("right")
    if y2 >= height - margin_px:
        sides.append("bottom")
    return tuple(sides)


def _public_detection_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return {
        str(key): value
        for key, value in metadata.items()
        if str(key) not in _PRIVATE_MODEL_METADATA_KEYS
    }


def _provenance_entry(
    detection: Detection,
    metadata: Mapping[str, Any],
) -> dict[str, Any]:
    entry = {
        "class_name": detection.class_name,
        "confidence": detection.confidence,
    }
    entry.update(
        {
            key: metadata[key]
            for key in (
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
            if key in metadata
        }
    )
    return entry
