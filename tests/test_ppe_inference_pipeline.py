from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from src.detection.base import Detection, Detector
from src.detection.results import (
    DetailedDetectionResult,
    DetectionView,
    detailed_result_from_detections,
)
from src.ppe.fusion import PPEFusionConfig, fuse_ppe_detections
from src.ppe.inference import (
    PPEInferenceConfig,
    WorkerCropConfig,
    WorkerCropPPEPipeline,
)
from src.tracking.base import Track


def _track(track_id: int, bbox: list[int]) -> Track:
    return Track(
        track_id=track_id,
        bbox=bbox,
        confidence=0.9,
        first_seen_frame=0,
        last_seen_frame=10,
    )


@dataclass
class ScriptedPPEDetector(Detector):
    outputs: dict[str, list[Detection]]
    output_classes: frozenset[str] | None = None
    calls: list[str] = field(default_factory=list)
    confidence_thresholds: list[float | None] = field(default_factory=list)
    name: str = "scripted-ppe"

    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        return []

    def detect_detailed(
        self,
        frame: Any,
        frame_index: int,
        *,
        confidence_threshold: float | None,
        image_size: int,
        output_classes: tuple[str, ...],
        source_kind: str,
        source_id: str,
    ) -> DetailedDetectionResult:
        self.calls.append(source_id)
        self.confidence_thresholds.append(confidence_threshold)
        allowed = frozenset(output_classes)
        detections = [
            detection
            for detection in self.outputs.get(source_id, ())
            if detection.class_name in allowed
        ]
        return detailed_result_from_detections(
            self,
            frame,
            frame_index,
            detections,
            confidence_threshold=confidence_threshold or 0.0,
            image_size=image_size,
            output_classes=allowed,
            source_kind=source_kind,
            source_id=source_id,
        )


@dataclass
class BatchedPPEDetector(ScriptedPPEDetector):
    batch_calls: list[tuple[str, ...]] = field(default_factory=list)

    def detect_batch_detailed(
        self,
        views: list[DetectionView],
        *,
        confidence_threshold: float | None,
        image_size: int,
        output_classes: tuple[str, ...],
        batch_size: int,
    ) -> tuple[DetailedDetectionResult, ...]:
        self.batch_calls.extend(
            tuple(view.source_id for view in views[offset : offset + batch_size])
            for offset in range(0, len(views), batch_size)
        )
        return tuple(
            self.detect_detailed(
                view.image,
                view.frame_index,
                confidence_threshold=confidence_threshold,
                image_size=image_size,
                output_classes=output_classes,
                source_kind=view.source_kind,
                source_id=view.source_id,
            )
            for view in views
        )


def test_ppe_inference_config_validates_worker_crop_settings() -> None:
    config = PPEInferenceConfig.from_mapping(
        {
            "full_frame_enabled": False,
            "batch_size": 3,
            "image_size": 960,
            "confidence_threshold": 0.45,
            "worker_crops": {
                "padding_x_ratio": 0.2,
                "padding_top_ratio": 0.2,
                "padding_bottom_ratio": 0.2,
                "max_crops_per_frame": 6,
            },
        }
    )

    assert config.worker_crops.padding_x_ratio == 0.2
    assert config.worker_crops.padding_top_ratio == 0.2
    assert config.worker_crops.padding_bottom_ratio == 0.2
    assert config.batch_size == 3
    assert config.image_size == 960
    assert config.confidence_threshold == 0.45

    with pytest.raises(ValueError, match="padding_x_ratio"):
        WorkerCropConfig(padding_x_ratio=1.1)
    with pytest.raises(ValueError, match="must enable"):
        PPEInferenceConfig(
            full_frame_enabled=False,
            worker_crops=WorkerCropConfig(enabled=False),
        )


def test_worker_crop_maps_boxes_and_records_clipping_and_boundaries() -> None:
    detector = ScriptedPPEDetector(
        {
            "track_7": [
                Detection("vest", 0.82, [10, 20, 50, 100]),
                Detection("no_gloves", 0.73, [0, 35, 20, 65]),
            ]
        }
    )
    config = PPEInferenceConfig(
        full_frame_enabled=False,
        worker_crops=WorkerCropConfig(
            padding_x_ratio=0.20,
            padding_top_ratio=0.20,
            padding_bottom_ratio=0.20,
            min_person_width_px=1,
            min_person_height_px=1,
        ),
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    result = WorkerCropPPEPipeline(detector, config).detect(
        frame,
        10,
        [_track(7, [0, 10, 50, 110])],
    )

    assert result.selected_track_ids == (7,)
    assert len(result.pass_results) == 1
    assert result.pass_results[0].crop_bbox == (0, 0, 60, 130)
    mapped = {detection.class_name: detection for detection in result.detections}
    assert mapped["vest"].bbox == [10, 20, 50, 100]
    assert mapped["vest"].metadata["source_kind"] == "worker_crop"
    assert mapped["vest"].metadata["source_id"] == "track_7"
    assert mapped["vest"].metadata["source_track_id"] == 7
    assert mapped["vest"].metadata["crop_bbox"] == [0, 0, 60, 130]
    assert mapped["vest"].metadata["local_bbox"] == [10, 20, 50, 100]
    assert mapped["vest"].metadata["crop_frame_clipped"] is True
    assert mapped["vest"].metadata["crop_boundary_touches"] == []
    assert mapped["no_gloves"].metadata["crop_boundary_touches"] == ["left"]
    assert detector.confidence_thresholds == [None]


def test_crop_selection_is_track_id_ordered_bounded_and_filters_small_people() -> None:
    detector = ScriptedPPEDetector({})
    config = PPEInferenceConfig(
        full_frame_enabled=False,
        worker_crops=WorkerCropConfig(
            min_person_width_px=20,
            min_person_height_px=40,
            max_crops_per_frame=2,
        ),
    )
    frame = np.zeros((300, 400, 3), dtype=np.uint8)
    tracks = [
        _track(9, [300, 20, 360, 180]),
        _track(1, [20, 20, 80, 180]),
        _track(7, [200, 20, 260, 180]),
        _track(2, [100, 20, 110, 50]),
    ]

    result = WorkerCropPPEPipeline(detector, config).detect(frame, 2, tracks)

    assert result.selected_track_ids == (1, 7)
    assert result.skipped_track_ids == (2, 9)
    assert detector.calls == ["track_1", "track_7"]


def test_batch_capability_is_used_in_configured_chunks() -> None:
    detector = BatchedPPEDetector({})
    config = PPEInferenceConfig(
        batch_size=2,
        worker_crops=WorkerCropConfig(
            min_person_width_px=1,
            min_person_height_px=1,
            max_crops_per_frame=4,
        ),
    )
    frame = np.zeros((300, 500, 3), dtype=np.uint8)
    tracks = [
        _track(track_id, [track_id * 80, 20, track_id * 80 + 50, 180]) for track_id in range(1, 5)
    ]

    result = WorkerCropPPEPipeline(detector, config).detect(frame, 3, tracks)

    assert result.used_batch_inference is True
    assert result.detector_calls == 3
    assert detector.batch_calls == [
        ("ppe_full_frame", "track_1"),
        ("track_2", "track_3"),
        ("track_4",),
    ]


def test_sequential_detailed_fallback_preserves_view_order() -> None:
    detector = ScriptedPPEDetector({})
    config = PPEInferenceConfig(
        worker_crops=WorkerCropConfig(
            min_person_width_px=1,
            min_person_height_px=1,
            max_crops_per_frame=2,
        )
    )
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    result = WorkerCropPPEPipeline(detector, config).detect(
        frame,
        4,
        [_track(5, [150, 20, 200, 180]), _track(2, [20, 20, 70, 180])],
    )

    assert result.used_batch_inference is False
    assert result.detector_calls == 3
    assert detector.calls == ["ppe_full_frame", "track_2", "track_5"]


def test_full_frame_and_worker_crop_duplicates_fuse_once_with_provenance() -> None:
    oversized_detector_key = '{"model_path":"' + "x" * 2_000 + '"}'
    private_metadata = {
        "detector": "scripted-ppe",
        "detector_key": oversized_detector_key,
        "model_config": {"class_aliases": ["large"] * 100},
        "raw_class_name": "Vest",
    }
    detector = ScriptedPPEDetector(
        {
            "ppe_full_frame": [Detection("vest", 0.72, [50, 50, 90, 110], private_metadata)],
            "track_3": [Detection("vest", 0.91, [20, 20, 60, 80], private_metadata)],
        }
    )
    config = PPEInferenceConfig(
        worker_crops=WorkerCropConfig(
            padding_x_ratio=0.0,
            padding_top_ratio=0.0,
            padding_bottom_ratio=0.0,
            min_person_width_px=1,
            min_person_height_px=1,
        )
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    result = WorkerCropPPEPipeline(detector, config).detect(
        frame,
        5,
        [_track(3, [30, 30, 130, 160])],
    )

    assert len(result.raw_detections) == 2
    assert len(result.detections) == 1
    assert result.detections[0].bbox == [50, 50, 90, 110]
    assert result.detections[0].confidence == 0.91
    assert result.detections[0].metadata["ppe_fusion_count"] == 2
    provenance = result.detections[0].metadata["ppe_provenance"]
    assert {entry["source_kind"] for entry in provenance} == {
        "full_frame",
        "worker_crop",
    }
    assert {entry["class_name"] for entry in provenance} == {"vest"}
    assert {entry["confidence"] for entry in provenance} == {0.72, 0.91}
    assert all("detector_key" not in entry for entry in provenance)
    assert all("model_config" not in entry for entry in provenance)
    assert "detector_key" not in result.detections[0].metadata
    assert "model_config" not in result.detections[0].metadata
    assert len(result.fusion_removed) == 1
    assert "detector_key" not in result.fusion_removed[0].metadata
    assert all(
        "detector_key" not in entry for entry in result.fusion_removed[0].metadata["ppe_provenance"]
    )


def test_fusion_never_combines_opposite_polarities_or_distinct_same_view_items() -> None:
    detections = [
        Detection(
            "gloves",
            0.9,
            [0, 0, 100, 100],
            {"source_kind": "worker_crop", "source_id": "track_1"},
        ),
        Detection(
            "gloves",
            0.8,
            [0, 0, 20, 20],
            {"source_kind": "worker_crop", "source_id": "track_1"},
        ),
        Detection(
            "no_gloves",
            0.95,
            [0, 0, 100, 100],
            {"source_kind": "full_frame", "source_id": "ppe_full_frame"},
        ),
    ]

    result = fuse_ppe_detections(
        detections,
        config=PPEFusionConfig(iou_threshold=0.55, containment_threshold=0.85),
    )

    assert [(item.class_name, item.bbox) for item in result.kept] == [
        ("no_gloves", [0, 0, 100, 100]),
        ("gloves", [0, 0, 100, 100]),
        ("gloves", [0, 0, 20, 20]),
    ]
    assert result.removed == ()


def test_fusion_bounds_provenance_without_losing_total_source_count() -> None:
    detections = [
        Detection(
            "vest",
            0.9 - index * 0.01,
            [10, 10, 50, 80],
            {"source_kind": "worker_crop", "source_id": f"track_{index}"},
        )
        for index in range(4)
    ]

    result = fuse_ppe_detections(
        detections,
        config=PPEFusionConfig(provenance_limit=2),
    )

    assert len(result.kept) == 1
    assert len(result.kept[0].metadata["ppe_provenance"]) == 2
    assert result.kept[0].metadata["ppe_fusion_count"] == 4
    assert result.kept[0].metadata["ppe_provenance_truncated"] is True


def test_fusion_sanitizes_preconfigured_public_provenance() -> None:
    detection = Detection(
        "helmet",
        0.88,
        [10, 10, 30, 30],
        {
            "detector_key": "oversized-model-configuration",
            "model_config": {"private": "blob"},
            "ppe_provenance": [
                {
                    "source_kind": "worker_crop",
                    "source_id": "track_8",
                    "source_track_id": 8,
                    "class_name": "helmet",
                    "confidence": 0.88,
                    "detector_key": "oversized-model-configuration",
                    "model_config": {"private": "blob"},
                }
            ],
        },
    )

    fused = fuse_ppe_detections([detection]).kept[0]

    assert "detector_key" not in fused.metadata
    assert "model_config" not in fused.metadata
    assert fused.metadata["ppe_provenance"] == [
        {
            "class_name": "helmet",
            "confidence": 0.88,
            "source_kind": "worker_crop",
            "source_id": "track_8",
            "source_track_id": 8,
        }
    ]


def test_pipeline_filters_non_ppe_output_and_deduplicates_identical_crop_rectangles() -> None:
    detector = ScriptedPPEDetector({"track_1": [Detection("person", 0.99, [0, 0, 50, 100])]})
    config = PPEInferenceConfig(
        full_frame_enabled=False,
        worker_crops=WorkerCropConfig(
            min_person_width_px=1,
            min_person_height_px=1,
        ),
    )
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    result = WorkerCropPPEPipeline(detector, config).detect(
        frame,
        6,
        [_track(2, [20, 20, 80, 160]), _track(1, [20, 20, 80, 160])],
    )

    assert result.selected_track_ids == (1,)
    assert result.skipped_track_ids == (2,)
    assert result.detections == ()
