from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.detection import (
    DetailedDetectionResult,
    Detection,
    DetectionRequest,
    Detector,
    PersonConfigOverrides,
    PersonDetectionPipeline,
    PersonPipelineConfig,
    PersonPresetName,
    PersonROIConfig,
    PersonTileConfig,
    YoloDetector,
    person_class_aware_nms,
    person_config_from_mapping,
    person_pipeline_from_config,
)


def _person(
    confidence: float,
    bbox: list[int],
    *,
    source_kind: str,
    source_id: str,
) -> Detection:
    return Detection(
        "person",
        confidence,
        bbox,
        {"source_kind": source_kind, "source_id": source_id, "detector": "fake"},
    )


def test_person_nms_is_deterministic_keeps_best_and_merges_provenance() -> None:
    low = _person(0.7, [10, 10, 80, 100], source_kind="full_frame", source_id="full")
    high = _person(0.9, [12, 12, 82, 102], source_kind="tile", source_id="tile-1")
    separate = _person(0.8, [150, 10, 200, 100], source_kind="roi", source_id="door")
    helmet = Detection("helmet", 0.95, [12, 12, 82, 102])

    forward = person_class_aware_nms([low, separate, high, helmet], iou_threshold=0.5)
    reverse = person_class_aware_nms([helmet, high, separate, low], iou_threshold=0.5)

    assert [(item.confidence, item.bbox) for item in forward.kept[:2]] == [
        (0.9, [12, 12, 82, 102]),
        (0.8, [150, 10, 200, 100]),
    ]
    assert [(item.confidence, item.bbox) for item in forward.kept[:2]] == [
        (item.confidence, item.bbox) for item in reverse.kept[:2]
    ]
    assert forward.kept[-1] is helmet
    assert len(forward.removed) == 1
    assert forward.removed[0].reason == "nms_suppressed"
    provenance = forward.kept[0].metadata["provenance"]
    assert {entry["source_kind"] for entry in provenance} == {"full_frame", "tile"}
    assert forward.kept[0].metadata["nms_suppressed_count"] == 1


def test_person_nms_keeps_complete_box_over_high_confidence_contained_fragment() -> None:
    complete = _person(
        0.72,
        [10, 10, 80, 120],
        source_kind="full_frame",
        source_id="full",
    )
    fragment = _person(
        0.96,
        [15, 70, 75, 115],
        source_kind="tile",
        source_id="lower-tile",
    )

    forward = person_class_aware_nms(
        [fragment, complete],
        iou_threshold=0.5,
        containment_threshold=0.9,
    )
    reverse = person_class_aware_nms(
        [complete, fragment],
        iou_threshold=0.5,
        containment_threshold=0.9,
    )

    assert [item.bbox for item in forward.kept] == [[10, 10, 80, 120]]
    assert [item.bbox for item in reverse.kept] == [[10, 10, 80, 120]]
    assert forward.removed[0].reason == "nms_containment_suppressed"
    assert forward.removed[0].metadata["intersection_over_smaller"] == 1.0
    assert forward.kept[0].metadata["nms_suppressed_count"] == 1


def test_person_nms_keeps_ordinary_same_pass_nested_people() -> None:
    outer = _person(0.70, [0, 0, 100, 200], source_kind="full_frame", source_id="full")
    inner = _person(0.85, [20, 140, 80, 195], source_kind="full_frame", source_id="full")

    result = person_class_aware_nms(
        [outer, inner],
        iou_threshold=0.5,
        containment_threshold=0.9,
    )

    assert len(result.kept) == 2
    assert result.removed == ()


def test_person_nms_suppresses_same_pass_edge_aligned_upper_body_fragment() -> None:
    complete = _person(
        0.36,
        [247, 99, 292, 213],
        source_kind="full_frame",
        source_id="full",
    )
    fragment = _person(
        0.74,
        [247, 101, 292, 158],
        source_kind="full_frame",
        source_id="full",
    )

    forward = person_class_aware_nms(
        [fragment, complete],
        iou_threshold=0.55,
        containment_threshold=0.9,
    )
    reverse = person_class_aware_nms(
        [complete, fragment],
        iou_threshold=0.55,
        containment_threshold=0.9,
    )

    assert [item.bbox for item in forward.kept] == [complete.bbox]
    assert [item.bbox for item in reverse.kept] == [complete.bbox]
    assert forward.removed[0].reason == "nms_containment_suppressed"
    assert forward.removed[0].metadata["intersection_over_smaller"] == 1.0
    assert forward.kept[0].metadata["nms_suppressed_count"] == 1


def test_person_nms_suppresses_same_pass_corner_aligned_fragment() -> None:
    complete = _person(
        0.47,
        [1738, 298, 1814, 505],
        source_kind="full_frame",
        source_id="full",
    )
    fragment = _person(
        0.81,
        [1780, 298, 1814, 408],
        source_kind="full_frame",
        source_id="full",
    )

    forward = person_class_aware_nms(
        [fragment, complete],
        iou_threshold=0.55,
        containment_threshold=0.9,
    )
    reverse = person_class_aware_nms(
        [complete, fragment],
        iou_threshold=0.55,
        containment_threshold=0.9,
    )

    assert [item.bbox for item in forward.kept] == [complete.bbox]
    assert [item.bbox for item in reverse.kept] == [complete.bbox]
    assert forward.removed[0].reason == "nms_containment_suppressed"
    assert forward.removed[0].metadata["intersection_over_smaller"] == 1.0
    assert forward.kept[0].metadata["nms_suppressed_count"] == 1


def test_person_nms_keeps_same_pass_fragment_just_outside_corner_tolerance() -> None:
    complete = _person(
        0.47,
        [1738, 298, 1814, 505],
        source_kind="full_frame",
        source_id="full",
    )
    near_corner = _person(
        0.81,
        [1780, 305, 1814, 408],
        source_kind="full_frame",
        source_id="full",
    )

    result = person_class_aware_nms(
        [near_corner, complete],
        iou_threshold=0.55,
        containment_threshold=0.9,
    )

    assert {tuple(item.bbox) for item in result.kept} == {
        tuple(complete.bbox),
        tuple(near_corner.bbox),
    }
    assert result.removed == ()


def test_person_nms_keeps_same_pass_nested_person_without_three_aligned_edges() -> None:
    outer = _person(
        0.70,
        [200, 80, 300, 300],
        source_kind="full_frame",
        source_id="full",
    )
    nested = _person(
        0.85,
        [218, 85, 282, 190],
        source_kind="full_frame",
        source_id="full",
    )

    result = person_class_aware_nms(
        [outer, nested],
        iou_threshold=0.55,
        containment_threshold=0.9,
    )

    assert {tuple(item.bbox) for item in result.kept} == {
        tuple(outer.bbox),
        tuple(nested.bbox),
    }
    assert result.removed == ()


@dataclass
class ScriptedDetector(Detector):
    outputs: dict[str, list[Detection]]
    name: str = "scripted-person"

    def __post_init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    @property
    def compatibility_key(self) -> str:
        return f"scripted:{id(self)}"

    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        self.calls.append({"source_id": "legacy"})
        return list(self.outputs.get("full_frame", ()))

    def build_request(
        self,
        frame: Any,
        frame_index: int,
        *,
        confidence_threshold: float,
        image_size: int | tuple[int, int] | None,
        output_classes: tuple[str, ...],
        source_kind: str,
        source_id: str,
        collect_confidence_rejections: bool,
    ) -> DetectionRequest:
        height, width = frame.shape[:2]
        return DetectionRequest(
            frame_index=frame_index,
            frame_size=(width, height),
            frame_token=id(frame),
            detector_key=self.compatibility_key,
            confidence_threshold=confidence_threshold,
            candidate_confidence_floor=(
                min(0.05, confidence_threshold)
                if collect_confidence_rejections
                else confidence_threshold
            ),
            image_size=image_size,
            output_classes=frozenset(output_classes),
            source_kind=source_kind,
            source_id=source_id,
        )

    def detect_detailed(
        self,
        frame: Any,
        frame_index: int,
        **options: Any,
    ) -> DetailedDetectionResult:
        self.calls.append(dict(options))
        request = self.build_request(frame, frame_index, **options)
        return DetailedDetectionResult(
            accepted=tuple(self.outputs.get(str(options["source_id"]), ())),
            rejected=(),
            request=request,
        )


def test_person_pipeline_reuses_seed_maps_tiles_and_roi_and_preserves_non_people() -> None:
    detector = ScriptedDetector(
        {
            "tile_r000_c000": [
                _person(0.7, [10, 10, 60, 100], source_kind="tile", source_id="old")
            ],
            "tile_r000_c001": [
                _person(0.75, [100, 20, 180, 120], source_kind="tile", source_id="old")
            ],
            "inspection": [_person(0.65, [10, 10, 50, 90], source_kind="roi", source_id="old")],
        }
    )
    roi = PersonROIConfig.from_mapping(
        {
            "name": "inspection",
            "rectangle": [100, 0, 200, 100],
            "image_size": 512,
            "confidence_threshold": 0.33,
        }
    )
    config = PersonPipelineConfig(
        preset=PersonPresetName.ACCURACY,
        detector_profile="scripted",
        confidence_threshold=0.2,
        image_size=960,
        full_frame=True,
        tiling=PersonTileConfig(enabled=True, size=(200, 200), overlap=0.0),
        roi_enabled=True,
        rois=(roi,),
        nms_iou_threshold=0.5,
    )
    pipeline = PersonDetectionPipeline(detector, config)
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    seed_detections = [
        _person(0.8, [10, 10, 60, 100], source_kind="full_frame", source_id="base"),
        Detection("helmet", 0.9, [20, 10, 40, 30]),
        Detection("forklift", 0.8, [220, 50, 290, 180]),
    ]
    seed = DetailedDetectionResult(
        accepted=tuple(seed_detections),
        rejected=(),
        request=pipeline.expected_full_frame_request(
            frame,
            3,
            collect_confidence_rejections=True,
        ),
    )

    result = pipeline.detect_detailed(
        frame,
        3,
        seeded_full_frame=seed,
        collect_confidence_rejections=True,
    )

    assert result.reused_seed is True
    assert result.tiled_enabled is True
    assert len(result.person_detections) == 3
    assert {item.class_name for item in result.detections} == {"person", "helmet", "forklift"}
    assert len(result.fusion_removed) == 1
    assert len(result.pass_results) == 4
    assert result.pass_results[0].pass_name == "full_frame"
    assert result.pass_results[0].elapsed_seconds == 0.0
    assert set(result.pass_timings) == {
        "full_frame",
        "tile:tile_r000_c000",
        "tile:tile_r000_c001",
        "roi:inspection",
    }
    assert all(call["source_kind"] in {"tile", "roi"} for call in detector.calls)
    roi_call = next(call for call in detector.calls if call["source_id"] == "inspection")
    assert roi_call["confidence_threshold"] == 0.33
    assert roi_call["image_size"] == 512
    assert roi_call["collect_confidence_rejections"] is True
    assert [item.bbox for item in result.person_detections] == [
        [10, 10, 60, 100],
        [200, 20, 280, 120],
        [110, 10, 150, 90],
    ]


@dataclass
class CountingGenericDetector(Detector):
    detections: list[Detection]
    name: str = "counting-generic"

    def __post_init__(self) -> None:
        self.calls = 0

    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        self.calls += 1
        return list(self.detections)


def test_generic_detector_seed_helper_reuses_same_instance_complete_output() -> None:
    detector = CountingGenericDetector([])
    config = PersonPipelineConfig(
        preset=PersonPresetName.FAST,
        detector_profile="generic",
        confidence_threshold=0.25,
        image_size=640,
        full_frame=True,
        tiling=PersonTileConfig(enabled=False, size=(640, 640), overlap=0.0),
        roi_enabled=False,
        rois=(),
    )
    pipeline = PersonDetectionPipeline(detector, config)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    seed = pipeline.seed_from_detections(
        frame,
        0,
        [_person(0.9, [10, 10, 30, 60], source_kind="full_frame", source_id="base")],
    )

    result = pipeline.detect_detailed(frame, 0, seeded_full_frame=seed)

    assert result.reused_seed is True
    assert detector.calls == 0
    assert [item.bbox for item in result.person_detections] == [[10, 10, 30, 60]]


def test_generic_full_frame_pass_preserves_complete_non_person_output_without_a_seed() -> None:
    detector = CountingGenericDetector(
        [
            _person(0.9, [10, 10, 30, 60], source_kind="full_frame", source_id="base"),
            Detection("helmet", 0.8, [12, 10, 24, 22]),
        ]
    )
    config = PersonPipelineConfig(
        preset=PersonPresetName.FAST,
        detector_profile="generic",
        confidence_threshold=0.25,
        image_size=640,
        full_frame=True,
        tiling=PersonTileConfig(enabled=False, size=(640, 640), overlap=0.0),
        roi_enabled=False,
        rois=(),
    )
    pipeline = PersonDetectionPipeline(detector, config)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    result = pipeline.detect_detailed(frame, 0)

    assert detector.calls == 1
    assert [item.class_name for item in result.detections] == ["person", "helmet"]


def test_incompatible_seed_runs_full_person_pass_but_keeps_same_frame_non_people() -> None:
    detector = ScriptedDetector(
        {"full_frame": [_person(0.9, [0, 0, 20, 40], source_kind="full_frame", source_id="new")]}
    )
    config = PersonPipelineConfig(
        preset=PersonPresetName.FAST,
        detector_profile="scripted",
        confidence_threshold=0.25,
        image_size=640,
        full_frame=True,
        tiling=PersonTileConfig(enabled=False, size=(640, 640), overlap=0.0),
        roi_enabled=False,
        rois=(),
    )
    pipeline = PersonDetectionPipeline(detector, config)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    other_detector = ScriptedDetector({})
    incompatible = pipeline.seed_from_detections(
        frame,
        0,
        [Detection("helmet", 0.8, [1, 1, 10, 10])],
    )
    incompatible = DetailedDetectionResult(
        accepted=incompatible.accepted,
        rejected=incompatible.rejected,
        request=DetectionRequest(
            **{
                **incompatible.request.__dict__,
                "detector_key": other_detector.compatibility_key,
            }
        ),
    )

    result = pipeline.detect_detailed(frame, 0, seeded_full_frame=incompatible)

    assert result.reused_seed is False
    assert len(detector.calls) == 1
    assert {item.class_name for item in result.detections} == {"person", "helmet"}


def test_person_factory_builds_selected_yolo_profile_without_loading_weights() -> None:
    path = Path(__file__).parents[1] / "configs" / "detection.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))

    pipeline = person_pipeline_from_config(document, preset=PersonPresetName.ACCURACY)

    assert pipeline.config.detector_profile == "person_accuracy"
    assert pipeline.config.tiling.enabled is True
    assert isinstance(pipeline.detector, YoloDetector)
    assert pipeline.detector.model_path == "yolo11m.pt"
    assert pipeline.detector._model is None


def test_camera_fixture_exclusion_filters_full_tile_and_roi_after_mapping() -> None:
    path = Path(__file__).parents[1] / "configs" / "detection.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    person_section = document["detection"]["person_pipeline"]
    person_section["presets"]["accuracy"]["tiling"] = {
        "enabled": True,
        "size": 960,
        "overlap": 0.0,
    }
    person_section["presets"]["accuracy"]["roi_enabled"] = True
    person_section["rois"] = [{"name": "inspection", "rectangle": [100, 100, 400, 400]}]
    config = person_config_from_mapping(
        document,
        preset="accuracy",
        overrides=PersonConfigOverrides(camera_profile="mendeley_te7"),
    )
    false_fixture = [179, 130, 220, 197]
    real_worker = [244, 130, 293, 250]
    detector = ScriptedDetector(
        {
            "full_frame": [
                _person(0.8, false_fixture, source_kind="full_frame", source_id="full"),
                _person(0.9, real_worker, source_kind="full_frame", source_id="full"),
            ],
            "tile_r000_c000": [
                _person(0.81, false_fixture, source_kind="tile", source_id="local"),
                _person(0.89, real_worker, source_kind="tile", source_id="local"),
            ],
            "inspection": [
                _person(0.82, [79, 30, 120, 97], source_kind="roi", source_id="local"),
                _person(0.88, [144, 30, 193, 150], source_kind="roi", source_id="local"),
            ],
        }
    )
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

    result = PersonDetectionPipeline(detector, config).detect_detailed(frame, 258)

    assert [item.bbox for item in result.person_detections] == [real_worker]
    fixture_rejections = [
        rejection for rejection in result.rejected if rejection.reason == "camera_exclusion_region"
    ]
    assert len(fixture_rejections) == 3
    assert {item.metadata["source_kind"] for item in fixture_rejections} == {
        "full_frame",
        "tile",
        "roi",
    }
    for rejection in fixture_rejections:
        assert rejection.bbox == tuple(false_fixture)
        assert rejection.metadata["camera_profile"] == "mendeley_te7"
        assert rejection.metadata["exclusion_region"] == "upper_left_machine_fixture"
        assert rejection.metadata["coverage"] == 1.0
        assert rejection.metadata["coverage_threshold"] == 0.8
        assert rejection.metadata["region_bbox"] == [174, 120, 226, 211]

    no_profile = replace(config, camera_profile=None, fixture_exclusions=())
    unfiltered = PersonDetectionPipeline(
        ScriptedDetector(
            {
                "full_frame": [
                    _person(
                        0.8,
                        false_fixture,
                        source_kind="full_frame",
                        source_id="full",
                    )
                ]
            }
        ),
        no_profile,
    ).detect_detailed(frame, 258)
    assert [item.bbox for item in unfiltered.person_detections] == [false_fixture]
    assert not any(item.reason == "camera_exclusion_region" for item in unfiltered.rejected)


@pytest.mark.parametrize(
    "reflection_bbox",
    (
        [1831, 285, 1902, 474],
        [1804, 281, 1860, 429],
    ),
)
def test_right_door_reflection_is_rejected_without_clipping_adjacent_worker(
    reflection_bbox: list[int],
) -> None:
    path = Path(__file__).parents[1] / "configs" / "detection.yaml"
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    config = person_config_from_mapping(
        document,
        preset="balanced",
        overrides=PersonConfigOverrides(camera_profile="mendeley_te7"),
    )
    adjacent_worker = [1708, 268, 1804, 513]
    detector = ScriptedDetector(
        {
            "full_frame": [
                _person(0.9, reflection_bbox, source_kind="full_frame", source_id="full"),
                _person(0.8, adjacent_worker, source_kind="full_frame", source_id="full"),
            ]
        }
    )

    result = PersonDetectionPipeline(detector, config).detect_detailed(
        np.zeros((1080, 1920, 3), dtype=np.uint8),
        187,
    )

    assert [item.bbox for item in result.person_detections] == [adjacent_worker]
    fixture_rejections = [
        rejection for rejection in result.rejected if rejection.reason == "camera_exclusion_region"
    ]
    assert len(fixture_rejections) == 1
    assert fixture_rejections[0].bbox == tuple(reflection_bbox)
    assert fixture_rejections[0].metadata["exclusion_region"] == "right_door_reflection"
    assert fixture_rejections[0].metadata["coverage"] == 1.0
    assert fixture_rejections[0].metadata["coverage_threshold"] == 0.8
    assert fixture_rejections[0].metadata["region_bbox"] == [1804, 259, 1911, 486]


def test_pipeline_propagates_actionable_enabled_roi_resolution_failure() -> None:
    detector = ScriptedDetector({})
    roi = PersonROIConfig.from_mapping({"name": "wrong-camera", "rectangle": [500, 500, 600, 600]})
    config = PersonPipelineConfig(
        preset=PersonPresetName.FAST,
        detector_profile="scripted",
        confidence_threshold=0.25,
        image_size=640,
        full_frame=True,
        tiling=PersonTileConfig(enabled=False, size=(640, 640), overlap=0.0),
        roi_enabled=True,
        rois=(roi,),
    )
    pipeline = PersonDetectionPipeline(detector, config)

    with pytest.raises(ValueError, match="wrong-camera.*out-of-frame"):
        pipeline.detect(np.zeros((100, 100, 3), dtype=np.uint8), 0)


def test_crop_pass_rejection_boxes_are_reported_in_full_frame_coordinates() -> None:
    detector = ScriptedDetector(
        {"inspection": [_person(0.1, [5, 10, 25, 60], source_kind="roi", source_id="local")]}
    )
    roi = PersonROIConfig.from_mapping({"name": "inspection", "rectangle": [100, 50, 200, 150]})
    config = PersonPipelineConfig(
        preset=PersonPresetName.FAST,
        detector_profile="scripted",
        confidence_threshold=0.25,
        image_size=640,
        full_frame=True,
        tiling=PersonTileConfig(enabled=False, size=(640, 640), overlap=0.0),
        roi_enabled=True,
        rois=(roi,),
    )

    result = PersonDetectionPipeline(detector, config).detect_detailed(
        np.zeros((200, 300, 3), dtype=np.uint8),
        0,
    )

    assert result.person_detections == ()
    assert len(result.rejected) == 1
    assert result.rejected[0].reason == "confidence_below_threshold"
    assert result.rejected[0].bbox == (105, 60, 125, 110)
    assert result.rejected[0].detection is not None
    assert result.rejected[0].detection.bbox == [105, 60, 125, 110]
    assert result.rejected[0].metadata["local_bbox"] == [5, 10, 25, 60]


def test_tiles_reject_internal_boundary_fragments_but_keep_frame_edge_people() -> None:
    detector = ScriptedDetector(
        {
            "tile_r000_c000": [_person(0.8, [10, 0, 50, 80], source_kind="tile", source_id="top")],
            "tile_r001_c001": [
                _person(0.9, [20, 0, 60, 80], source_kind="tile", source_id="lower")
            ],
        }
    )
    config = PersonPipelineConfig(
        preset=PersonPresetName.ACCURACY,
        detector_profile="scripted",
        confidence_threshold=0.2,
        image_size=640,
        full_frame=True,
        tiling=PersonTileConfig(enabled=True, size=(200, 200), overlap=0.0),
        roi_enabled=False,
        rois=(),
    )

    result = PersonDetectionPipeline(detector, config).detect_detailed(
        np.zeros((300, 300, 3), dtype=np.uint8),
        0,
    )

    assert [item.bbox for item in result.person_detections] == [[10, 0, 50, 80]]
    boundary_rejections = [
        rejection for rejection in result.rejected if rejection.reason == "tile_internal_boundary"
    ]
    assert len(boundary_rejections) == 1
    assert boundary_rejections[0].bbox == (120, 100, 160, 180)
    assert boundary_rejections[0].metadata["internal_boundary_sides"] == ["top"]
    assert boundary_rejections[0].metadata["source_id"] == "tile_r001_c001"
