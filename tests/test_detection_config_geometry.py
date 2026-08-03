from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.detection import (
    CoordinateMode,
    CropRegion,
    Detection,
    PersonConfigOverrides,
    PersonPresetName,
    PersonROIConfig,
    ROIShape,
    clip_bbox,
    extract_crop,
    generate_overlapping_tiles,
    map_detection_to_frame,
    person_config_from_mapping,
    resolve_roi,
)


def _detection_config() -> dict[str, object]:
    path = Path(__file__).parents[1] / "configs" / "detection.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_checked_person_presets_and_enum_input_match_milestone_contract() -> None:
    document = _detection_config()

    fast = person_config_from_mapping(document, preset=PersonPresetName.FAST)
    balanced = person_config_from_mapping(document, preset="balanced")
    accuracy = person_config_from_mapping(document, preset="accuracy")
    baseline = person_config_from_mapping(document, preset="benchmark")

    assert (fast.image_size, fast.confidence_threshold) == (640, 0.25)
    assert fast.full_frame and not fast.tiling.enabled and not fast.roi_enabled
    assert (balanced.image_size, balanced.confidence_threshold) == (960, 0.18)
    assert balanced.full_frame and not balanced.tiling.enabled
    assert (accuracy.image_size, accuracy.confidence_threshold) == (1280, 0.12)
    assert accuracy.tiling.enabled
    assert accuracy.tiling.size == (640, 640)
    assert accuracy.tiling.overlap == 0.2
    assert accuracy.nms_containment_threshold == 0.9
    assert accuracy.as_dict()["nms_containment_threshold"] == 0.9
    assert baseline.preset is PersonPresetName.BASELINE
    assert baseline.detector_profile == "yolo_world"
    assert balanced.camera_profile is None
    assert balanced.rois == ()
    assert balanced.fixture_exclusions == ()
    assert balanced.as_dict()["camera_profile"] is None
    assert balanced.as_dict()["fixture_exclusions"] == []


def test_camera_fixture_profile_is_opt_in_normalized_and_serialized() -> None:
    document = _detection_config()

    selected = person_config_from_mapping(
        document,
        preset="balanced",
        overrides=PersonConfigOverrides(camera_profile="mendeley_te7"),
    )

    assert selected.camera_profile == "mendeley_te7"
    assert selected.roi_enabled is False
    assert selected.rois == ()
    assert len(selected.fixture_exclusions) == 2
    machine_exclusion, reflection_exclusion = selected.fixture_exclusions
    assert machine_exclusion.name == "upper_left_machine_fixture"
    assert machine_exclusion.rectangle == (0.091, 0.112, 0.1175, 0.195)
    assert machine_exclusion.coverage_threshold == 0.8
    assert reflection_exclusion.name == "right_door_reflection"
    assert reflection_exclusion.rectangle == (0.94, 0.24, 0.995, 0.45)
    assert reflection_exclusion.coverage_threshold == 0.8
    assert selected.as_dict()["rois"] == []
    assert selected.as_dict()["fixture_exclusions"] == [
        {
            "name": "upper_left_machine_fixture",
            "rectangle": [0.091, 0.112, 0.1175, 0.195],
            "coordinate_mode": "normalized",
            "coverage_threshold": 0.8,
        },
        {
            "name": "right_door_reflection",
            "rectangle": [0.94, 0.24, 0.995, 0.45],
            "coordinate_mode": "normalized",
            "coverage_threshold": 0.8,
        },
    ]

    with pytest.raises(ValueError, match="Unknown person camera profile 'other-camera'"):
        person_config_from_mapping(
            document,
            overrides=PersonConfigOverrides(camera_profile="other-camera"),
        )


def test_person_overrides_are_typed_and_validated_at_api_bounds() -> None:
    config = person_config_from_mapping(
        _detection_config(),
        overrides=PersonConfigOverrides(
            confidence_threshold=0.0,
            image_size=(320, 4096),
            full_frame=True,
            tile_enabled=True,
            tile_size=(128, 4096),
            tile_overlap=0.9,
            roi_enabled=False,
            nms_iou_threshold=1.0,
            nms_containment_threshold=1.0,
        ),
    )

    assert config.confidence_threshold == 0.0
    assert config.image_size == (320, 4096)
    assert config.tiling.size == (128, 4096)
    assert config.tiling.overlap == 0.9
    assert config.nms_containment_threshold == 1.0

    with pytest.raises(ValueError, match="full-frame"):
        person_config_from_mapping(
            _detection_config(),
            overrides=PersonConfigOverrides(full_frame=False, tile_enabled=True),
        )

    with pytest.raises(ValueError, match="320 and 4096"):
        person_config_from_mapping(
            _detection_config(), overrides=PersonConfigOverrides(image_size=319)
        )
    with pytest.raises(ValueError, match="0.9"):
        person_config_from_mapping(
            _detection_config(), overrides=PersonConfigOverrides(tile_overlap=0.91)
        )
    with pytest.raises(ValueError, match="confidence"):
        person_config_from_mapping(
            _detection_config(), overrides=PersonConfigOverrides(confidence_threshold=1.01)
        )
    with pytest.raises(ValueError, match="containment"):
        person_config_from_mapping(
            _detection_config(),
            overrides=PersonConfigOverrides(nms_containment_threshold=1.01),
        )


def test_rectangle_roi_accepts_friendly_normalized_form_and_pass_overrides() -> None:
    roi = PersonROIConfig.from_mapping(
        {
            "name": "loading-bay",
            "rectangle": [0.1, 0.2, 0.8, 0.9],
            "coordinate_mode": "normalized",
            "image_size": 720,
            "confidence": 0.22,
        }
    )

    resolved = resolve_roi(roi, (1000, 500))

    assert roi.shape is ROIShape.RECTANGLE
    assert roi.coordinate_mode is CoordinateMode.NORMALIZED
    assert roi.image_size == 720
    assert roi.confidence_threshold == 0.22
    assert resolved is not None
    assert resolved.bbox == (100, 100, 800, 450)

    with pytest.raises(ValueError, match="conflicting"):
        PersonROIConfig.from_mapping(
            {
                "name": "conflict",
                "rectangle": [0, 0, 10, 10],
                "confidence": 0.12,
                "confidence_threshold": 0.18,
            }
        )


def test_zero_area_polygon_roi_fails_during_configuration() -> None:
    with pytest.raises(ValueError, match="positive area"):
        PersonROIConfig.from_mapping(
            {
                "name": "line",
                "polygon": [[0, 0], [1, 1], [2, 2]],
            }
        )


def test_polygon_roi_maps_crop_boxes_and_rejects_centers_outside_polygon() -> None:
    roi = PersonROIConfig.from_mapping(
        {
            "name": "triangle",
            "polygon": [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
            "coordinate_mode": "normalized",
        }
    )
    region = resolve_roi(roi, (100, 100))
    assert region is not None

    inside = map_detection_to_frame(Detection("person", 0.9, [5, 5, 25, 25]), region, (100, 100))
    outside = map_detection_to_frame(Detection("person", 0.9, [75, 75, 95, 95]), region, (100, 100))

    assert inside is not None
    assert inside.bbox == [5, 5, 25, 25]
    assert inside.metadata["source_kind"] == "roi"
    assert outside is None


def test_enabled_empty_roi_fails_actionably_but_disabled_roi_is_ignored() -> None:
    enabled = PersonROIConfig.from_mapping(
        {"name": "off-camera", "rectangle": [500, 500, 600, 600]}
    )
    disabled = PersonROIConfig.from_mapping(
        {
            "name": "off-camera-disabled",
            "rectangle": [500, 500, 600, 600],
            "enabled": False,
        }
    )

    with pytest.raises(ValueError, match="off-camera.*out-of-frame"):
        resolve_roi(enabled, (100, 100))
    assert resolve_roi(disabled, (100, 100)) is None

    with pytest.raises(ValueError, match="at least one ROI"):
        person_config_from_mapping(
            {
                "detection": {
                    "person_pipeline": {
                        "default_preset": "fast",
                        "presets": {"fast": {"full_frame": False, "roi_enabled": True}},
                        "rois": [
                            {
                                "name": "disabled-only-pass",
                                "rectangle": [0, 0, 10, 10],
                                "enabled": False,
                            }
                        ],
                    }
                }
            }
        )


def test_overlapping_tiles_are_row_major_unique_and_include_all_borders() -> None:
    tiles = generate_overlapping_tiles((1000, 700), (400, 400), 0.25)

    assert [tile.bbox for tile in tiles] == [
        (0, 0, 400, 400),
        (300, 0, 700, 400),
        (600, 0, 1000, 400),
        (0, 300, 400, 700),
        (300, 300, 700, 700),
        (600, 300, 1000, 700),
    ]
    assert len({tile.bbox for tile in tiles}) == len(tiles)
    assert generate_overlapping_tiles((200, 100), 640, 0.9)[0].bbox == (0, 0, 200, 100)


def test_safe_clipping_rejects_non_finite_and_empty_boxes() -> None:
    assert clip_bbox([-10.2, 5.8, 120.1, 90.2], (100, 80)) == (0, 5, 100, 80)
    assert clip_bbox([20, 20, 20, 30], (100, 80)) is None
    assert clip_bbox([float("nan"), 0, 20, 20], (100, 80)) is None
    assert clip_bbox([200, 200, 300, 300], (100, 80)) is None


def test_polygon_crop_masks_pixels_outside_the_polygon() -> None:
    frame = np.full((20, 20, 3), 255, dtype=np.uint8)
    region = CropRegion(
        name="triangle",
        kind="roi",
        bbox=(0, 0, 20, 20),
        polygon=((0, 0), (19, 0), (0, 19)),
    )

    crop = extract_crop(frame, region)

    assert crop[2, 2].tolist() == [255, 255, 255]
    assert crop[18, 18].tolist() == [0, 0, 0]
