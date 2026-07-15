from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from src.detection.results import ImageSize


class PersonPresetName(str, Enum):
    FAST = "fast"
    BALANCED = "balanced"
    ACCURACY = "accuracy"
    BASELINE = "baseline"


class CoordinateMode(str, Enum):
    PIXEL = "pixel"
    NORMALIZED = "normalized"


class ROIShape(str, Enum):
    RECTANGLE = "rectangle"
    POLYGON = "polygon"


@dataclass(frozen=True)
class PersonROIConfig:
    """Named rectangle or polygon in pixel or normalized frame coordinates."""

    name: str
    shape: ROIShape
    coordinates: tuple[float, ...] | tuple[tuple[float, float], ...]
    coordinate_mode: CoordinateMode = CoordinateMode.PIXEL
    enabled: bool = True
    image_size: ImageSize = None
    confidence_threshold: float | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ROI name must not be blank.")
        if self.shape is ROIShape.RECTANGLE:
            if len(self.coordinates) != 4 or any(
                isinstance(item, tuple) for item in self.coordinates
            ):
                raise ValueError(f"Rectangle ROI '{self.name}' requires [x1, y1, x2, y2].")
            values = tuple(float(item) for item in self.coordinates)
            if values[2] <= values[0] or values[3] <= values[1]:
                raise ValueError(f"Rectangle ROI '{self.name}' must have positive area.")
        else:
            if len(self.coordinates) < 3 or any(
                not isinstance(point, tuple) or len(point) != 2 for point in self.coordinates
            ):
                raise ValueError(
                    f"Polygon ROI '{self.name}' requires at least three [x, y] points."
                )
            points = tuple((float(point[0]), float(point[1])) for point in self.coordinates)
            if len(set(points)) < 3:
                raise ValueError(f"Polygon ROI '{self.name}' requires three distinct points.")
            if abs(_polygon_area(points)) < 1e-9:
                raise ValueError(f"Polygon ROI '{self.name}' must have positive area.")

        flattened = _flatten_coordinates(self.coordinates)
        if self.coordinate_mode is CoordinateMode.NORMALIZED and any(
            value < 0.0 or value > 1.0 for value in flattened
        ):
            raise ValueError(f"Normalized ROI '{self.name}' coordinates must be between 0 and 1.")
        if self.image_size is not None:
            _validate_image_size(_normalise_image_size(self.image_size))
        if self.confidence_threshold is not None:
            _validate_confidence(self.confidence_threshold)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> PersonROIConfig:
        name = str(payload.get("name", "")).strip()
        has_rectangle = "rectangle" in payload
        has_polygon = "polygon" in payload
        if has_rectangle and has_polygon:
            raise ValueError(
                f"ROI '{name or '<unnamed>'}' cannot define both rectangle and polygon."
            )
        inferred_shape = "polygon" if has_polygon else "rectangle"
        shape = ROIShape(str(payload.get("shape", inferred_shape)).casefold())
        mode_value = payload.get("coordinate_mode", payload.get("coordinates_mode", "pixel"))
        coordinate_mode = CoordinateMode(str(mode_value).casefold())
        raw_coordinates = payload.get(
            "rectangle" if has_rectangle else "polygon" if has_polygon else "coordinates",
            payload.get("points"),
        )
        if not isinstance(raw_coordinates, Sequence) or isinstance(raw_coordinates, str | bytes):
            raise ValueError(f"ROI '{name or '<unnamed>'}' coordinates must be a sequence.")

        if shape is ROIShape.RECTANGLE:
            coordinates: tuple[float, ...] | tuple[tuple[float, float], ...] = tuple(
                float(value) for value in raw_coordinates
            )
        else:
            coordinates = tuple(_parse_point(point, name) for point in raw_coordinates)
        configured_confidence = payload.get("confidence_threshold")
        confidence_alias = payload.get("confidence")
        if (
            configured_confidence is not None
            and confidence_alias is not None
            and float(configured_confidence) != float(confidence_alias)
        ):
            raise ValueError(
                f"ROI '{name or '<unnamed>'}' has conflicting confidence and "
                "confidence_threshold values."
            )
        confidence = (
            configured_confidence if configured_confidence is not None else confidence_alias
        )
        return cls(
            name=name,
            shape=shape,
            coordinates=coordinates,
            coordinate_mode=coordinate_mode,
            enabled=bool(payload.get("enabled", True)),
            image_size=(
                _normalise_image_size(payload["image_size"])
                if payload.get("image_size") is not None
                else None
            ),
            confidence_threshold=float(confidence) if confidence is not None else None,
        )


@dataclass(frozen=True)
class PersonTileConfig:
    enabled: bool = False
    size: tuple[int, int] = (960, 960)
    overlap: float = 0.2

    def __post_init__(self) -> None:
        width, height = self.size
        if not (128 <= width <= 4096 and 128 <= height <= 4096):
            raise ValueError("Tile width and height must each be between 128 and 4096 pixels.")
        if not 0.0 <= self.overlap <= 0.9:
            raise ValueError("Tile overlap must be between 0 and 0.9 inclusive.")


@dataclass(frozen=True)
class PersonConfigOverrides:
    confidence_threshold: float | None = None
    image_size: ImageSize = None
    full_frame: bool | None = None
    tile_enabled: bool | None = None
    tile_size: int | tuple[int, int] | None = None
    tile_overlap: float | None = None
    roi_enabled: bool | None = None
    nms_iou_threshold: float | None = None
    nms_containment_threshold: float | None = None


@dataclass(frozen=True)
class PersonPipelineConfig:
    preset: PersonPresetName
    detector_profile: str
    confidence_threshold: float
    image_size: int | tuple[int, int]
    full_frame: bool
    tiling: PersonTileConfig
    roi_enabled: bool
    rois: tuple[PersonROIConfig, ...]
    nms_iou_threshold: float = 0.5
    nms_containment_threshold: float = 0.9

    def __post_init__(self) -> None:
        if not self.detector_profile.strip():
            raise ValueError("Person detector_profile must not be blank.")
        _validate_confidence(self.confidence_threshold)
        _validate_image_size(self.image_size)
        if not 0.0 <= self.nms_iou_threshold <= 1.0:
            raise ValueError("Person NMS IoU threshold must be between 0 and 1.")
        if not 0.0 <= self.nms_containment_threshold <= 1.0:
            raise ValueError("Person NMS containment threshold must be between 0 and 1.")
        roi_names = [roi.name for roi in self.rois]
        if len(set(roi_names)) != len(roi_names):
            raise ValueError("Person ROI names must be unique.")
        if not self.full_frame:
            raise ValueError(
                "The dedicated person pipeline requires the full-frame pass; tiles and ROIs "
                "are additive passes."
            )
        has_enabled_roi = self.roi_enabled and any(roi.enabled for roi in self.rois)
        if not (self.full_frame or self.tiling.enabled or has_enabled_roi):
            raise ValueError("Person pipeline must enable full-frame, tiles, or at least one ROI.")

    def as_dict(self) -> dict[str, Any]:
        return {
            "preset": self.preset.value,
            "detector_profile": self.detector_profile,
            "confidence_threshold": self.confidence_threshold,
            "image_size": self.image_size,
            "full_frame": self.full_frame,
            "tiling": {
                "enabled": self.tiling.enabled,
                "size": list(self.tiling.size),
                "overlap": self.tiling.overlap,
            },
            "roi_enabled": self.roi_enabled,
            "rois": [
                {
                    "name": roi.name,
                    "shape": roi.shape.value,
                    "coordinates": _json_coordinates(roi.coordinates),
                    "coordinate_mode": roi.coordinate_mode.value,
                    "enabled": roi.enabled,
                    "image_size": roi.image_size,
                    "confidence_threshold": roi.confidence_threshold,
                }
                for roi in self.rois
            ],
            "nms_iou_threshold": self.nms_iou_threshold,
            "nms_containment_threshold": self.nms_containment_threshold,
        }


_BUILTIN_PRESETS: dict[PersonPresetName, dict[str, Any]] = {
    PersonPresetName.FAST: {
        "detector_profile": "person_fast",
        "confidence_threshold": 0.25,
        "image_size": 640,
        "full_frame": True,
        "tiling": {"enabled": False, "size": 640, "overlap": 0.0},
        "roi_enabled": False,
        "nms_iou_threshold": 0.55,
        "nms_containment_threshold": 0.9,
    },
    PersonPresetName.BALANCED: {
        "detector_profile": "person_balanced",
        "confidence_threshold": 0.18,
        "image_size": 960,
        "full_frame": True,
        "tiling": {"enabled": False, "size": 960, "overlap": 0.2},
        "nms_iou_threshold": 0.55,
        "nms_containment_threshold": 0.9,
    },
    PersonPresetName.ACCURACY: {
        "detector_profile": "person_accuracy",
        "confidence_threshold": 0.12,
        "image_size": 1280,
        "full_frame": True,
        "tiling": {"enabled": True, "size": 640, "overlap": 0.2},
        "nms_iou_threshold": 0.5,
        "nms_containment_threshold": 0.9,
    },
    PersonPresetName.BASELINE: {
        "detector_profile": "yolo_world",
        "confidence_threshold": 0.5,
        "image_size": 640,
        "full_frame": True,
        "tiling": {"enabled": False, "size": 640, "overlap": 0.0},
        "roi_enabled": False,
        "nms_iou_threshold": 0.5,
        "nms_containment_threshold": 0.9,
    },
}


def person_config_from_mapping(
    document: Mapping[str, Any],
    *,
    preset: PersonPresetName | str | None = None,
    overrides: PersonConfigOverrides | None = None,
) -> PersonPipelineConfig:
    """Resolve a typed effective person config from the full or nested YAML mapping."""

    detection_section = document.get("detection", document)
    if not isinstance(detection_section, Mapping):
        raise ValueError("The detection configuration must be a mapping.")
    person_section = detection_section.get("person_pipeline", {})
    if not isinstance(person_section, Mapping):
        raise ValueError("detection.person_pipeline must be a mapping.")

    selected_preset = preset or person_section.get(
        "default_preset", PersonPresetName.BALANCED.value
    )
    raw_preset = (
        selected_preset.value
        if isinstance(selected_preset, PersonPresetName)
        else str(selected_preset).casefold()
    )
    preset_name = PersonPresetName("baseline" if raw_preset == "benchmark" else raw_preset)
    values = _deep_merge(
        _BUILTIN_PRESETS[preset_name],
        _configured_preset(person_section, preset_name),
    )
    selected_overrides = overrides or PersonConfigOverrides()

    confidence = _override(
        selected_overrides.confidence_threshold, values.get("confidence_threshold")
    )
    image_size = _normalise_image_size(
        _override(selected_overrides.image_size, values.get("image_size"))
    )
    full_frame = bool(_override(selected_overrides.full_frame, values.get("full_frame", True)))

    tile_payload = values.get("tiling", {})
    if not isinstance(tile_payload, Mapping):
        raise ValueError(f"Person preset '{preset_name.value}' tiling must be a mapping.")
    tile_enabled = bool(
        _override(selected_overrides.tile_enabled, tile_payload.get("enabled", False))
    )
    tile_size = _normalise_pair(
        _override(selected_overrides.tile_size, tile_payload.get("size", 960)), "tile size"
    )
    tile_overlap = float(
        _override(selected_overrides.tile_overlap, tile_payload.get("overlap", 0.2))
    )

    raw_rois = person_section.get("rois", ())
    if not isinstance(raw_rois, Sequence) or isinstance(raw_rois, str | bytes):
        raise ValueError("detection.person_pipeline.rois must be a sequence.")
    rois = tuple(
        PersonROIConfig.from_mapping(item) for item in raw_rois if isinstance(item, Mapping)
    )
    if len(rois) != len(raw_rois):
        raise ValueError("Every person ROI entry must be a mapping.")

    roi_enabled = bool(
        _override(
            selected_overrides.roi_enabled,
            values.get("roi_enabled", any(roi.enabled for roi in rois)),
        )
    )
    if roi_enabled and not any(roi.enabled for roi in rois):
        raise ValueError("ROI person inference requires at least one ROI to be enabled.")
    nms_iou = float(
        _override(selected_overrides.nms_iou_threshold, values.get("nms_iou_threshold", 0.5))
    )
    nms_containment = float(
        _override(
            selected_overrides.nms_containment_threshold,
            values.get("nms_containment_threshold", 0.9),
        )
    )
    return PersonPipelineConfig(
        preset=preset_name,
        detector_profile=str(values.get("detector_profile", "")).strip(),
        confidence_threshold=float(confidence),
        image_size=image_size,
        full_frame=full_frame,
        tiling=PersonTileConfig(enabled=tile_enabled, size=tile_size, overlap=tile_overlap),
        roi_enabled=roi_enabled,
        rois=rois,
        nms_iou_threshold=nms_iou,
        nms_containment_threshold=nms_containment,
    )


def _configured_preset(
    person_section: Mapping[str, Any], preset: PersonPresetName
) -> Mapping[str, Any]:
    presets = person_section.get("presets", {})
    if not isinstance(presets, Mapping):
        raise ValueError("detection.person_pipeline.presets must be a mapping.")
    payload = presets.get(preset.value, {})
    if not isinstance(payload, Mapping):
        raise ValueError(f"Person preset '{preset.value}' must be a mapping.")
    return payload


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _normalise_image_size(value: Any) -> int | tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError("Image size must be an integer or [width, height].")
    if isinstance(value, int):
        result: int | tuple[int, int] = value
    else:
        result = _normalise_pair(value, "image size")
    _validate_image_size(result)
    return result


def _normalise_pair(value: Any, label: str) -> tuple[int, int]:
    if isinstance(value, bool):
        raise ValueError(f"{label.title()} must be an integer or [width, height].")
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"{label.title()} must be an integer or [width, height].")


def _validate_confidence(value: float) -> None:
    if not 0.0 <= float(value) <= 1.0:
        raise ValueError("Person confidence threshold must be between 0 and 1.")


def _validate_image_size(value: int | tuple[int, int]) -> None:
    values = (value, value) if isinstance(value, int) else value
    if any(item < 320 or item > 4096 for item in values):
        raise ValueError("Person image size must be between 320 and 4096 pixels.")


def _parse_point(value: Any, roi_name: str) -> tuple[float, float]:
    if not isinstance(value, Sequence) or isinstance(value, str | bytes) or len(value) != 2:
        raise ValueError(f"Polygon ROI '{roi_name or '<unnamed>'}' points must be [x, y].")
    return (float(value[0]), float(value[1]))


def _flatten_coordinates(
    coordinates: tuple[float, ...] | tuple[tuple[float, float], ...],
) -> tuple[float, ...]:
    if coordinates and isinstance(coordinates[0], tuple):
        return tuple(value for point in coordinates for value in point)
    return tuple(float(value) for value in coordinates)


def _polygon_area(points: tuple[tuple[float, float], ...]) -> float:
    shifted = (*points[1:], points[0])
    return (
        sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(points, shifted, strict=True)
        )
        / 2.0
    )


def _override(override: Any, default: Any) -> Any:
    return default if override is None else override


def _json_coordinates(
    coordinates: tuple[float, ...] | tuple[tuple[float, float], ...],
) -> list[float] | list[list[float]]:
    if coordinates and isinstance(coordinates[0], tuple):
        return [[float(point[0]), float(point[1])] for point in coordinates]
    return [float(value) for value in coordinates]
