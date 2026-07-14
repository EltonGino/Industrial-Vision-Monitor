from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.detection.base import Detector
from src.detection.mock_detector import MockDetector
from src.detection.yolo_detector import YoloDetector


def create_detector(detector_type: str, **options: Any) -> Detector:
    """Create a detector only when its type is explicitly selected."""

    normalised = detector_type.casefold().replace("-", "_")
    if normalised in {"mock", "mock_detector"}:
        return MockDetector()
    if normalised in {"yolo", "yolo_world", "ultralytics"}:
        return YoloDetector(**options)
    raise ValueError(
        f"Unknown detector type '{detector_type}'. Expected mock, yolo, or yolo_world."
    )


def detector_from_config(config: Mapping[str, Any]) -> Detector:
    """Build the active detector from the ``detection`` YAML mapping.

    Both the whole YAML document and its nested ``detection`` mapping are accepted.
    Shared confidence settings are merged into the selected YOLO profile.
    """

    section = config.get("detection", config)
    if not isinstance(section, Mapping):
        raise ValueError("The detection configuration must be a mapping.")
    active = str(section.get("active_detector", "mock"))
    profile = section.get(active, {})
    if not isinstance(profile, Mapping):
        raise ValueError(f"Detection profile '{active}' must be a mapping.")
    if profile.get("enabled") is False:
        raise ValueError(
            f"Detection profile '{active}' is disabled. Enable it or select another detector."
        )

    detector_type = str(profile.get("type", active))
    if detector_type.casefold().replace("-", "_") in {"mock", "mock_detector"}:
        return create_detector(detector_type)

    options = {
        key: value for key, value in profile.items() if key not in {"enabled", "notes", "type"}
    }
    options.setdefault("confidence_threshold", section.get("confidence_threshold", 0.5))
    if "class_thresholds" not in options and "class_thresholds" in section:
        options["class_thresholds"] = section["class_thresholds"]
    if "class_aliases" not in options and "class_aliases" in section:
        options["class_aliases"] = section["class_aliases"]
    return create_detector(detector_type, **options)
