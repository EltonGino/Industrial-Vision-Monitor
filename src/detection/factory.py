from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.detection.base import Detector
from src.detection.config import (
    PersonConfigOverrides,
    PersonPresetName,
    person_config_from_mapping,
)
from src.detection.mock_detector import MockDetector
from src.detection.person_pipeline import PersonDetectionPipeline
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
    if profile.get("require_model_sha256") is True and not profile.get("model_sha256"):
        raise ValueError(
            f"Detection profile '{active}' requires model_sha256 before it can be selected. "
            "Record the exact approved artifact digest instead of loading mutable local weights."
        )

    global_thresholds = _validated_threshold_mapping(
        section.get("class_thresholds", {}), "detection.class_thresholds"
    )
    profile_thresholds = _validated_threshold_mapping(
        profile.get("class_thresholds", {}),
        f"detection.{active}.class_thresholds",
    )

    detector_type = str(profile.get("type", active))
    if detector_type.casefold().replace("-", "_") in {"mock", "mock_detector"}:
        return create_detector(detector_type)

    options = {
        key: value
        for key, value in profile.items()
        if key not in {"enabled", "notes", "require_model_sha256", "type"}
    }
    options.setdefault("confidence_threshold", section.get("confidence_threshold", 0.5))
    if global_thresholds or profile_thresholds:
        options["class_thresholds"] = {**global_thresholds, **profile_thresholds}
    if "class_aliases" not in options and "class_aliases" in section:
        options["class_aliases"] = section["class_aliases"]
    return create_detector(detector_type, **options)


def _validated_threshold_mapping(value: Any, label: str) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    validated: dict[str, float] = {}
    for class_name, raw_threshold in value.items():
        if isinstance(raw_threshold, bool):
            raise ValueError(f"{label}.{class_name} must be between 0 and 1.")
        try:
            threshold = float(raw_threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{label}.{class_name} must be between 0 and 1.") from exc
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"{label}.{class_name} must be between 0 and 1.")
        validated[str(class_name)] = threshold
    return validated


def person_pipeline_from_config(
    config: Mapping[str, Any],
    *,
    preset: PersonPresetName | str | None = None,
    overrides: PersonConfigOverrides | None = None,
    detector_override: Detector | None = None,
) -> PersonDetectionPipeline:
    """Build the effective dedicated-person pipeline without loading model weights."""

    person_config = person_config_from_mapping(config, preset=preset, overrides=overrides)
    if detector_override is not None:
        detector = detector_override
    else:
        section = config.get("detection", config)
        if not isinstance(section, Mapping):
            raise ValueError("The detection configuration must be a mapping.")
        profile = section.get(person_config.detector_profile)
        if not isinstance(profile, Mapping):
            raise ValueError(
                f"Person detector profile '{person_config.detector_profile}' is not configured."
            )
        selected = dict(section)
        selected["active_detector"] = person_config.detector_profile
        detector = detector_from_config({"detection": selected})
    return PersonDetectionPipeline(detector, person_config)
