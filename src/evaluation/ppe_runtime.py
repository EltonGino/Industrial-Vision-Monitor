from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from src.detection.base import Detector
from src.detection.factory import detector_from_config
from src.evaluation.ppe_config import PPEEvaluationVariant
from src.ppe.association import PPEAssociator
from src.ppe.inference import PPE_OUTPUT_CLASSES, PPEInferenceConfig, WorkerCropPPEPipeline
from src.utils.config import PPERulesConfig, load_ppe_rules_config


@dataclass(frozen=True, slots=True)
class PPEEvaluationRuntime:
    detector: Detector
    pipeline: WorkerCropPPEPipeline
    associator: PPEAssociator
    effective_config: dict[str, Any]


def build_ppe_evaluation_runtime(
    *,
    detection_config_path: Path,
    ppe_rules_path: Path,
    variant: PPEEvaluationVariant,
) -> PPEEvaluationRuntime:
    """Build one lazy PPE-only runtime with overrides applied in memory."""

    document = _load_mapping(detection_config_path, "Detection")
    detection = copy.deepcopy(document.get("detection", {}))
    if not isinstance(detection, dict):
        raise ValueError("Detection configuration must contain a detection mapping.")

    profile_name = str(detection.get("ppe_detector_profile", "")).strip()
    if not profile_name:
        raise ValueError("detection.ppe_detector_profile must not be blank.")
    profile = detection.get(profile_name)
    if not isinstance(profile, dict):
        raise ValueError(f"PPE detector profile '{profile_name}' must be a mapping.")
    configured_thresholds = profile.get("class_thresholds", {})
    if not isinstance(configured_thresholds, Mapping):
        raise ValueError(f"detection.{profile_name}.class_thresholds must be a mapping.")
    profile["class_thresholds"] = {
        **{str(key): float(value) for key, value in configured_thresholds.items()},
        **variant.class_thresholds,
    }
    detection[profile_name] = profile
    detection["active_detector"] = profile_name
    detector = detector_from_config({"detection": detection})

    raw_pipeline = copy.deepcopy(detection.get("ppe_pipeline", {}))
    if not isinstance(raw_pipeline, dict):
        raise ValueError("detection.ppe_pipeline must be a mapping.")
    _apply_pipeline_overrides(raw_pipeline, variant)
    pipeline_config = PPEInferenceConfig.from_mapping(raw_pipeline)
    if pipeline_config.confidence_threshold is not None:
        raise ValueError(
            "PPE evaluation requires confidence_threshold: null so detector class thresholds "
            "remain active. Calibrate named classes through variant.class_thresholds instead."
        )
    pipeline = WorkerCropPPEPipeline(
        detector,
        pipeline_config,
        output_classes=PPE_OUTPUT_CLASSES,
    )

    rules = load_ppe_rules_config(ppe_rules_path)
    associator = _build_associator(rules, detector, variant)
    return PPEEvaluationRuntime(
        detector=detector,
        pipeline=pipeline,
        associator=associator,
        effective_config=_effective_config(
            profile_name=profile_name,
            profile=profile,
            detector=detector,
            pipeline=pipeline_config,
            rules=rules,
            variant=variant,
        ),
    )


def _apply_pipeline_overrides(
    payload: dict[str, Any],
    variant: PPEEvaluationVariant,
) -> None:
    if variant.image_size is not None:
        payload["image_size"] = variant.image_size
    if variant.full_frame_enabled is not None:
        payload["full_frame_enabled"] = variant.full_frame_enabled
    if variant.batch_size is not None:
        payload["batch_size"] = variant.batch_size
    crops = payload.setdefault("worker_crops", {})
    if not isinstance(crops, dict):
        raise ValueError("detection.ppe_pipeline.worker_crops must be a mapping.")
    for key, value in {
        "padding_x_ratio": variant.padding_x_ratio,
        "padding_top_ratio": variant.padding_top_ratio,
        "padding_bottom_ratio": variant.padding_bottom_ratio,
    }.items():
        if value is not None:
            crops[key] = value


def _build_associator(
    rules: PPERulesConfig,
    detector: Detector,
    variant: PPEEvaluationVariant,
) -> PPEAssociator:
    return PPEAssociator(
        required_items=tuple(rules.required_items),
        absence_inference_items=tuple(getattr(detector, "absence_inference_items", ())),
        min_person_height_px=rules.min_person_height_px,
        overlap_threshold=(
            rules.association_overlap
            if variant.association_overlap is None
            else variant.association_overlap
        ),
        detection_confidence=rules.detection_confidence,
    )


def _effective_config(
    *,
    profile_name: str,
    profile: Mapping[str, Any],
    detector: Detector,
    pipeline: PPEInferenceConfig,
    rules: PPERulesConfig,
    variant: PPEEvaluationVariant,
) -> dict[str, Any]:
    crops = pipeline.worker_crops
    effective_thresholds = getattr(
        detector, "class_thresholds", profile.get("class_thresholds", {})
    )
    aliases = getattr(detector, "class_aliases", profile.get("class_aliases", {}))
    required_classes = getattr(detector, "required_classes", profile.get("required_classes", ()))
    output_classes = getattr(detector, "output_classes", profile.get("output_classes"))
    return {
        "variant": variant.as_dict(),
        "detector_profile": profile_name,
        "model_path": profile.get("model_path"),
        "model_revision": profile.get("model_revision"),
        "model_sha256": profile.get("model_sha256"),
        "class_thresholds": dict(sorted(effective_thresholds.items())),
        "detector": {
            "type": profile.get("type"),
            "device": getattr(detector, "device", profile.get("device")),
            "allow_model_download": getattr(
                detector,
                "allow_model_download",
                profile.get("allow_model_download"),
            ),
            "confidence_threshold": getattr(
                detector,
                "confidence_threshold",
                profile.get("confidence_threshold"),
            ),
            "image_size": getattr(detector, "image_size", profile.get("image_size")),
            "class_aliases": dict(sorted(aliases.items())),
            "required_classes": sorted(str(item) for item in required_classes),
            "output_classes": (
                sorted(str(item) for item in output_classes) if output_classes is not None else None
            ),
            "prompts": list(getattr(detector, "prompts", profile.get("prompts", ()))),
        },
        "pipeline": {
            "full_frame_enabled": pipeline.full_frame_enabled,
            "batch_size": pipeline.batch_size,
            "image_size": pipeline.image_size,
            "confidence_threshold": pipeline.confidence_threshold,
            "worker_crops": {
                "enabled": crops.enabled,
                "padding_x_ratio": crops.padding_x_ratio,
                "padding_top_ratio": crops.padding_top_ratio,
                "padding_bottom_ratio": crops.padding_bottom_ratio,
                "min_person_width_px": crops.min_person_width_px,
                "min_person_height_px": crops.min_person_height_px,
                "max_crops_per_frame": crops.max_crops_per_frame,
                "boundary_margin_px": crops.boundary_margin_px,
            },
            "fusion": {
                "iou_threshold": pipeline.fusion.iou_threshold,
                "containment_threshold": pipeline.fusion.containment_threshold,
                "provenance_limit": pipeline.fusion.provenance_limit,
            },
            "output_classes": list(PPE_OUTPUT_CLASSES),
        },
        "association": {
            "required_items": list(rules.required_items),
            "overlap_threshold": (
                rules.association_overlap
                if variant.association_overlap is None
                else variant.association_overlap
            ),
            "min_person_height_px": rules.min_person_height_px,
            "detection_confidence": rules.detection_confidence,
            "absence_inference_items": sorted(
                str(item) for item in getattr(detector, "absence_inference_items", ())
            ),
        },
    }


def ppe_effective_config_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_mapping(path: Path, label: str) -> dict[str, Any]:
    try:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"{label} configuration does not exist: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"{label} configuration is invalid YAML: {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"{label} configuration must be a YAML mapping: {path}")
    return document
