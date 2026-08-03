from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from src.detection.yolo_detector import YoloDetector
from src.evaluation.ppe_config import (
    PPEEvaluationConfig,
    PPEEvaluationVariant,
    load_ppe_evaluation_config,
)
from src.evaluation.ppe_runtime import (
    build_ppe_evaluation_runtime,
    ppe_effective_config_sha256,
)

ROOT = Path(__file__).resolve().parents[1]


def test_checked_in_ppe_evaluation_variants_are_valid() -> None:
    config = load_ppe_evaluation_config(ROOT / "configs/evaluation.yaml")

    assert config.default_split == "validation"
    assert config.variant("baseline").image_size is None
    assert config.variant("resolution_1280").image_size == 1280
    assert config.variant("padding_10").padding_x_ratio == 0.10
    assert config.variant("thresholds_higher").class_thresholds["gloves"] == 0.70


def test_ppe_runtime_inherits_baseline_without_loading_weights() -> None:
    runtime = build_ppe_evaluation_runtime(
        detection_config_path=ROOT / "configs/detection.yaml",
        ppe_rules_path=ROOT / "configs/ppe_rules.yaml",
        variant=PPEEvaluationVariant("baseline"),
    )

    assert isinstance(runtime.detector, YoloDetector)
    assert runtime.detector._model is None
    assert runtime.pipeline.config.image_size == 896
    assert runtime.pipeline.config.worker_crops.padding_x_ratio == 0.20
    assert runtime.pipeline.config.confidence_threshold is None
    assert runtime.detector.class_thresholds["vest"] == 0.45
    assert runtime.effective_config["detector"]["required_classes"] == sorted(
        runtime.detector.required_classes
    )
    assert runtime.effective_config["pipeline"]["fusion"] == {
        "iou_threshold": 0.55,
        "containment_threshold": 0.85,
        "provenance_limit": 8,
    }


def test_ppe_runtime_applies_variant_only_in_memory() -> None:
    variant = PPEEvaluationVariant(
        "lower",
        image_size=640,
        padding_x_ratio=0.10,
        padding_top_ratio=0.15,
        padding_bottom_ratio=0.25,
        class_thresholds={"vest": 0.40, "gloves": 0.60},
    )
    runtime = build_ppe_evaluation_runtime(
        detection_config_path=ROOT / "configs/detection.yaml",
        ppe_rules_path=ROOT / "configs/ppe_rules.yaml",
        variant=variant,
    )

    assert runtime.pipeline.config.image_size == 640
    assert runtime.pipeline.config.worker_crops.padding_x_ratio == 0.10
    assert runtime.pipeline.config.worker_crops.padding_top_ratio == 0.15
    assert runtime.pipeline.config.worker_crops.padding_bottom_ratio == 0.25
    assert runtime.detector.class_thresholds["vest"] == 0.40
    assert runtime.detector.class_thresholds["gloves"] == 0.60

    checked_in = yaml.safe_load((ROOT / "configs/detection.yaml").read_text(encoding="utf-8"))
    assert checked_in["detection"]["ppe_specialist"]["class_thresholds"]["vest"] == 0.45


def test_effective_hash_changes_for_behavior_changing_fusion_config(tmp_path: Path) -> None:
    baseline = build_ppe_evaluation_runtime(
        detection_config_path=ROOT / "configs/detection.yaml",
        ppe_rules_path=ROOT / "configs/ppe_rules.yaml",
        variant=PPEEvaluationVariant("baseline"),
    )
    document = yaml.safe_load((ROOT / "configs/detection.yaml").read_text(encoding="utf-8"))
    document["detection"]["ppe_pipeline"]["fusion"]["iou_threshold"] = 0.61
    changed_path = tmp_path / "changed-detection.yaml"
    changed_path.write_text(yaml.safe_dump(document), encoding="utf-8")
    changed = build_ppe_evaluation_runtime(
        detection_config_path=changed_path,
        ppe_rules_path=ROOT / "configs/ppe_rules.yaml",
        variant=PPEEvaluationVariant("baseline"),
    )

    assert ppe_effective_config_sha256(baseline.effective_config) != ppe_effective_config_sha256(
        changed.effective_config
    )


def test_runtime_rejects_global_threshold_that_disables_class_thresholds(
    tmp_path: Path,
) -> None:
    document = yaml.safe_load((ROOT / "configs/detection.yaml").read_text(encoding="utf-8"))
    document["detection"]["ppe_pipeline"]["confidence_threshold"] = 0.35
    detection_path = tmp_path / "detection.yaml"
    detection_path.write_text(yaml.safe_dump(document), encoding="utf-8")

    with pytest.raises(ValueError, match="class thresholds remain active"):
        build_ppe_evaluation_runtime(
            detection_config_path=detection_path,
            ppe_rules_path=ROOT / "configs/ppe_rules.yaml",
            variant=PPEEvaluationVariant("baseline"),
        )


def test_ppe_variant_validation_rejects_unsupported_classes_and_duplicate_names() -> None:
    with pytest.raises(ValueError, match="Unsupported PPE threshold classes"):
        PPEEvaluationVariant("bad", class_thresholds={"person": 0.5})

    with pytest.raises(ValueError, match="names must be unique"):
        PPEEvaluationConfig(variants=(PPEEvaluationVariant("same"), PPEEvaluationVariant("same")))

    with pytest.raises(ValueError, match="unknown setting"):
        PPEEvaluationVariant.from_mapping("bad-key", {"imag_size": 640})

    with pytest.raises(ValueError, match="filename-safe"):
        PPEEvaluationVariant("unsafe/name")

    with pytest.raises(ValueError, match="not boolean"):
        PPEEvaluationVariant.from_mapping("bad-threshold", {"class_thresholds": {"vest": True}})
