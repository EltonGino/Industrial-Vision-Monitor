from __future__ import annotations

from pathlib import Path

import pytest

from src.detection import PersonDetectionPipeline, YoloDetector
from src.evaluation.pipeline import PERSON_PRESET_NAMES, build_person_pipeline

ROOT = Path(__file__).resolve().parents[1]


def test_every_evaluation_preset_builds_without_loading_weights() -> None:
    for preset in PERSON_PRESET_NAMES:
        pipeline = build_person_pipeline(ROOT / "configs/detection.yaml", preset)

        assert isinstance(pipeline, PersonDetectionPipeline)
        assert isinstance(pipeline.detector, YoloDetector)
        assert pipeline.config.preset.value == preset
        assert pipeline.detector._model is None


def test_unknown_evaluation_preset_is_rejected_before_config_access(tmp_path: Path) -> None:
    missing_config = tmp_path / "missing.yaml"

    with pytest.raises(ValueError, match="Unknown person preset"):
        build_person_pipeline(missing_config, "turbo")
