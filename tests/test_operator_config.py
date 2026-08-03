from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from src.operator.config import AnnotationMode, OperatorConfig, load_operator_config


def test_operator_config_loads_checked_defaults() -> None:
    config = load_operator_config()

    assert config.annotations.mode is AnnotationMode.OPERATOR
    assert config.incidents.max_representative_screenshots == 3
    assert config.tracking_diagnostics.enabled is True


@pytest.mark.parametrize(
    "payload",
    [
        {"incidents": {"merge_gap_frames": -1}},
        {
            "incidents": {
                "merge_gap_frames": 0,
                "merge_gap_seconds": 0,
            }
        },
        {
            "tracking_diagnostics": {
                "probable_fragmentation_max_distance_ratio": 1.1,
            }
        },
        {"annotations": {"mode": "verbose"}},
        {"annotations": {"show_unknown_magic": True}},
        {
            "annotations": {
                "mode": "operator",
                "show_track_conclusion": False,
            }
        },
    ],
)
def test_operator_config_rejects_invalid_values(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        OperatorConfig.model_validate(payload)


def test_operator_config_rejects_non_mapping_yaml(tmp_path: Path) -> None:
    path = tmp_path / "operator.yaml"
    path.write_text("- operator\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected YAML mapping"):
        load_operator_config(path)
