from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PERSON_PRESET_NAMES = ("fast", "balanced", "accuracy", "baseline")


def build_person_pipeline(config_path: Path, preset: str) -> Any:
    """Build the dedicated person pipeline without running or loading its model."""

    if preset not in PERSON_PRESET_NAMES:
        raise ValueError(
            f"Unknown person preset '{preset}'. Expected: {', '.join(PERSON_PRESET_NAMES)}."
        )
    try:
        document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Detection configuration does not exist: {config_path}") from exc
    if not isinstance(document, dict):
        raise ValueError(f"Detection configuration must be a YAML mapping: {config_path}")

    # Keep the model-facing import inside the builder. PersonDetectionPipeline itself
    # remains lazy and does not load weights until detect() receives the first frame.
    from src.detection import PersonPresetName, person_pipeline_from_config

    return person_pipeline_from_config(document, preset=PersonPresetName(preset))
