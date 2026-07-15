from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.video.process_video import (
    _resolve_cli_paths,
    _validate_person_cli_options,
    parse_args,
)


def test_cli_keeps_existing_arguments_and_accepts_optional_person_controls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "process_video",
            "--input",
            "camera.mp4",
            "--run-dir",
            "run",
            "--detector",
            "yolo",
            "--person-preset",
            "accuracy",
            "--person-confidence",
            "0.12",
            "--person-image-size",
            "1280",
            "--enable-tiled-person-detection",
            "--tile-size",
            "640",
            "--tile-overlap",
            "0.2",
            "--enable-detection-diagnostics",
            "--diagnostic-frame",
            "7",
            "--diagnostic-frame",
            "19",
        ],
    )

    args = parse_args()
    paths = _resolve_cli_paths(args)

    assert args.person_preset == "accuracy"
    assert args.enable_tiled_person_detection is True
    assert args.diagnostic_frame == [7, 19]
    assert paths["detection_diagnostics_path"] == Path("run/detection_diagnostics.json")


def test_cli_person_controls_remain_optional(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["process_video", "--input", "camera.mp4", "--run-dir", "run"],
    )

    args = parse_args()

    assert args.person_preset is None
    assert args.person_confidence is None
    assert args.enable_tiled_person_detection is None
    assert args.enable_detection_diagnostics is False


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"person_confidence": -0.1}, "person_confidence"),
        ({"person_image_size": 200}, "person_image_size"),
        ({"tile_size": 64}, "tile_size"),
        ({"tile_overlap": 0.95}, "tile_overlap"),
        ({"diagnostic_frame": -1}, "diagnostic_frame"),
        ({"diagnostic_every_n": 0}, "diagnostic_every_n"),
        ({"diagnostics_max_records": -1}, "diagnostics_max_records"),
    ],
)
def test_cli_person_control_bounds(overrides: dict[str, object], message: str) -> None:
    values: dict[str, object] = {
        "person_confidence": None,
        "person_image_size": None,
        "tile_size": None,
        "tile_overlap": None,
        "diagnostic_frame": None,
        "diagnostic_every_n": None,
        "diagnostics_max_records": 100,
    }
    values.update(overrides)

    with pytest.raises(ValueError, match=message):
        _validate_person_cli_options(**values)  # type: ignore[arg-type]
