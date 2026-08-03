from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.operator.config import AnnotationMode
from src.ppe.profile import PPEStatus
from src.tracking.base import Track, TrackState
from src.video.annotator import (
    _rectangles_overlap,
    _track_label,
    _truncate_text_to_width,
    cv2,
)


def _track() -> Track:
    return Track(
        track_id=12,
        bbox=[10, 20, 80, 180],
        confidence=0.9,
        state=TrackState.CONFIRMED,
        first_seen_frame=0,
        last_seen_frame=3,
    )


def test_operator_label_prioritises_conclusion_and_hides_unknown_items() -> None:
    missing = SimpleNamespace(
        status=PPEStatus.MISSING,
        current_observation=SimpleNamespace(status=PPEStatus.UNKNOWN),
        track_conclusion=SimpleNamespace(status=PPEStatus.MISSING),
    )
    unknown = SimpleNamespace(status=PPEStatus.UNKNOWN)
    profile = SimpleNamespace(
        ppe_profile={
            "helmet": unknown,
            "vest": missing,
            "gloves": unknown,
            "boots": unknown,
            "goggles": unknown,
        }
    )

    lines, _ = _track_label(
        _track(),
        profile,
        mode=AnnotationMode.OPERATOR,
        diagnostics_enabled=False,
        small_person_height_px=64,
        show_current_observation=True,
        show_track_conclusion=True,
        show_unverified_items=False,
    )

    assert lines == ["Worker #12", "MISSING VEST", "Not currently verified"]
    assert all("gloves" not in line.casefold() for line in lines)


def test_label_collision_check_treats_touching_edges_as_non_overlapping() -> None:
    assert _rectangles_overlap((0, 0, 10, 10), (5, 5, 15, 15)) is True
    assert _rectangles_overlap((0, 0, 10, 10), (10, 0, 20, 10)) is False


def test_long_annotation_text_is_truncated_to_the_panel_width() -> None:
    if cv2 is None:
        pytest.skip("OpenCV is not installed")
    fitted = _truncate_text_to_width(
        "MISSING HELMET, VEST, GLOVES, BOOTS, GOGGLES",
        max_width=90,
        scale=0.48,
        thickness=1,
    )

    assert fitted.endswith("...")
    assert cv2.getTextSize(fitted, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0] <= 90
