from __future__ import annotations

import pytest

from src.detection.base import Detection
from src.diagnostics.collector import DetectionDiagnosticsCollector, DiagnosticsOptions
from src.tracking.base import Track


def _person(
    confidence: float,
    source: str = "full_frame",
    **metadata: object,
) -> Detection:
    return Detection(
        "person",
        confidence,
        [0, 0, 20, 40],
        {"source": source, **metadata},
    )


def _track(track_id: int) -> Track:
    return Track(
        track_id=track_id,
        bbox=[0, 0, 20, 40],
        confidence=0.8,
        first_seen_frame=0,
        last_seen_frame=0,
    )


def test_diagnostics_collect_aggregates_without_unbounded_frame_records() -> None:
    collector = DetectionDiagnosticsCollector(
        video_id="run",
        tiled_inference_enabled=True,
        effective_config={"preset": "accuracy"},
        confidence_rejections_available=True,
    )
    collector.observe(
        frame_index=0,
        raw_detections=[_person(0.1), _person(0.9, "tile")],
        accepted_before_fusion=[_person(0.9), _person(0.8, "tile")],
        rejected_by_confidence=[_person(0.1)],
        rejected_by_internal_tile_boundary=[
            _person(
                0.3,
                "tile",
                rejection_reason="tile_internal_boundary",
                internal_boundary_sides=["top"],
            )
        ],
        removed_by_fusion=[_person(0.8, "tile")],
        tracker_detections=[_person(0.9)],
        tentative_tracks=[_track(1)],
        tentative_tracks_created=1,
        timings={"full_frame": 0.01, "tile": (0.02, 2)},
    )

    artifact = collector.artifact()
    assert artifact["frames"] == []
    assert artifact["summary"]["raw_detections"] == 2
    assert artifact["summary"]["fused_duplicates"] == 1
    assert artifact["summary"]["rejected_by_confidence"] == 1
    assert artifact["summary"]["rejected_by_internal_tile_boundary"] == 1
    assert artifact["summary"]["tiled_inference_enabled"] is True
    assert artifact["summary"]["effective_config"] == {"preset": "accuracy"}
    assert artifact["summary"]["timings"]["tile"]["calls"] == 2
    assert artifact["summary"]["tiled_inference_ms_average"] == 10.0


def test_diagnostics_sampling_honors_explicit_frames_cadence_and_bound() -> None:
    options = DiagnosticsOptions(
        enabled=True,
        selected_frames=frozenset({3}),
        every_n_frames=2,
        max_records=2,
    )
    collector = DetectionDiagnosticsCollector(video_id="run", options=options)
    for frame in range(5):
        collector.observe(frame_index=frame, tracker_detections=[_person(0.9)])

    artifact = collector.artifact()
    assert [record["frame_index"] for record in artifact["frames"]] == [0, 2]
    assert artifact["sampling"]["records_dropped"] == 2


def test_diagnostics_preserve_precision_rejection_reasons_and_metadata() -> None:
    collector = DetectionDiagnosticsCollector(
        video_id="run",
        options=DiagnosticsOptions(enabled=True, selected_frames=frozenset({4})),
    )
    boundary = _person(
        0.4,
        "tile",
        rejection_reason="tile_internal_boundary",
        internal_boundary_sides=["top"],
    )
    contained = _person(
        0.8,
        "tile",
        rejection_reason="nms_containment_suppressed",
        suppression_method="containment",
        intersection_over_smaller=1.0,
    )

    collector.observe(
        frame_index=4,
        raw_detections=[boundary],
        rejected_by_internal_tile_boundary=[boundary],
        removed_by_fusion=[contained],
    )

    record = collector.artifact()["frames"][0]
    assert record["raw_person_detections"][0]["rejection_reason"] == (
        "tile_internal_boundary"
    )
    assert record["raw_person_detections"][0]["internal_boundary_sides"] == [
        "top"
    ]
    assert record["rejected_by_internal_tile_boundary"][0][
        "rejection_reason"
    ] == "tile_internal_boundary"
    assert record["removed_by_fusion"][0]["suppression_method"] == "containment"
    assert record["removed_by_fusion"][0]["intersection_over_smaller"] == 1.0


def test_diagnostics_preserve_camera_exclusion_evidence() -> None:
    collector = DetectionDiagnosticsCollector(
        video_id="run",
        options=DiagnosticsOptions(enabled=True, selected_frames=frozenset({8})),
    )
    fixture = _person(
        0.55,
        rejection_reason="camera_exclusion_region",
        camera_profile="mendeley_te7",
        exclusion_region="upper_left_machine_fixture",
        coverage=1.0,
        coverage_threshold=0.8,
        region_bbox=[174, 120, 226, 211],
    )

    collector.observe(
        frame_index=8,
        raw_detections=[fixture],
        rejected_by_camera_exclusion=[fixture],
    )

    artifact = collector.artifact()
    record = artifact["frames"][0]["rejected_by_camera_exclusion"][0]
    assert record["camera_profile"] == "mendeley_te7"
    assert record["exclusion_region"] == "upper_left_machine_fixture"
    assert record["exclusion_coverage"] == 1.0
    assert record["exclusion_coverage_threshold"] == 0.8
    assert record["exclusion_region_bbox"] == [174, 120, 226, 211]
    assert artifact["summary"]["rejected_by_camera_exclusion"] == 1


@pytest.mark.parametrize(
    "options, message",
    [
        (DiagnosticsOptions(selected_frames=frozenset()), None),
        (lambda: DiagnosticsOptions(selected_frames=frozenset({-1})), "non-negative"),
        (lambda: DiagnosticsOptions(every_n_frames=0), "at least 1"),
        (lambda: DiagnosticsOptions(max_records=-1), "non-negative"),
    ],
)
def test_diagnostics_options_validate_bounds(options, message: str | None) -> None:
    if message is None:
        assert isinstance(options, DiagnosticsOptions)
        return
    with pytest.raises(ValueError, match=message):
        options()
