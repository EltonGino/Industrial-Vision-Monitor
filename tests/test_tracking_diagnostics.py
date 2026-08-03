from __future__ import annotations

import pytest

import src.tracking.diagnostics as tracking_diagnostics
from src.tracking.base import Track
from src.tracking.diagnostics import TrackingDiagnosticsCollector
from src.tracking.lifecycle import TrackLifecycleManager


def _track(track_id: int, frame: int, bbox: list[int]) -> Track:
    return Track(
        track_id=track_id,
        bbox=bbox,
        confidence=0.9,
        first_seen_frame=frame,
        last_seen_frame=frame,
    )


def test_tracking_summary_separates_peak_profiles_short_tracks_and_fragments() -> None:
    lifecycle = TrackLifecycleManager(
        minimum_hits=1,
        confirmation_window_frames=1,
        expiration_frames=0,
    )
    collector = TrackingDiagnosticsCollector(
        video_id="video_test",
        source_fps=10.0,
        frame_width=1000,
        frame_height=1000,
        short_track_max_frames=1,
        probable_fragmentation_max_gap_frames=2,
        probable_fragmentation_max_distance_ratio=0.05,
    )

    collector.observe(lifecycle.update([_track(1, 0, [10, 10, 30, 50])], 0))
    collector.observe(lifecycle.update([_track(1, 0, [12, 10, 32, 50])], 1))
    collector.observe(lifecycle.update([], 2))
    collector.observe(lifecycle.update([_track(2, 3, [14, 10, 34, 50])], 3))
    collector.observe(
        lifecycle.update(
            [
                _track(2, 3, [16, 10, 36, 50]),
                _track(3, 4, [800, 800, 840, 880]),
            ],
            4,
        )
    )
    collector.observe(lifecycle.update([], 5))

    artifact = collector.artifact()
    summary = artifact["summary"]

    assert summary["confirmed_track_ids_total"] == 3
    assert summary["peak_confirmed_tracks_visible"] == 2
    assert summary["expired_confirmed_tracks"] == 3
    assert summary["short_confirmed_tracks"] == 1
    assert summary["average_track_duration_frames"] == pytest.approx(5 / 3)
    assert summary["median_track_duration_frames"] == 2.0
    assert summary["probable_fragmentation_count"] == 1
    assert summary["identity_switches"] is None
    assert artifact["probable_fragmentations"] == [
        {
            "from_track_id": 1,
            "to_track_id": 2,
            "from_last_seen_frame": 1,
            "to_first_seen_frame": 3,
            "gap_frames": 1,
            "center_distance_ratio": pytest.approx(0.001414, abs=1e-6),
            "heuristic": "temporal_spatial_continuity",
        }
    ]
    assert artifact == collector.artifact()
    assert "not unique physical people" in artifact["notes"][0]
    assert "not a verified identity switch" in artifact["notes"][1]


def test_disabled_tracking_diagnostics_remain_truthfully_empty() -> None:
    lifecycle = TrackLifecycleManager(minimum_hits=1)
    collector = TrackingDiagnosticsCollector(
        video_id="video_test",
        source_fps=10.0,
        frame_width=100,
        frame_height=100,
        enabled=False,
    )

    collector.observe(lifecycle.update([_track(1, 0, [0, 0, 10, 20])], 0))
    artifact = collector.artifact()

    assert artifact["enabled"] is False
    assert artifact["summary"]["frames_observed"] == 0
    assert artifact["summary"]["confirmed_track_ids_total"] == 0
    assert artifact["tracks"] == []
    assert artifact["probable_fragmentations"] == []


def test_fragmentation_candidates_are_deterministically_bounded() -> None:
    lifecycle = TrackLifecycleManager(
        minimum_hits=1,
        confirmation_window_frames=1,
        expiration_frames=0,
    )
    collector = TrackingDiagnosticsCollector(
        video_id="video_test",
        source_fps=10.0,
        frame_width=100,
        frame_height=100,
        probable_fragmentation_max_gap_frames=5,
        probable_fragmentation_max_distance_ratio=0.1,
        max_fragmentation_candidates=2,
    )

    for frame_index, track_id in enumerate((1, 2, 3, 4)):
        collector.observe(
            lifecycle.update([_track(track_id, frame_index, [10, 10, 20, 30])], frame_index)
        )

    artifact = collector.artifact()

    assert artifact["configuration"]["max_fragmentation_candidates"] == 2
    assert artifact["summary"]["probable_fragmentation_count"] == 2
    assert [
        (candidate["from_track_id"], candidate["to_track_id"])
        for candidate in artifact["probable_fragmentations"]
    ] == [(1, 2), (2, 3)]


def test_fragmentation_limit_stops_before_expanding_dense_candidate_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lifecycle = TrackLifecycleManager(
        minimum_hits=1,
        confirmation_window_frames=1,
        expiration_frames=0,
    )
    collector = TrackingDiagnosticsCollector(
        video_id="video_test",
        source_fps=10.0,
        frame_width=100,
        frame_height=100,
        probable_fragmentation_max_gap_frames=0,
        probable_fragmentation_max_distance_ratio=1.0,
        max_fragmentation_candidates=1,
    )
    source_count = 40
    collector.observe(
        lifecycle.update(
            [_track(track_id, 0, [10, 10, 20, 30]) for track_id in range(source_count)],
            0,
        )
    )
    collector.observe(
        lifecycle.update(
            [
                _track(track_id, 1, [10, 10, 20, 30])
                for track_id in range(source_count, source_count * 2)
            ],
            1,
        )
    )

    distance_calls = 0
    real_center_distance = tracking_diagnostics._center_distance

    def counting_center_distance(
        first: tuple[int, int, int, int],
        second: tuple[int, int, int, int],
    ) -> float:
        nonlocal distance_calls
        distance_calls += 1
        return real_center_distance(first, second)

    monkeypatch.setattr(tracking_diagnostics, "_center_distance", counting_center_distance)

    artifact = collector.artifact()

    assert len(artifact["probable_fragmentations"]) == 1
    assert distance_calls == source_count


def test_artifact_reuses_fragmentations_for_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    lifecycle = TrackLifecycleManager(minimum_hits=1, expiration_frames=0)
    collector = TrackingDiagnosticsCollector(
        video_id="video_test",
        source_fps=10.0,
        frame_width=100,
        frame_height=100,
    )
    collector.observe(lifecycle.update([_track(1, 0, [10, 10, 20, 30])], 0))
    collector.observe(lifecycle.update([_track(2, 1, [10, 10, 20, 30])], 1))

    calls = 0
    real_fragmentations = collector._probable_fragmentations

    def counting_fragmentations(records: list[object]) -> list[dict[str, object]]:
        nonlocal calls
        calls += 1
        return real_fragmentations(records)  # type: ignore[arg-type,return-value]

    monkeypatch.setattr(collector, "_probable_fragmentations", counting_fragmentations)

    artifact = collector.artifact()

    assert calls == 1
    assert artifact["summary"]["probable_fragmentation_count"] == len(
        artifact["probable_fragmentations"]
    )


def test_zero_fragmentation_candidate_limit_reports_none() -> None:
    lifecycle = TrackLifecycleManager(minimum_hits=1, expiration_frames=0)
    collector = TrackingDiagnosticsCollector(
        video_id="video_test",
        source_fps=10.0,
        frame_width=100,
        frame_height=100,
        max_fragmentation_candidates=0,
    )

    collector.observe(lifecycle.update([_track(1, 0, [10, 10, 20, 30])], 0))
    collector.observe(lifecycle.update([_track(2, 1, [10, 10, 20, 30])], 1))

    artifact = collector.artifact()
    assert artifact["summary"]["probable_fragmentation_count"] == 0
    assert artifact["probable_fragmentations"] == []


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"short_track_max_frames": -1}, "short_track_max_frames"),
        (
            {"probable_fragmentation_max_gap_frames": -1},
            "probable_fragmentation_max_gap_frames",
        ),
        (
            {"probable_fragmentation_max_distance_ratio": 1.1},
            "probable_fragmentation_max_distance_ratio",
        ),
        ({"max_fragmentation_candidates": -1}, "max_fragmentation_candidates"),
    ],
)
def test_tracking_diagnostics_reject_invalid_configuration(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        TrackingDiagnosticsCollector(
            video_id="video_test",
            source_fps=10.0,
            frame_width=100,
            frame_height=100,
            **kwargs,  # type: ignore[arg-type]
        )
