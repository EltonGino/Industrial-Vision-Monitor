from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from src.detection.base import Detection
from src.tracking.bytetrack_tracker import (
    ByteTrackTracker,
    SimpleIoUTracker,
    TrackerDependencyError,
)
from src.tracking.factory import create_tracker


def _person(bbox: list[int], confidence: float = 0.9) -> Detection:
    return Detection("person", confidence, bbox)


def test_simple_iou_expires_tracks_before_matching_and_records_path() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.1, max_age_frames=1)
    first = tracker.update([_person([0, 0, 20, 40])], frame_index=0)[0]
    continued = tracker.update([_person([1, 0, 21, 40])], frame_index=1)[0]

    assert continued.track_id == first.track_id
    assert continued.hits == 2
    assert continued.path_history == [(10, 20), (11, 20)]

    after_gap = tracker.update([_person([1, 0, 21, 40])], frame_index=3)[0]
    assert after_gap.track_id != first.track_id
    assert after_gap.hits == 1
    assert after_gap.path_history == [(11, 20)]


def test_simple_iou_bounds_path_history() -> None:
    tracker = SimpleIoUTracker(iou_threshold=0.1, path_history_size=2)
    tracker.update([_person([0, 0, 10, 10])], 0)
    tracker.update([_person([1, 0, 11, 10])], 1)
    track = tracker.update([_person([2, 0, 12, 10])], 2)[0]

    assert track.path_history == [(6, 5), (7, 5)]


class FakeDetections:
    def __init__(
        self,
        *,
        xyxy: np.ndarray,
        confidence: np.ndarray,
        class_id: np.ndarray,
    ) -> None:
        self.xyxy = xyxy
        self.confidence = confidence
        self.class_id = class_id
        self.tracker_id: np.ndarray | None = None


class FakeByteTrackBackend:
    def __init__(self, options: dict[str, Any]) -> None:
        self.options = options
        self.calls: list[FakeDetections] = []

    def update(self, detections: FakeDetections) -> FakeDetections:
        self.calls.append(detections)
        detections.tracker_id = np.full(len(detections.xyxy), 41, dtype=int)
        return detections


def test_bytetrack_adapter_is_lazy_filters_people_and_preserves_history() -> None:
    backends: list[FakeByteTrackBackend] = []

    def backend_factory(**options: Any) -> FakeByteTrackBackend:
        backend = FakeByteTrackBackend(options)
        backends.append(backend)
        return backend

    tracker = ByteTrackTracker(
        frame_rate=20,
        minimum_consecutive_frames=1,
        backend_factory=backend_factory,
        detections_factory=FakeDetections,
    )
    assert backends == []

    first = tracker.update(
        [_person([0, 0, 20, 40], 0.88), Detection("helmet", 0.9, [4, 2, 12, 9])],
        frame_index=0,
    )[0]
    second = tracker.update([_person([2, 0, 22, 40], 0.84)], frame_index=1)[0]

    assert len(backends) == 1
    assert backends[0].calls[0].xyxy.tolist() == [[0.0, 0.0, 20.0, 40.0]]
    assert first is second
    assert second.track_id == 41
    assert second.hits == 2
    assert second.path_history == [(10, 20), (12, 20)]


def test_bytetrack_dependency_failure_never_silently_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> Any:
        raise TrackerDependencyError("Install trackers and supervision.")

    monkeypatch.setattr("src.tracking.bytetrack_tracker._load_tracker_dependencies", unavailable)
    tracker = ByteTrackTracker()

    with pytest.raises(TrackerDependencyError, match="Install trackers"):
        tracker.update([_person([0, 0, 10, 20])], 0)


def test_tracker_factory_keeps_simple_fallback_explicit() -> None:
    assert isinstance(create_tracker("simple_iou"), SimpleIoUTracker)
    assert isinstance(
        create_tracker(
            "bytetrack",
            backend_factory=lambda **_: FakeByteTrackBackend({}),
            detections_factory=FakeDetections,
        ),
        ByteTrackTracker,
    )
    with pytest.raises(ValueError, match="Unknown tracker"):
        create_tracker("automatic")
