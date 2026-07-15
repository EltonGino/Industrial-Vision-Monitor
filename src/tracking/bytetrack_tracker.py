from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from src.detection.base import Detection
from src.tracking.base import Track, Tracker


class TrackerDependencyError(RuntimeError):
    """Raised when the maintained ByteTrack runtime is unavailable."""


class ByteTrackTracker(Tracker):
    """Adapter for Roboflow's maintained ``trackers`` ByteTrack implementation.

    The optional tracking packages and backend instance are loaded only on the first
    update. Dependency failures are explicit: callers that want the lightweight IoU
    implementation must deliberately select :class:`SimpleIoUTracker`.
    """

    name = "bytetrack-tracker"

    def __init__(
        self,
        *,
        lost_track_buffer: int = 30,
        frame_rate: float = 30.0,
        track_activation_threshold: float = 0.20,
        minimum_consecutive_frames: int = 1,
        minimum_iou_threshold: float = 0.1,
        high_conf_det_threshold: float = 0.20,
        path_history_size: int = 120,
        backend_factory: Callable[..., Any] | None = None,
        detections_factory: Callable[..., Any] | None = None,
    ) -> None:
        if lost_track_buffer < 0:
            raise ValueError("lost_track_buffer must be non-negative.")
        if frame_rate <= 0:
            raise ValueError("frame_rate must be positive.")
        if minimum_consecutive_frames < 1:
            raise ValueError("minimum_consecutive_frames must be at least 1.")
        if path_history_size < 1:
            raise ValueError("path_history_size must be at least 1.")
        for name, value in {
            "track_activation_threshold": track_activation_threshold,
            "minimum_iou_threshold": minimum_iou_threshold,
            "high_conf_det_threshold": high_conf_det_threshold,
        }.items():
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1.")
        if (backend_factory is None) != (detections_factory is None):
            raise ValueError(
                "backend_factory and detections_factory must either both be provided or both "
                "omitted."
            )

        self.frame_rate = float(frame_rate)
        self.path_history_size = path_history_size
        self.max_age_frames = math.ceil(lost_track_buffer * self.frame_rate / 30.0)
        self._backend_options = {
            "lost_track_buffer": lost_track_buffer,
            "frame_rate": self.frame_rate,
            "track_activation_threshold": track_activation_threshold,
            "minimum_consecutive_frames": minimum_consecutive_frames,
            "minimum_iou_threshold": minimum_iou_threshold,
            "high_conf_det_threshold": high_conf_det_threshold,
        }
        self._backend_factory = backend_factory
        self._detections_factory = detections_factory
        self._backend: Any | None = None
        self._tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        backend, detections_factory = self._ensure_backend()
        self._expire_cached_tracks(frame_index)
        persons = [detection for detection in detections if detection.class_name == "person"]
        tracker_input = detections_factory(
            xyxy=np.asarray([detection.bbox for detection in persons], dtype=float).reshape(-1, 4),
            confidence=np.asarray([detection.confidence for detection in persons], dtype=float),
            class_id=np.zeros(len(persons), dtype=int),
        )
        try:
            tracked = backend.update(tracker_input)
        except Exception as exc:
            raise RuntimeError(
                f"ByteTrack update failed at frame {frame_index}: {exc}. Check that trackers and "
                "supervision versions match the project requirements."
            ) from exc

        tracker_ids = _as_list(getattr(tracked, "tracker_id", None))
        boxes = _as_list(getattr(tracked, "xyxy", None))
        confidences = _as_list(getattr(tracked, "confidence", None))
        if not tracker_ids:
            return []
        if not confidences:
            confidences = [1.0] * len(tracker_ids)
        if not (len(tracker_ids) == len(boxes) == len(confidences)):
            raise RuntimeError(
                "ByteTrack returned inconsistent tracker_id, xyxy, and confidence arrays."
            )

        updated: list[Track] = []
        for raw_track_id, raw_bbox, raw_confidence in zip(
            tracker_ids, boxes, confidences, strict=True
        ):
            track_id = int(raw_track_id)
            if track_id < 0:
                continue
            bbox = [int(round(float(coordinate))) for coordinate in raw_bbox]
            confidence = float(raw_confidence)
            track = self._tracks.get(track_id)
            if track is None:
                track = Track(
                    track_id=track_id,
                    bbox=bbox,
                    confidence=confidence,
                    first_seen_frame=frame_index,
                    last_seen_frame=frame_index,
                )
                self._tracks[track_id] = track
            else:
                track.bbox = bbox
                track.confidence = confidence
                track.last_seen_frame = frame_index
                track.hits += 1
            _record_position(track, self.path_history_size)
            updated.append(track)
        return sorted(updated, key=lambda item: item.track_id)

    def _ensure_backend(self) -> tuple[Any, Callable[..., Any]]:
        if self._backend is not None and self._detections_factory is not None:
            return self._backend, self._detections_factory

        if self._backend_factory is None or self._detections_factory is None:
            backend_factory, detections_factory = _load_tracker_dependencies()
            self._backend_factory = backend_factory
            self._detections_factory = detections_factory
        self._backend = self._backend_factory(**self._backend_options)
        return self._backend, self._detections_factory

    def _expire_cached_tracks(self, frame_index: int) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if frame_index - track.last_seen_frame > self.max_age_frames
        ]
        for track_id in expired:
            del self._tracks[track_id]


class SimpleIoUTracker(Tracker):
    """Small deterministic IoU tracker for explicit mock/offline operation."""

    name = "simple-iou-tracker"

    def __init__(
        self,
        iou_threshold: float = 0.2,
        max_age_frames: int = 12,
        path_history_size: int = 120,
    ) -> None:
        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1.")
        if max_age_frames < 0:
            raise ValueError("max_age_frames must be non-negative.")
        if path_history_size < 1:
            raise ValueError("path_history_size must be at least 1.")
        self.iou_threshold = iou_threshold
        self.max_age_frames = max_age_frames
        self.path_history_size = path_history_size
        self._next_id = 1
        self._tracks: dict[int, Track] = {}

    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        self._expire_old_tracks(frame_index)
        persons = [detection for detection in detections if detection.class_name == "person"]
        matched_track_ids: set[int] = set()
        updated: list[Track] = []

        for detection in persons:
            track = self._best_match(detection, matched_track_ids)
            if track is None:
                track = Track(
                    track_id=self._next_id,
                    bbox=list(detection.bbox),
                    confidence=detection.confidence,
                    first_seen_frame=frame_index,
                    last_seen_frame=frame_index,
                )
                self._tracks[track.track_id] = track
                self._next_id += 1
            else:
                track.bbox = list(detection.bbox)
                track.confidence = detection.confidence
                track.last_seen_frame = frame_index
                track.hits += 1

            _record_position(track, self.path_history_size)
            matched_track_ids.add(track.track_id)
            updated.append(track)

        return sorted(updated, key=lambda item: item.track_id)

    def _best_match(self, detection: Detection, matched_track_ids: set[int]) -> Track | None:
        best_track: Track | None = None
        best_score = 0.0

        for track in self._tracks.values():
            if track.track_id in matched_track_ids:
                continue
            score = _iou(track.bbox, detection.bbox)
            if score > best_score:
                best_score = score
                best_track = track

        if best_score < self.iou_threshold:
            return None
        return best_track

    def _expire_old_tracks(self, frame_index: int) -> None:
        expired = [
            track_id
            for track_id, track in self._tracks.items()
            if frame_index - track.last_seen_frame > self.max_age_frames
        ]
        for track_id in expired:
            del self._tracks[track_id]


def _load_tracker_dependencies() -> tuple[Callable[..., Any], Callable[..., Any]]:
    try:
        import supervision as sv
        from trackers import ByteTrackTracker as RoboflowByteTrackTracker
    except ImportError as exc:  # pragma: no cover - depends on optional runtime packages
        raise TrackerDependencyError(
            "ByteTrack requires the maintained `trackers` package and `supervision`. Install "
            "the project requirements or run `pip install trackers supervision`, then retry. "
            "Select `simple_iou` explicitly only when deterministic fallback tracking is intended."
        ) from exc
    return RoboflowByteTrackTracker, sv.Detections


def _record_position(track: Track, maximum_size: int) -> None:
    x1, y1, x2, y2 = track.bbox
    track.path_history.append(((x1 + x2) // 2, (y1 + y2) // 2))
    if len(track.path_history) > maximum_size:
        del track.path_history[: len(track.path_history) - maximum_size]


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return list(tolist())
    return list(value)


def _iou(a: list[int], b: list[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union
