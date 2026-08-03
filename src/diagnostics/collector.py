from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from src.detection.base import Detection
from src.tracking.base import Track


@dataclass(frozen=True)
class DiagnosticsOptions:
    """Bounded diagnostics sampling options.

    Aggregates are collected for every processed frame. Detailed records are retained
    only when ``enabled`` is true and the frame matches an explicit frame or cadence.
    """

    enabled: bool = False
    selected_frames: frozenset[int] = frozenset()
    every_n_frames: int | None = None
    max_records: int = 100

    def __post_init__(self) -> None:
        if any(frame < 0 for frame in self.selected_frames):
            raise ValueError("diagnostic frame indexes must be non-negative")
        if self.every_n_frames is not None and self.every_n_frames < 1:
            raise ValueError("diagnostic every_n_frames must be at least 1")
        if self.max_records < 0:
            raise ValueError("diagnostic max_records must be non-negative")


@dataclass
class _TimingTotals:
    seconds: float = 0.0
    calls: int = 0

    def add(self, seconds: float, calls: int = 1) -> None:
        if seconds < 0:
            raise ValueError("diagnostic timing values must be non-negative")
        if calls < 0:
            raise ValueError("diagnostic timing call counts must be non-negative")
        self.seconds += float(seconds)
        self.calls += int(calls)

    def as_dict(self) -> dict[str, float | int]:
        average_ms = self.seconds * 1000.0 / self.calls if self.calls else 0.0
        return {
            "calls": self.calls,
            "total_seconds": round(self.seconds, 6),
            "average_ms": round(average_ms, 3),
        }


@dataclass
class DetectionDiagnosticsCollector:
    """Collect aggregate and sampled person-pipeline diagnostics in bounded memory."""

    video_id: str
    options: DiagnosticsOptions = field(default_factory=DiagnosticsOptions)
    tiled_inference_enabled: bool = False
    effective_config: dict[str, Any] = field(default_factory=dict)
    confidence_rejections_available: bool = False
    _frames_observed: int = 0
    _raw_detections: int = 0
    _accepted_before_fusion: int = 0
    _rejected_by_confidence: int = 0
    _rejected_by_internal_tile_boundary: int = 0
    _rejected_by_camera_exclusion: int = 0
    _fused_duplicates: int = 0
    _tracker_detections: int = 0
    _tentative_tracks_created: int = 0
    _confirmed_tracks_created: int = 0
    _expired_tracks: int = 0
    _records_dropped: int = 0
    _records: list[dict[str, Any]] = field(default_factory=list)
    _timings: dict[str, _TimingTotals] = field(default_factory=dict)

    def observe(
        self,
        *,
        frame_index: int,
        raw_detections: Sequence[Detection] = (),
        accepted_before_fusion: Sequence[Detection] = (),
        rejected_by_confidence: Sequence[Detection] = (),
        rejected_by_internal_tile_boundary: Sequence[Detection] = (),
        rejected_by_camera_exclusion: Sequence[Detection] = (),
        removed_by_fusion: Sequence[Detection] = (),
        tracker_detections: Sequence[Detection] = (),
        tentative_tracks: Sequence[Track] = (),
        confirmed_tracks: Sequence[Track] = (),
        expired_tracks: Sequence[Track] = (),
        tentative_tracks_created: int = 0,
        confirmed_tracks_created: int = 0,
        timings: Mapping[str, float | tuple[float, int]] | None = None,
    ) -> None:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        self._frames_observed += 1
        self._raw_detections += len(raw_detections)
        self._accepted_before_fusion += len(accepted_before_fusion)
        self._rejected_by_confidence += len(rejected_by_confidence)
        self._rejected_by_internal_tile_boundary += len(
            rejected_by_internal_tile_boundary
        )
        self._rejected_by_camera_exclusion += len(rejected_by_camera_exclusion)
        self._fused_duplicates += len(removed_by_fusion)
        self._tracker_detections += len(tracker_detections)
        self._tentative_tracks_created += tentative_tracks_created
        self._confirmed_tracks_created += confirmed_tracks_created
        self._expired_tracks += len(expired_tracks)

        for name, value in (timings or {}).items():
            seconds, calls = value if isinstance(value, tuple) else (value, 1)
            self._timings.setdefault(str(name), _TimingTotals()).add(float(seconds), int(calls))

        if not self._should_record(frame_index):
            return
        if len(self._records) >= self.options.max_records:
            self._records_dropped += 1
            return
        self._records.append(
            {
                "frame_index": frame_index,
                "raw_person_detections": _detection_records(raw_detections),
                "rejected_by_confidence": _detection_records(rejected_by_confidence),
                "rejected_by_internal_tile_boundary": _detection_records(
                    rejected_by_internal_tile_boundary
                ),
                "rejected_by_camera_exclusion": _detection_records(
                    rejected_by_camera_exclusion
                ),
                "removed_by_fusion": _detection_records(removed_by_fusion),
                "tracker_detections": _detection_records(tracker_detections),
                "tentative_tracks": _track_records(tentative_tracks),
                "confirmed_tracks": _track_records(confirmed_tracks),
                "expired_tracks": _track_records(expired_tracks),
            }
        )

    def summary(self) -> dict[str, Any]:
        timings = {name: totals.as_dict() for name, totals in sorted(self._timings.items())}
        return {
            "frames_observed": self._frames_observed,
            "raw_detections": self._raw_detections,
            "accepted_before_fusion": self._accepted_before_fusion,
            "accepted_detections": self._tracker_detections,
            "rejected_by_confidence": (
                self._rejected_by_confidence if self.confidence_rejections_available else None
            ),
            "confidence_rejections_available": self.confidence_rejections_available,
            "rejected_by_internal_tile_boundary": (
                self._rejected_by_internal_tile_boundary
            ),
            "rejected_by_camera_exclusion": self._rejected_by_camera_exclusion,
            "fused_duplicates": self._fused_duplicates,
            "tentative_tracks_created": self._tentative_tracks_created,
            "confirmed_tracks_created": self._confirmed_tracks_created,
            "expired_tracks": self._expired_tracks,
            "tiled_inference_enabled": self.tiled_inference_enabled,
            "effective_config": dict(self.effective_config),
            "full_frame_inference_ms_average": _average_ms(timings, "full_frame"),
            "tiled_inference_ms_average": _average_ms(timings, "tile"),
            "roi_inference_ms_average": _average_ms(timings, "roi"),
            "timings": timings,
        }

    def artifact(self) -> dict[str, Any]:
        """Return the versioned artifact payload without fabricating unavailable records."""

        return {
            "schema_version": 1,
            "video_id": self.video_id,
            "sampling": {
                "enabled": self.options.enabled,
                "selected_frames": sorted(self.options.selected_frames),
                "every_n_frames": self.options.every_n_frames,
                "max_records": self.options.max_records,
                "records_written": len(self._records),
                "records_dropped": self._records_dropped,
            },
            "summary": self.summary(),
            "frames": list(self._records),
        }

    def _should_record(self, frame_index: int) -> bool:
        if not self.options.enabled or self.options.max_records == 0:
            return False
        if frame_index in self.options.selected_frames:
            return True
        cadence = self.options.every_n_frames
        return cadence is not None and frame_index % cadence == 0


def _detection_records(detections: Iterable[Detection]) -> list[dict[str, Any]]:
    return [
        {
            "class_name": detection.class_name,
            "confidence": round(float(detection.confidence), 6),
            "bbox": list(detection.bbox),
            "source": detection.metadata.get("source_kind") or detection.metadata.get("source"),
            "pass_id": detection.metadata.get("source_id") or detection.metadata.get("pass_id"),
            "tile_index": detection.metadata.get("tile_index"),
            "roi_name": detection.metadata.get("roi_name"),
            "rejection_reason": detection.metadata.get("rejection_reason"),
            "internal_boundary_sides": detection.metadata.get(
                "internal_boundary_sides"
            ),
            "suppression_method": detection.metadata.get("suppression_method"),
            "intersection_over_smaller": detection.metadata.get(
                "intersection_over_smaller"
            ),
            "camera_profile": detection.metadata.get("camera_profile"),
            "exclusion_region": detection.metadata.get("exclusion_region"),
            "exclusion_coverage": detection.metadata.get("coverage"),
            "exclusion_coverage_threshold": detection.metadata.get(
                "coverage_threshold"
            ),
            "exclusion_region_bbox": detection.metadata.get("region_bbox"),
        }
        for detection in detections
    ]


def _track_records(tracks: Iterable[Track]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for track in tracks:
        state = getattr(track.state, "value", track.state)
        records.append(
            {
                "track_id": track.track_id,
                "bbox": list(track.bbox),
                "confidence": round(float(track.confidence), 6),
                "hits": track.hits,
                "state": state,
            }
        )
    return records


def _average_ms(timings: Mapping[str, dict[str, float | int]], name: str) -> float:
    timing = timings.get(name)
    return float(timing["average_ms"]) if timing is not None else 0.0
