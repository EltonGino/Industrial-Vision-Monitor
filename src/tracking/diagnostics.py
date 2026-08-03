from __future__ import annotations

import math
import statistics
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any

from src.tracking.lifecycle import TrackLifecycleResult


@dataclass(frozen=True, slots=True)
class TrackingDiagnosticsConfig:
    enabled: bool = True
    short_track_max_frames: int = 12
    probable_fragmentation_max_gap_frames: int = 20
    probable_fragmentation_max_distance_ratio: float = 0.20
    max_fragmentation_candidates: int = 100

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("tracking diagnostics enabled must be boolean")
        if self.short_track_max_frames < 0:
            raise ValueError("short_track_max_frames must be non-negative")
        if self.probable_fragmentation_max_gap_frames < 0:
            raise ValueError("probable_fragmentation_max_gap_frames must be non-negative")
        ratio = self.probable_fragmentation_max_distance_ratio
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError("probable_fragmentation_max_distance_ratio must be between 0 and 1")
        if self.max_fragmentation_candidates < 0:
            raise ValueError("max_fragmentation_candidates must be non-negative")


@dataclass(slots=True)
class _TrackRecord:
    track_id: int
    first_seen_frame: int
    first_observed_frame: int
    last_seen_frame: int
    first_bbox: tuple[int, int, int, int]
    last_bbox: tuple[int, int, int, int]
    observed_frames: int = 0
    confirmed_observed_frames: int = 0
    confirmed_at_frame: int | None = None
    expired_at_frame: int | None = None
    ever_tentative: bool = True

    @property
    def confirmed(self) -> bool:
        return self.confirmed_at_frame is not None

    @property
    def duration_frames(self) -> int:
        return max(1, self.last_seen_frame - self.first_seen_frame + 1)

    @property
    def final_state(self) -> str:
        if self.expired_at_frame is not None:
            return "expired"
        return "confirmed" if self.confirmed else "tentative"


class TrackingDiagnosticsCollector:
    """Collect deterministic lifecycle quality summaries without frame histories.

    Memory grows by one compact record per tracker ID, not by processed frame. The
    probable-fragmentation result is an anonymous continuity heuristic based only on time
    and bounding-box position; it never claims a verified identity switch.
    """

    def __init__(
        self,
        *,
        video_id: str,
        source_fps: float,
        frame_width: int,
        frame_height: int,
        enabled: bool = True,
        short_track_max_frames: int = 12,
        probable_fragmentation_max_gap_frames: int = 20,
        probable_fragmentation_max_distance_ratio: float = 0.20,
        max_fragmentation_candidates: int = 100,
    ) -> None:
        if not video_id.strip():
            raise ValueError("video_id must not be blank")
        if not math.isfinite(source_fps) or source_fps <= 0:
            raise ValueError("source_fps must be a finite positive value")
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("frame dimensions must be positive")
        self.video_id = video_id
        self.source_fps = float(source_fps)
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.config = TrackingDiagnosticsConfig(
            enabled=enabled,
            short_track_max_frames=short_track_max_frames,
            probable_fragmentation_max_gap_frames=(probable_fragmentation_max_gap_frames),
            probable_fragmentation_max_distance_ratio=(probable_fragmentation_max_distance_ratio),
            max_fragmentation_candidates=max_fragmentation_candidates,
        )
        self._records: dict[int, _TrackRecord] = {}
        self._frames_observed = 0
        self._peak_confirmed_visible = 0
        self._last_frame_index: int | None = None

    def observe(self, result: TrackLifecycleResult) -> None:
        if not self.config.enabled:
            return
        frame_index = result.frame_index
        if self._last_frame_index is not None and frame_index <= self._last_frame_index:
            raise ValueError("tracking diagnostic frames must be strictly increasing")
        self._last_frame_index = frame_index
        self._frames_observed += 1
        self._peak_confirmed_visible = max(
            self._peak_confirmed_visible,
            len(result.confirmed),
        )
        tentative_ids = {track.track_id for track in result.tentative}
        confirmed_ids = {track.track_id for track in result.confirmed}
        expired_ids = {track.track_id for track in result.expired}

        for track in result.all_visible:
            record = self._records.get(track.track_id)
            if record is not None and track.track_id in expired_ids:
                # If a backend returns an old ID after a terminal gap, lifecycle marks
                # the newly supplied box expired. Keep the last box from the real prior
                # trajectory rather than treating the recycled observation as continuity.
                continue
            bbox = _bbox_tuple(track.bbox)
            if record is None:
                record = _TrackRecord(
                    track_id=track.track_id,
                    first_seen_frame=min(track.first_seen_frame, frame_index),
                    first_observed_frame=frame_index,
                    last_seen_frame=frame_index,
                    first_bbox=bbox,
                    last_bbox=bbox,
                )
                self._records[track.track_id] = record
            record.last_seen_frame = max(record.last_seen_frame, frame_index)
            record.last_bbox = bbox
            record.observed_frames += 1
            if track.track_id in tentative_ids:
                record.ever_tentative = True
            if track.track_id in confirmed_ids:
                record.confirmed_observed_frames += 1
                if record.confirmed_at_frame is None:
                    record.confirmed_at_frame = frame_index

        for track in result.expired:
            record = self._records.get(track.track_id)
            if record is None:
                bbox = _bbox_tuple(track.bbox)
                record = _TrackRecord(
                    track_id=track.track_id,
                    first_seen_frame=min(track.first_seen_frame, track.last_seen_frame),
                    first_observed_frame=track.last_seen_frame,
                    last_seen_frame=track.last_seen_frame,
                    first_bbox=bbox,
                    last_bbox=bbox,
                )
                self._records[track.track_id] = record
            if record.expired_at_frame is None:
                record.expired_at_frame = frame_index

    def summary(self) -> dict[str, Any]:
        records = list(self._records.values()) if self.config.enabled else []
        confirmed = [record for record in records if record.confirmed]
        fragmentations = self._probable_fragmentations(confirmed)
        return self._summary_payload(records, confirmed, fragmentations)

    def _summary_payload(
        self,
        records: list[_TrackRecord],
        confirmed: list[_TrackRecord],
        fragmentations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        durations = [record.duration_frames for record in confirmed]
        expired = [record for record in records if record.expired_at_frame is not None]
        short = [
            record
            for record in confirmed
            if record.duration_frames <= self.config.short_track_max_frames
        ]
        return {
            "frames_observed": self._frames_observed,
            "peak_confirmed_tracks_visible": self._peak_confirmed_visible,
            "total_track_ids": len(records),
            "tentative_track_ids_total": len(records),
            "confirmed_track_ids_total": len(confirmed),
            "expired_track_ids_total": len(expired),
            "tentative_tracks": len(records),
            "confirmed_tracks": len(confirmed),
            "expired_tracks": len(expired),
            "expired_tentative_tracks": sum(not record.confirmed for record in expired),
            "expired_confirmed_tracks": sum(record.confirmed for record in expired),
            "short_confirmed_tracks": len(short),
            "average_track_duration_frames": _mean(durations),
            "median_track_duration_frames": _median(durations),
            "average_track_duration_seconds": _frames_to_seconds(_mean(durations), self.source_fps),
            "median_track_duration_seconds": _frames_to_seconds(
                _median(durations), self.source_fps
            ),
            "probable_fragmentation_count": len(fragmentations),
            "identity_switches": None,
        }

    def artifact(self) -> dict[str, Any]:
        records = list(self._records.values()) if self.config.enabled else []
        confirmed = [record for record in records if record.confirmed]
        fragmentations = self._probable_fragmentations(confirmed)
        fragment_sources = {item["from_track_id"] for item in fragmentations}
        fragment_targets = {item["to_track_id"] for item in fragmentations}
        return {
            "schema_version": 1,
            "video_id": self.video_id,
            "enabled": self.config.enabled,
            "configuration": {
                "short_track_max_frames": self.config.short_track_max_frames,
                "probable_fragmentation_max_gap_frames": (
                    self.config.probable_fragmentation_max_gap_frames
                ),
                "probable_fragmentation_max_distance_ratio": (
                    self.config.probable_fragmentation_max_distance_ratio
                ),
                "max_fragmentation_candidates": self.config.max_fragmentation_candidates,
            },
            "summary": self._summary_payload(records, confirmed, fragmentations),
            "tracks": [
                self._track_payload(
                    record,
                    probable_fragment_source=record.track_id in fragment_sources,
                    probable_fragment_target=record.track_id in fragment_targets,
                )
                for record in sorted(records, key=lambda item: item.track_id)
            ],
            "probable_fragmentations": fragmentations,
            "notes": [
                "Track IDs are anonymous tracker trajectories, not unique physical people.",
                "Probable fragmentation uses temporal and bounding-box continuity only; it is "
                "not a verified identity switch or biometric match.",
                "identity_switches is null because no tracking ground truth was supplied.",
            ],
        }

    def _track_payload(
        self,
        record: _TrackRecord,
        *,
        probable_fragment_source: bool,
        probable_fragment_target: bool,
    ) -> dict[str, Any]:
        return {
            "track_id": record.track_id,
            "state": record.final_state,
            "confirmed": record.confirmed,
            "first_seen_frame": record.first_seen_frame,
            "first_observed_frame": record.first_observed_frame,
            "confirmed_at_frame": record.confirmed_at_frame,
            "last_seen_frame": record.last_seen_frame,
            "expired_at_frame": record.expired_at_frame,
            "duration_frames": record.duration_frames,
            "duration_seconds": _frames_to_seconds(float(record.duration_frames), self.source_fps),
            "observed_frames": record.observed_frames,
            "confirmed_observed_frames": record.confirmed_observed_frames,
            "first_bbox": list(record.first_bbox),
            "last_bbox": list(record.last_bbox),
            "short_confirmed_track": (
                record.confirmed and record.duration_frames <= self.config.short_track_max_frames
            ),
            "probable_fragment_source": probable_fragment_source,
            "probable_fragment_target": probable_fragment_target,
        }

    def _probable_fragmentations(
        self,
        records: list[_TrackRecord],
    ) -> list[dict[str, Any]]:
        if self.config.max_fragmentation_candidates == 0:
            return []
        diagonal = math.hypot(self.frame_width, self.frame_height)
        records_by_last_seen: dict[int, list[_TrackRecord]] = {}
        for record in records:
            records_by_last_seen.setdefault(record.last_seen_frame, []).append(record)
        for bucket in records_by_last_seen.values():
            bucket.sort(key=lambda item: item.track_id)
        last_seen_frames = sorted(records_by_last_seen)

        ordered_targets = sorted(
            records,
            key=lambda item: (item.first_observed_frame, item.track_id),
        )
        used_sources: set[int] = set()
        selected: list[dict[str, Any]] = []
        # For each target, scan only source buckets in its configured temporal window,
        # from shortest gap to longest. No pairwise candidate list is retained, and the
        # configured result cap bounds selected-candidate memory and permits early exit.
        for following in ordered_targets:
            earliest_previous = (
                following.first_observed_frame
                - self.config.probable_fragmentation_max_gap_frames
                - 1
            )
            latest_previous = following.first_observed_frame - 1
            first_bucket = bisect_left(last_seen_frames, earliest_previous)
            final_bucket = bisect_right(last_seen_frames, latest_previous)
            for bucket_index in range(final_bucket - 1, first_bucket - 1, -1):
                previous_last_seen = last_seen_frames[bucket_index]
                best_match: tuple[float, int, _TrackRecord] | None = None
                for previous in records_by_last_seen.get(previous_last_seen, ()):
                    if previous.track_id == following.track_id or previous.track_id in used_sources:
                        continue
                    distance_ratio = (
                        _center_distance(previous.last_bbox, following.first_bbox) / diagonal
                    )
                    if distance_ratio > self.config.probable_fragmentation_max_distance_ratio:
                        continue
                    match = (distance_ratio, previous.track_id, previous)
                    if best_match is None or match[:2] < best_match[:2]:
                        best_match = match

                if best_match is None:
                    continue
                ratio, source_id, previous = best_match
                gap_frames = following.first_observed_frame - previous.last_seen_frame - 1
                used_sources.add(source_id)
                selected.append(
                    {
                        "from_track_id": source_id,
                        "to_track_id": following.track_id,
                        "from_last_seen_frame": previous.last_seen_frame,
                        "to_first_seen_frame": following.first_observed_frame,
                        "gap_frames": gap_frames,
                        "center_distance_ratio": round(ratio, 6),
                        "heuristic": "temporal_spatial_continuity",
                    }
                )
                if len(selected) >= self.config.max_fragmentation_candidates:
                    return _sort_fragmentations(selected)
                break
        return _sort_fragmentations(selected)


def _bbox_tuple(bbox: list[int]) -> tuple[int, int, int, int]:
    if len(bbox) != 4:
        raise ValueError("track bounding boxes must contain four coordinates")
    return tuple(int(value) for value in bbox)  # type: ignore[return-value]


def _center_distance(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> float:
    first_x = (first[0] + first[2]) / 2.0
    first_y = (first[1] + first[3]) / 2.0
    second_x = (second[0] + second[2]) / 2.0
    second_y = (second[1] + second[3]) / 2.0
    return math.hypot(second_x - first_x, second_y - first_y)


def _sort_fragmentations(fragmentations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        fragmentations,
        key=lambda item: (
            item["from_last_seen_frame"],
            item["to_first_seen_frame"],
            item["from_track_id"],
            item["to_track_id"],
        ),
    )


def _mean(values: list[int]) -> float:
    return round(float(statistics.fmean(values)), 6) if values else 0.0


def _median(values: list[int]) -> float:
    return round(float(statistics.median(values)), 6) if values else 0.0


def _frames_to_seconds(frames: float, fps: float) -> float:
    return round(frames / fps, 6) if fps > 0 else 0.0
