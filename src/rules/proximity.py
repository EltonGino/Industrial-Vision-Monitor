from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from src.detection.base import Detection
from src.tracking.base import Track

VEHICLE_CLASSES = {"vehicle", "forklift", "truck", "car", "bus"}


@dataclass(slots=True)
class _ActiveProximity:
    started_frame: int
    last_frame: int
    track: Track
    vehicle: Detection
    minimum_distance_px: float


class ProximityRuleEvaluator:
    """Emit explicit worker/vehicle proximity start and resolution transitions.

    Vehicles are not assigned persistent tracker identities in the current pipeline. The
    most specific truthful condition key is therefore worker track plus vehicle class.
    ``cooldown_frames`` remains accepted for CLI/configuration compatibility but is no
    longer used to repeat an event while one condition remains active.
    """

    def __init__(self, distance_threshold_px: float = 120.0, cooldown_frames: int = 60) -> None:
        if distance_threshold_px < 0:
            raise ValueError("distance_threshold_px must be non-negative")
        if cooldown_frames < 1:
            raise ValueError("cooldown_frames must be at least 1")
        self.distance_threshold_px = float(distance_threshold_px)
        self.cooldown_frames = int(cooldown_frames)
        self._active: dict[tuple[int, str], _ActiveProximity] = {}

    def evaluate(
        self,
        tracks: list[Track],
        detections: list[Detection],
        frame_index: int,
        *,
        expired_tracks: Iterable[Track] = (),
        expired_track_ids: Iterable[int] = (),
    ) -> list[dict[str, object]]:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        vehicles = [item for item in detections if item.class_name in VEHICLE_CLASSES]
        events: list[dict[str, object]] = []
        visible_ids = {track.track_id for track in tracks}
        expired_by_id = {track.track_id: track for track in expired_tracks}
        expired_ids = {*expired_track_ids, *expired_by_id}
        closest_by_key: dict[tuple[int, str], tuple[Track, Detection, float]] = {}

        for track in tracks:
            for vehicle in vehicles:
                distance = bbox_distance(track.bbox, vehicle.bbox)
                key = (track.track_id, vehicle.class_name)
                previous = closest_by_key.get(key)
                if previous is None or distance < previous[2]:
                    closest_by_key[key] = (track, vehicle, distance)

        observed_active_keys: set[tuple[int, str]] = set()
        for key, (track, vehicle, distance) in sorted(closest_by_key.items()):
            if distance > self.distance_threshold_px:
                continue
            observed_active_keys.add(key)
            active = self._active.get(key)
            if active is None:
                active = _ActiveProximity(
                    started_frame=frame_index,
                    last_frame=frame_index,
                    track=track,
                    vehicle=vehicle,
                    minimum_distance_px=distance,
                )
                self._active[key] = active
                events.append(
                    _proximity_event(
                        "unsafe_worker_vehicle_proximity",
                        track,
                        vehicle,
                        frame_index,
                        transition="started",
                        started_frame=frame_index,
                        distance=distance,
                        minimum_distance=distance,
                        threshold=self.distance_threshold_px,
                    )
                )
                continue
            active.last_frame = frame_index
            active.track = track
            active.vehicle = vehicle
            active.minimum_distance_px = min(active.minimum_distance_px, distance)

        for key, active in list(self._active.items()):
            if key in observed_active_keys:
                continue
            track_id, vehicle_class = key
            if track_id not in visible_ids and track_id not in expired_ids:
                # The worker track is temporarily unobservable. Retain the active
                # condition until it becomes measurable again or explicitly expires.
                continue
            closest = closest_by_key.get(key)
            reason = "track_expired" if track_id in expired_ids else "condition_not_observed"
            if closest is not None:
                track, vehicle, distance = closest
                reason = "safe_distance"
            else:
                track = expired_by_id.get(track_id, active.track)
                vehicle = active.vehicle
                distance = bbox_distance(track.bbox, vehicle.bbox)
                if vehicle_class not in {item.class_name for item in vehicles}:
                    reason = "vehicle_not_observed" if reason != "track_expired" else reason
            events.append(
                _proximity_event(
                    "unsafe_worker_vehicle_proximity_resolved",
                    track,
                    vehicle,
                    frame_index,
                    transition="resolved",
                    started_frame=active.started_frame,
                    distance=distance,
                    minimum_distance=active.minimum_distance_px,
                    threshold=self.distance_threshold_px,
                    resolution_reason=reason,
                )
            )
            self._active.pop(key, None)
        return events


def _proximity_event(
    event_type: str,
    track: Track,
    vehicle: Detection,
    frame_index: int,
    *,
    transition: str,
    started_frame: int,
    distance: float,
    minimum_distance: float,
    threshold: float,
    resolution_reason: str | None = None,
) -> dict[str, object]:
    metadata: dict[str, object] = {
        "rule_name": "worker_vehicle_bbox_distance",
        "vehicle_class": vehicle.class_name,
        "vehicle_bbox": list(vehicle.bbox),
        "distance_px": round(distance, 2),
        "minimum_distance_px": round(minimum_distance, 2),
        "threshold_px": round(threshold, 2),
        "transition": transition,
        "started_frame": started_frame,
        "duration_frames": max(0, frame_index - started_frame),
    }
    if resolution_reason is not None:
        metadata["resolution_reason"] = resolution_reason
    return {
        "event_type": event_type,
        "severity": "critical",
        "track_id": track.track_id,
        "confidence": min(track.confidence, vehicle.confidence),
        "person_bbox": list(track.bbox),
        "metadata": metadata,
    }


def bbox_distance(first: list[int], second: list[int]) -> float:
    """Shortest Euclidean distance between two axis-aligned boxes (zero when overlapping)."""

    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    dx = max(bx1 - ax2, ax1 - bx2, 0)
    dy = max(by1 - ay2, ay1 - by2, 0)
    return math.hypot(dx, dy)
