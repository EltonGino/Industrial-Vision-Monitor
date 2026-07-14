from __future__ import annotations

import math

from src.detection.base import Detection
from src.tracking.base import Track

VEHICLE_CLASSES = {"vehicle", "forklift", "truck", "car", "bus"}


class ProximityRuleEvaluator:
    """Emit cooldown-limited worker/vehicle proximity alerts."""

    def __init__(self, distance_threshold_px: float = 120.0, cooldown_frames: int = 60) -> None:
        self.distance_threshold_px = max(0.0, float(distance_threshold_px))
        self.cooldown_frames = max(1, int(cooldown_frames))
        self._cooldowns: dict[tuple[int, str], int] = {}

    def evaluate(
        self,
        tracks: list[Track],
        detections: list[Detection],
        frame_index: int,
    ) -> list[dict[str, object]]:
        vehicles = [item for item in detections if item.class_name in VEHICLE_CLASSES]
        events: list[dict[str, object]] = []

        for track in tracks:
            for vehicle in vehicles:
                distance = bbox_distance(track.bbox, vehicle.bbox)
                if distance > self.distance_threshold_px:
                    continue
                key = (track.track_id, vehicle.class_name)
                if frame_index < self._cooldowns.get(key, -1):
                    continue
                self._cooldowns[key] = frame_index + self.cooldown_frames
                events.append(
                    {
                        "event_type": "unsafe_worker_vehicle_proximity",
                        "severity": "critical",
                        "track_id": track.track_id,
                        "confidence": min(track.confidence, vehicle.confidence),
                        "person_bbox": list(track.bbox),
                        "metadata": {
                            "rule_name": "worker_vehicle_bbox_distance",
                            "vehicle_class": vehicle.class_name,
                            "vehicle_bbox": list(vehicle.bbox),
                            "distance_px": round(distance, 2),
                            "threshold_px": self.distance_threshold_px,
                        },
                    }
                )
        return events


def bbox_distance(first: list[int], second: list[int]) -> float:
    """Shortest Euclidean distance between two axis-aligned boxes (zero when overlapping)."""

    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    dx = max(bx1 - ax2, ax1 - bx2, 0)
    dy = max(by1 - ay2, ay1 - by2, 0)
    return math.hypot(dx, dy)
