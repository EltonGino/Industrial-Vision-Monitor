from __future__ import annotations

from dataclasses import dataclass

from src.tracking.base import Track

Point = tuple[float, float]


@dataclass(frozen=True)
class ZoneDefinition:
    name: str
    zone_type: str
    polygon: tuple[Point, ...]
    dwell_threshold_frames: int = 0
    congestion_threshold: int = 0
    congestion_cooldown_frames: int = 120

    @classmethod
    def from_mapping(cls, payload: dict[str, object]) -> ZoneDefinition:
        raw_polygon = payload.get("polygon", [])
        if not isinstance(raw_polygon, list) or len(raw_polygon) < 3:
            raise ValueError(f"Zone {payload.get('name', '<unnamed>')} needs at least 3 points")
        polygon: list[Point] = []
        for raw_point in raw_polygon:
            if not isinstance(raw_point, list | tuple) or len(raw_point) != 2:
                raise ValueError("Zone polygon points must be [x, y] pairs")
            polygon.append((float(raw_point[0]), float(raw_point[1])))
        return cls(
            name=str(payload.get("name", "unnamed_zone")),
            zone_type=str(payload.get("type", "caution")),
            polygon=tuple(polygon),
            dwell_threshold_frames=max(0, int(payload.get("dwell_threshold_frames", 0))),
            congestion_threshold=max(0, int(payload.get("congestion_threshold", 0))),
            congestion_cooldown_frames=max(1, int(payload.get("congestion_cooldown_frames", 120))),
        )


class ZoneRuleEvaluator:
    """Stateful restricted-entry, dwell, and congestion evaluation."""

    def __init__(self, zones: list[ZoneDefinition] | None = None) -> None:
        self.zones = zones or []
        self._inside: dict[tuple[int, str], bool] = {}
        self._entered_at: dict[tuple[int, str], int] = {}
        self._dwell_alerted: set[tuple[int, str]] = set()
        self._congestion_cooldowns: dict[str, int] = {}

    @classmethod
    def from_config(cls, payload: dict[str, object]) -> ZoneRuleEvaluator:
        raw_zones = payload.get("zones", [])
        if not isinstance(raw_zones, list):
            raise ValueError("zones config must contain a list")
        zones = [ZoneDefinition.from_mapping(item) for item in raw_zones if isinstance(item, dict)]
        return cls(zones)

    def evaluate(self, tracks: list[Track], frame_index: int) -> list[dict[str, object]]:
        events: list[dict[str, object]] = []
        active_ids = {track.track_id for track in tracks}

        for key in list(self._inside):
            if key[0] not in active_ids:
                self._reset_worker_zone(key)

        for zone in self.zones:
            occupants: list[Track] = []
            for track in tracks:
                key = (track.track_id, zone.name)
                inside = point_in_polygon(bbox_bottom_center(track.bbox), zone.polygon)
                was_inside = self._inside.get(key, False)
                self._inside[key] = inside

                if not inside:
                    if was_inside:
                        self._reset_worker_zone(key)
                    continue

                occupants.append(track)
                if not was_inside:
                    self._entered_at[key] = frame_index
                    self._dwell_alerted.discard(key)
                    if zone.zone_type == "restricted":
                        events.append(
                            _zone_event(
                                "restricted_zone_entry",
                                "high",
                                zone,
                                track,
                                frame_index,
                            )
                        )

                entered_at = self._entered_at.setdefault(key, frame_index)
                dwell_frames = frame_index - entered_at + 1
                if (
                    zone.dwell_threshold_frames > 0
                    and dwell_frames >= zone.dwell_threshold_frames
                    and key not in self._dwell_alerted
                ):
                    self._dwell_alerted.add(key)
                    event = _zone_event("zone_dwell_time", "medium", zone, track, frame_index)
                    event["metadata"]["dwell_frames"] = dwell_frames  # type: ignore[index]
                    events.append(event)

            if zone.congestion_threshold > 0 and len(occupants) >= zone.congestion_threshold:
                if frame_index >= self._congestion_cooldowns.get(zone.name, -1):
                    self._congestion_cooldowns[zone.name] = (
                        frame_index + zone.congestion_cooldown_frames
                    )
                    events.append(
                        {
                            "event_type": "zone_congestion",
                            "severity": "medium",
                            "track_id": None,
                            "confidence": 1.0,
                            "person_bbox": None,
                            "metadata": {
                                "rule_name": "zone_congestion",
                                "zone_name": zone.name,
                                "zone_type": zone.zone_type,
                                "occupancy": len(occupants),
                                "threshold": zone.congestion_threshold,
                                "frame": frame_index,
                            },
                        }
                    )

        return events

    def _reset_worker_zone(self, key: tuple[int, str]) -> None:
        self._inside[key] = False
        self._entered_at.pop(key, None)
        self._dwell_alerted.discard(key)


def bbox_bottom_center(bbox: list[int]) -> Point:
    x1, _y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, float(y2))


def point_in_polygon(point: Point, polygon: tuple[Point, ...] | list[Point]) -> bool:
    """Return True for points inside or on the boundary of a polygon."""

    x, y = point
    inside = False
    count = len(polygon)
    if count < 3:
        return False

    for index in range(count):
        x1, y1 = polygon[index]
        x2, y2 = polygon[(index + 1) % count]
        if _point_on_segment(point, (x1, y1), (x2, y2)):
            return True
        crosses = (y1 > y) != (y2 > y)
        if crosses:
            intersection_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < intersection_x:
                inside = not inside
    return inside


def _point_on_segment(point: Point, start: Point, end: Point, epsilon: float = 1e-6) -> bool:
    px, py = point
    x1, y1 = start
    x2, y2 = end
    cross = (px - x1) * (y2 - y1) - (py - y1) * (x2 - x1)
    if abs(cross) > epsilon:
        return False
    return (
        min(x1, x2) - epsilon <= px <= max(x1, x2) + epsilon
        and min(y1, y2) - epsilon <= py <= max(y1, y2) + epsilon
    )


def _zone_event(
    event_type: str,
    severity: str,
    zone: ZoneDefinition,
    track: Track,
    frame_index: int,
) -> dict[str, object]:
    return {
        "event_type": event_type,
        "severity": severity,
        "track_id": track.track_id,
        "confidence": track.confidence,
        "person_bbox": list(track.bbox),
        "metadata": {
            "rule_name": event_type,
            "zone_name": zone.name,
            "zone_type": zone.zone_type,
            "frame": frame_index,
        },
    }
