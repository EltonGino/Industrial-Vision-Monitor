from __future__ import annotations

from collections.abc import Iterable

from src.detection.base import Detection
from src.ppe.rules import severity_for_event
from src.rules.proximity import ProximityRuleEvaluator
from src.rules.zones import ZoneRuleEvaluator
from src.tracking.base import Track


class RuleEngine:
    """Coordinate stateful industrial safety rule evaluators."""

    def __init__(
        self,
        zone_evaluator: ZoneRuleEvaluator | None = None,
        proximity_evaluator: ProximityRuleEvaluator | None = None,
    ) -> None:
        self.zone_evaluator = zone_evaluator or ZoneRuleEvaluator()
        self.proximity_evaluator = proximity_evaluator or ProximityRuleEvaluator()

    def severity(self, event_type: str) -> str:
        return severity_for_event(event_type)

    def evaluate(
        self,
        tracks: list[Track],
        detections: list[Detection],
        frame_index: int,
        *,
        expired_tracks: Iterable[Track] = (),
        expired_track_ids: Iterable[int] = (),
    ) -> list[dict[str, object]]:
        expired = tuple(expired_tracks)
        expired_ids = tuple(expired_track_ids)
        return [
            *self.zone_evaluator.evaluate(
                tracks,
                frame_index,
                expired_tracks=expired,
                expired_track_ids=expired_ids,
            ),
            *self.proximity_evaluator.evaluate(
                tracks,
                detections,
                frame_index,
                expired_tracks=expired,
                expired_track_ids=expired_ids,
            ),
        ]
