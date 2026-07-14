from __future__ import annotations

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
    ) -> list[dict[str, object]]:
        return [
            *self.zone_evaluator.evaluate(tracks, frame_index),
            *self.proximity_evaluator.evaluate(tracks, detections, frame_index),
        ]
