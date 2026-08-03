from __future__ import annotations

from src.detection.base import Detection
from src.rules.proximity import ProximityRuleEvaluator, bbox_distance
from src.rules.zones import ZoneDefinition, ZoneRuleEvaluator, point_in_polygon
from src.tracking.base import Track


def _track(track_id: int = 1, bbox: list[int] | None = None) -> Track:
    return Track(
        track_id=track_id,
        bbox=bbox or [20, 10, 40, 50],
        confidence=0.9,
        first_seen_frame=0,
        last_seen_frame=0,
    )


def test_point_in_polygon_includes_boundary() -> None:
    polygon = ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0))

    assert point_in_polygon((50.0, 50.0), polygon)
    assert point_in_polygon((0.0, 50.0), polygon)
    assert not point_in_polygon((101.0, 50.0), polygon)


def test_zone_evaluator_emits_entry_dwell_and_congestion_once() -> None:
    zone = ZoneDefinition(
        name="restricted",
        zone_type="restricted",
        polygon=((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)),
        dwell_threshold_frames=2,
        congestion_threshold=2,
        congestion_cooldown_frames=30,
    )
    evaluator = ZoneRuleEvaluator([zone])
    workers = [_track(1), _track(2, [50, 10, 70, 50])]

    first = evaluator.evaluate(workers, frame_index=0)
    second = evaluator.evaluate(workers, frame_index=1)
    third = evaluator.evaluate(workers, frame_index=2)

    assert [item["event_type"] for item in first].count("restricted_zone_entry") == 2
    assert [item["event_type"] for item in first].count("zone_congestion") == 1
    assert [item["event_type"] for item in second].count("zone_dwell_time") == 2
    assert third == []


def test_bbox_distance_and_proximity_lifecycle() -> None:
    worker = _track(bbox=[0, 0, 20, 40])
    vehicle = Detection("forklift", 0.8, [30, 0, 80, 50])
    evaluator = ProximityRuleEvaluator(distance_threshold_px=15, cooldown_frames=10)

    assert bbox_distance(worker.bbox, vehicle.bbox) == 10
    assert len(evaluator.evaluate([worker], [vehicle], frame_index=0)) == 1
    assert evaluator.evaluate([worker], [vehicle], frame_index=1) == []
    assert evaluator.evaluate([worker], [vehicle], frame_index=10) == []

    far_vehicle = Detection("forklift", 0.8, [100, 0, 140, 50])
    resolved = evaluator.evaluate([worker], [far_vehicle], frame_index=11)
    assert [event["event_type"] for event in resolved] == [
        "unsafe_worker_vehicle_proximity_resolved"
    ]
    assert resolved[0]["metadata"]["transition"] == "resolved"

    reopened = evaluator.evaluate([worker], [vehicle], frame_index=12)
    assert [event["event_type"] for event in reopened] == ["unsafe_worker_vehicle_proximity"]
