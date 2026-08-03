from __future__ import annotations

import pytest

from src.detection.base import Detection
from src.rules.engine import RuleEngine
from src.rules.proximity import ProximityRuleEvaluator
from src.rules.zones import ZoneDefinition, ZoneRuleEvaluator
from src.tracking.base import Track


def _track(track_id: int, bbox: list[int]) -> Track:
    return Track(
        track_id=track_id,
        bbox=bbox,
        confidence=0.9,
        first_seen_frame=0,
        last_seen_frame=0,
    )


def _zone(**overrides: object) -> ZoneDefinition:
    values: dict[str, object] = {
        "name": "loading",
        "zone_type": "restricted",
        "polygon": ((0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)),
        "dwell_threshold_frames": 0,
        "congestion_threshold": 0,
    }
    values.update(overrides)
    return ZoneDefinition(**values)  # type: ignore[arg-type]


def test_zone_occupancy_survives_gap_then_resolves_and_reopens() -> None:
    evaluator = ZoneRuleEvaluator([_zone(dwell_threshold_frames=2)])
    inside = _track(7, [20, 10, 40, 50])
    outside = _track(7, [120, 10, 140, 50])

    entered = evaluator.evaluate([inside], frame_index=0)
    gap = evaluator.evaluate([], frame_index=1)
    returned = evaluator.evaluate([inside], frame_index=2)
    exited = evaluator.evaluate([outside], frame_index=3)
    reentered = evaluator.evaluate([inside], frame_index=4)
    expired = evaluator.evaluate([], frame_index=5, expired_tracks=[inside])

    assert [event["event_type"] for event in entered] == ["restricted_zone_entry"]
    assert gap == []
    assert [event["event_type"] for event in returned] == ["zone_dwell_time"]
    assert [event["event_type"] for event in exited] == ["restricted_zone_exit"]
    assert exited[0]["metadata"]["resolution_reason"] == "visible_exit"
    assert [event["event_type"] for event in reentered] == ["restricted_zone_entry"]
    assert [event["event_type"] for event in expired] == ["restricted_zone_exit"]
    assert expired[0]["metadata"]["resolution_reason"] == "track_expired"


def test_congestion_emits_one_start_and_one_resolution_per_episode() -> None:
    evaluator = ZoneRuleEvaluator([_zone(zone_type="caution", congestion_threshold=2)])
    first = _track(1, [10, 10, 20, 50])
    second = _track(2, [30, 10, 40, 50])

    started = evaluator.evaluate([first, second], frame_index=0)
    sustained = evaluator.evaluate([first, second], frame_index=1)
    resolved = evaluator.evaluate([first], frame_index=2)
    reopened = evaluator.evaluate([first, second], frame_index=3)

    assert [event["event_type"] for event in started] == ["zone_congestion"]
    assert sustained == []
    assert [event["event_type"] for event in resolved] == ["zone_congestion_resolved"]
    assert resolved[0]["metadata"]["transition"] == "resolved"
    assert [event["event_type"] for event in reopened] == ["zone_congestion"]


def test_proximity_survives_worker_gap_and_resolves_on_expiry() -> None:
    proximity = ProximityRuleEvaluator(distance_threshold_px=15, cooldown_frames=10)
    engine = RuleEngine(ZoneRuleEvaluator(), proximity)
    worker = _track(3, [0, 0, 20, 40])
    vehicle = Detection("forklift", 0.8, [30, 0, 80, 50])

    started = engine.evaluate([worker], [vehicle], 0)
    sustained = engine.evaluate([worker], [vehicle], 1)
    gap = engine.evaluate([], [vehicle], 2)
    resolved = engine.evaluate([], [], 3, expired_tracks=[worker])

    assert [event["event_type"] for event in started] == ["unsafe_worker_vehicle_proximity"]
    assert sustained == []
    assert gap == []
    assert [event["event_type"] for event in resolved] == [
        "unsafe_worker_vehicle_proximity_resolved"
    ]
    assert resolved[0]["metadata"]["resolution_reason"] == "track_expired"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"dwell_threshold_frames": -1}, "dwell_threshold_frames"),
        ({"congestion_threshold": -1}, "congestion_threshold"),
        ({"congestion_cooldown_frames": 0}, "congestion_cooldown_frames"),
    ],
)
def test_zone_definition_rejects_invalid_thresholds(kwargs: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _zone(**kwargs)


def test_proximity_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="distance_threshold_px"):
        ProximityRuleEvaluator(distance_threshold_px=-1)
    with pytest.raises(ValueError, match="cooldown_frames"):
        ProximityRuleEvaluator(cooldown_frames=0)
