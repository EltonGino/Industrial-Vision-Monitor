from __future__ import annotations

import copy

import pytest

from src.events.schemas import Event
from src.incidents import IncidentManager, IncidentState, build_incidents


def _event(
    event_id: str,
    frame: int,
    event_type: str,
    *,
    track_id: int | None = 1,
    severity: str = "high",
    confidence: float = 0.8,
    ppe_item: str | None = None,
    screenshot: bool = True,
    metadata: dict[str, object] | None = None,
) -> Event:
    return Event(
        event_id=event_id,
        video_id="video_test",
        frame=frame,
        time_seconds=frame / 10.0,
        event_type=event_type,
        severity=severity,
        track_id=track_id,
        confidence=confidence,
        ppe_item=ppe_item,
        screenshot_path=f"screenshots/{event_id}.jpg" if screenshot else None,
        metadata=metadata or {},
    )


def test_zone_events_group_resolve_and_reentry_starts_new_incident() -> None:
    events = [
        _event(
            "evt_1",
            10,
            "restricted_zone_entry",
            metadata={"zone_name": "loading", "transition": "started"},
        ),
        _event(
            "evt_2",
            12,
            "restricted_zone_entry",
            confidence=0.95,
            severity="critical",
            metadata={"zone_name": "loading", "transition": "updated"},
        ),
        _event(
            "evt_3",
            20,
            "restricted_zone_exit",
            metadata={
                "zone_name": "loading",
                "transition": "resolved",
                "resolution_reason": "visible_exit",
            },
        ),
        _event(
            "evt_4",
            21,
            "restricted_zone_entry",
            metadata={"zone_name": "loading", "transition": "started"},
        ),
    ]
    original = copy.deepcopy([event.model_dump(mode="json") for event in events])

    artifact = build_incidents(
        events,
        video_id="video_test",
        max_representative_screenshots=3,
        run_end_frame=25,
        run_end_time_seconds=2.5,
    )

    assert [incident.incident_id for incident in artifact.incidents] == [
        "inc_000001",
        "inc_000002",
    ]
    resolved, active = artifact.incidents
    assert resolved.incident_type == "restricted_zone_occupancy"
    assert resolved.state is IncidentState.RESOLVED
    assert resolved.event_count == 3
    assert resolved.duration_seconds == 1.0
    assert resolved.resolution_reason == "visible_exit"
    assert resolved.raw_event_ids == ["evt_1", "evt_2", "evt_3"]
    assert resolved.representative_screenshot_ids == ["evt_1", "evt_2", "evt_3"]
    assert active.state is IncidentState.ACTIVE
    assert active.end_frame is None
    assert active.duration_seconds == 0.4
    assert [event.model_dump(mode="json") for event in events] == original
    serialized = artifact.model_dump(mode="json")
    assert "incident_type" in serialized["incidents"][0]
    assert "type" not in serialized["incidents"][0]


def test_incidents_do_not_merge_different_workers_or_ppe_items() -> None:
    artifact = build_incidents(
        [
            _event("evt_1", 1, "missing_vest", track_id=1, ppe_item="vest"),
            _event("evt_2", 2, "missing_vest", track_id=2, ppe_item="vest"),
            _event("evt_3", 3, "missing_gloves", track_id=1, ppe_item="gloves"),
        ],
        video_id="video_test",
    )

    assert len(artifact.incidents) == 3
    assert {(item.track_id, item.ppe_item) for item in artifact.incidents} == {
        (1, "vest"),
        (2, "vest"),
        (1, "gloves"),
    }


def test_confirmed_missing_survives_track_expiry_resolves_and_reopens() -> None:
    manager = IncidentManager(video_id="video_test")
    manager.observe(
        _event(
            "evt_1",
            4,
            "missing_vest",
            ppe_item="vest",
            metadata={"transition": "confirmed_missing"},
        )
    )
    manager.observe(
        _event(
            "evt_stale",
            6,
            "ppe_conclusion_stale",
            ppe_item="vest",
            screenshot=False,
            metadata={"transition": "became_stale", "incident_type": "missing_ppe"},
        )
    )
    manager.track_expired(1, frame=8, time_seconds=0.8)
    active = manager.artifact(run_end_frame=10, run_end_time_seconds=1.0).incidents[0]

    assert active.state is IncidentState.ACTIVE
    assert active.raw_event_ids == ["evt_1", "evt_stale"]
    assert active.end_frame is None
    assert active.metadata["active_at_track_end"] is True

    manager.observe(
        _event(
            "evt_2",
            11,
            "missing_vest_resolved",
            ppe_item="vest",
            metadata={"transition": "resolved_present"},
        )
    )
    manager.observe(
        _event(
            "evt_3",
            12,
            "missing_vest",
            ppe_item="vest",
            metadata={"transition": "reopened_missing"},
        )
    )
    resolved, reopened = manager.artifact(run_end_frame=14, run_end_time_seconds=1.4).incidents

    assert resolved.state is IncidentState.RESOLVED
    assert resolved.end_frame == 11
    assert reopened.state is IncidentState.ACTIVE
    assert reopened.raw_event_ids == ["evt_3"]


def test_explicit_track_end_policy_can_close_without_erasing_missing_history() -> None:
    manager = IncidentManager(video_id="video_test")
    manager.observe(
        _event(
            "evt_1",
            4,
            "missing_vest",
            ppe_item="vest",
            metadata={"transition": "confirmed_missing"},
        )
    )

    manager.track_expired(
        1,
        frame=8,
        time_seconds=0.8,
        close_missing_ppe=True,
    )
    incident = manager.artifact().incidents[0]

    assert incident.state is IncidentState.CLOSED
    assert incident.raw_event_ids == ["evt_1"]
    assert incident.metadata["closure_reason"] == "configured_track_expiry"


def test_representative_screenshots_are_first_peak_latest_and_bounded() -> None:
    events = [
        _event(
            "evt_1",
            1,
            "unsafe_worker_vehicle_proximity",
            severity="high",
            confidence=0.7,
            metadata={"vehicle_class": "forklift", "transition": "started"},
        ),
        _event(
            "evt_2",
            2,
            "unsafe_worker_vehicle_proximity",
            severity="critical",
            confidence=0.99,
            metadata={"vehicle_class": "forklift", "transition": "updated"},
        ),
        _event(
            "evt_3",
            3,
            "unsafe_worker_vehicle_proximity",
            severity="critical",
            confidence=0.8,
            metadata={"vehicle_class": "forklift", "transition": "updated"},
        ),
        _event(
            "evt_4",
            4,
            "unsafe_worker_vehicle_proximity_resolved",
            metadata={"vehicle_class": "forklift", "transition": "resolved"},
        ),
    ]

    artifact = build_incidents(
        events,
        video_id="video_test",
        max_representative_screenshots=3,
    )

    assert artifact.incidents[0].representative_screenshot_ids == [
        "evt_1",
        "evt_2",
        "evt_4",
    ]


def test_merge_gap_closes_legacy_condition_without_resolution() -> None:
    artifact = build_incidents(
        [
            _event(
                "evt_1",
                0,
                "zone_congestion",
                track_id=None,
                metadata={"zone_name": "loading"},
            ),
            _event(
                "evt_2",
                20,
                "zone_congestion",
                track_id=None,
                metadata={"zone_name": "loading"},
            ),
        ],
        video_id="video_test",
        merge_gap_frames=5,
        merge_gap_seconds=0.1,
    )

    assert [item.state for item in artifact.incidents] == [
        IncidentState.CLOSED,
        IncidentState.ACTIVE,
    ]
    assert artifact.incidents[0].metadata["closure_reason"] == "merge_gap_exceeded"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"merge_gap_frames": -1}, "merge_gap_frames"),
        ({"merge_gap_seconds": -1.0}, "merge_gap_seconds"),
        ({"max_representative_screenshots": 0}, "max_representative_screenshots"),
    ],
)
def test_incident_manager_rejects_invalid_configuration(
    kwargs: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        IncidentManager(video_id="video_test", **kwargs)  # type: ignore[arg-type]
