from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.events.schemas import Event


def test_event_schema_accepts_missing_vest_event() -> None:
    event = Event(
        event_id="evt_000001",
        video_id="sample",
        frame=42,
        time_seconds=1.4,
        event_type="missing_vest",
        severity="high",
        track_id=12,
        confidence=0.87,
        person_bbox=[100, 80, 280, 520],
        ppe_item="vest",
        ppe_status="missing",
        metadata={"missing_frames": 18},
    )

    assert event.event_type == "missing_vest"
    assert event.ppe_status == "missing"


def test_event_schema_rejects_invalid_severity() -> None:
    with pytest.raises(ValidationError):
        Event(
            event_id="evt_000001",
            video_id="sample",
            frame=42,
            time_seconds=1.4,
            event_type="missing_vest",
            severity="urgent",
        )
