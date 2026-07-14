from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.ppe.profile import PPEStatus, WorkerProfile, default_ppe_profile


def test_worker_profile_schema_defaults_to_unknown_ppe() -> None:
    profile = WorkerProfile(
        track_id=7,
        first_seen_frame=15,
        last_seen_frame=240,
        person_bbox=[220, 95, 410, 620],
        ppe_profile=default_ppe_profile(),
    )

    assert profile.ppe_profile["helmet"].status == PPEStatus.UNKNOWN
    assert set(profile.ppe_profile) == {"helmet", "vest", "gloves", "boots", "goggles"}


def test_worker_profile_rejects_invalid_ppe_status() -> None:
    with pytest.raises(ValidationError):
        WorkerProfile(
            track_id=7,
            first_seen_frame=15,
            last_seen_frame=240,
            person_bbox=[220, 95, 410, 620],
            ppe_profile={"helmet": {"status": "unsafe", "confidence": 0.2, "last_seen_frame": 20}},
        )
