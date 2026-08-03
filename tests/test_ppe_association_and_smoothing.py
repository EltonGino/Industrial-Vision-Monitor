from __future__ import annotations

import pytest

from src.detection.base import Detection
from src.ppe.association import PPEAssociation, PPEAssociator
from src.ppe.profile import PPE_ITEMS, PPEObservationReason, PPEState, PPEStatus
from src.ppe.smoothing import TemporalSmoother
from src.tracking.base import Track


def _track(track_id: int, bbox: list[int], frame: int = 0) -> Track:
    return Track(
        track_id=track_id,
        bbox=bbox,
        confidence=0.9,
        first_seen_frame=0,
        last_seen_frame=frame,
    )


def _observations(status: PPEStatus, confidence: float = 0.8) -> dict[str, PPEAssociation]:
    return {
        item: PPEAssociation(item=item, state=PPEState(status=status, confidence=confidence))
        for item in PPE_ITEMS
    }


def test_association_does_not_reuse_one_detection_for_two_workers() -> None:
    tracks = [_track(1, [0, 0, 100, 300]), _track(2, [20, 0, 120, 300])]
    helmet = Detection("helmet", 0.9, [35, 5, 75, 60])
    associator = PPEAssociator(overlap_threshold=0.2)

    result = associator.associate_all(tracks, [helmet], frame_size=(200, 400))

    present_count = sum(
        result[track.track_id]["helmet"].state.status == PPEStatus.PRESENT for track in tracks
    )
    assert present_count == 1


def test_association_applies_confidence_and_explicit_negative_evidence() -> None:
    track = _track(1, [20, 20, 120, 320])
    detections = [
        Detection("helmet", 0.2, [40, 25, 100, 80]),
        Detection("no_helmet", 0.85, [40, 25, 100, 80]),
    ]
    associator = PPEAssociator(detection_confidence=0.5, overlap_threshold=0.2)

    helmet = associator.associate(track, detections, frame_size=(200, 400))["helmet"]

    assert helmet.state.status == PPEStatus.MISSING
    assert helmet.state.confidence == 0.85
    assert helmet.evidence == "negative"


def test_association_returns_unknown_and_both_detections_for_conflicting_evidence() -> None:
    track = _track(1, [20, 20, 120, 320], frame=7)
    gloves = Detection("gloves", 0.78, [25, 100, 70, 175])
    no_gloves = Detection("no_gloves", 0.83, [70, 105, 115, 180])
    associator = PPEAssociator(
        absence_inference_items=(),
        overlap_threshold=0.2,
    )

    association = associator.associate(
        track,
        [gloves, no_gloves],
        frame_size=(400, 400),
    )["gloves"]

    assert association.state.status == PPEStatus.UNKNOWN
    assert association.state.confidence == 0.0
    assert association.state.last_seen_frame == 7
    assert association.evidence == "conflict"
    assert association.matched_detection is None
    assert association.supporting_detections == (gloves, no_gloves)
    assert len(association.supporting_overlap_scores) == 2


def test_explicit_negative_requires_visible_region_and_adequate_person_height() -> None:
    small_track = _track(1, [20, 20, 120, 90])
    clipped_head_track = _track(2, [150, 0, 250, 300])
    detections = [
        Detection("no_gloves", 0.9, [30, 45, 90, 75]),
        Detection("no_helmet", 0.9, [170, 0, 230, 60]),
    ]
    associator = PPEAssociator(
        absence_inference_items=(),
        min_person_height_px=80,
        overlap_threshold=0.2,
    )

    result = associator.associate_all(
        [small_track, clipped_head_track],
        detections,
        frame_size=(400, 400),
    )

    assert result[small_track.track_id]["gloves"].state.status == PPEStatus.UNKNOWN
    assert result[clipped_head_track.track_id]["helmet"].state.status == PPEStatus.UNKNOWN


def test_worker_crop_boundary_negative_cannot_conflict_with_positive() -> None:
    track = _track(1, [20, 20, 120, 320])
    gloves = Detection("gloves", 0.78, [25, 100, 70, 175])
    boundary_no_gloves = Detection(
        "no_gloves",
        0.91,
        [70, 105, 115, 180],
        {
            "source_kind": "worker_crop",
            "crop_boundary_touches": ["right"],
        },
    )
    associator = PPEAssociator(
        absence_inference_items=(),
        overlap_threshold=0.2,
    )

    association = associator.associate(
        track,
        [gloves, boundary_no_gloves],
        frame_size=(400, 400),
    )["gloves"]

    assert association.state.status == PPEStatus.PRESENT
    assert association.evidence == "positive"
    assert association.matched_detection is gloves
    assert association.supporting_detections == (gloves,)


def test_explicit_negative_remains_globally_one_to_one() -> None:
    tracks = [_track(1, [20, 20, 120, 320]), _track(2, [40, 20, 140, 320])]
    no_vest = Detection("no_vest", 0.9, [55, 100, 105, 200])
    associator = PPEAssociator(
        absence_inference_items=(),
        overlap_threshold=0.2,
    )

    result = associator.associate_all(tracks, [no_vest], frame_size=(400, 400))

    missing_count = sum(
        result[track.track_id]["vest"].state.status == PPEStatus.MISSING for track in tracks
    )
    assert missing_count == 1


def test_required_item_without_validated_absence_inference_stays_unknown() -> None:
    track = _track(1, [20, 20, 120, 320])
    associator = PPEAssociator(
        required_items=("helmet", "vest"),
        absence_inference_items=(),
    )

    result = associator.associate(track, [], frame_size=(400, 400))

    assert result["helmet"].state.status == PPEStatus.UNKNOWN
    assert result["vest"].state.status == PPEStatus.UNKNOWN
    assert result["helmet"].evidence == "none"
    assert result["helmet"].observation_reason == PPEObservationReason.NO_MODEL_EVIDENCE
    assert result["helmet"].is_evaluable is False


def test_absence_inference_rejects_frame_clipped_person_box() -> None:
    track = _track(1, [20, 0, 120, 300])
    associator = PPEAssociator(absence_inference_items=("helmet", "vest"))

    result = associator.associate(track, [], frame_size=(400, 400))

    assert result["helmet"].state.status == PPEStatus.UNKNOWN
    assert result["vest"].state.status == PPEStatus.UNKNOWN


def test_smoothing_resets_visibility_and_missing_streak_across_frame_gap() -> None:
    smoother = TemporalSmoother(min_frames_visible=2, missing_frames_threshold=2)
    missing = _observations(PPEStatus.MISSING)

    _, first_alerts = smoother.update(_track(1, [0, 0, 100, 300], 0), missing, 0)
    profile, gap_alerts = smoother.update(_track(1, [0, 0, 100, 300], 10), missing, 10)
    profile, final_alerts = smoother.update(_track(1, [0, 0, 100, 300], 11), missing, 11)

    assert first_alerts == []
    assert gap_alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.MISSING
    assert final_alerts[0].start_frame == 10
    assert profile.frame_history == [0, 10, 11]
    assert len(profile.path_history) == 3


def test_smoothing_confirms_nonconsecutive_missing_evidence_inside_window() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=3,
        missing_window_frames=5,
        present_hold_frames=0,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index, status in enumerate(
        (
            PPEStatus.MISSING,
            PPEStatus.UNKNOWN,
            PPEStatus.MISSING,
            PPEStatus.UNKNOWN,
        )
    ):
        track.last_seen_frame = frame_index
        profile, alerts = smoother.update(track, _observations(status), frame_index)
        assert profile.ppe_profile["helmet"].status == PPEStatus.UNKNOWN
        assert alerts == []

    track.last_seen_frame = 4
    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 4)

    assert profile.ppe_profile["helmet"].status == PPEStatus.MISSING
    assert alerts[0].start_frame == 0
    assert alerts[0].end_frame == 4


def test_smoothing_equal_missing_window_preserves_consecutive_requirement() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=3,
        missing_window_frames=3,
        present_hold_frames=0,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index, status in enumerate(
        (
            PPEStatus.MISSING,
            PPEStatus.UNKNOWN,
            PPEStatus.MISSING,
            PPEStatus.UNKNOWN,
            PPEStatus.MISSING,
        )
    ):
        track.last_seen_frame = frame_index
        profile, alerts = smoother.update(track, _observations(status), frame_index)

    assert profile.ppe_profile["helmet"].status == PPEStatus.UNKNOWN
    assert alerts == []


def test_smoothing_reuses_pre_conflict_negatives_on_later_negative() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=3,
        missing_window_frames=5,
        present_hold_frames=0,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index in (0, 1):
        track.last_seen_frame = frame_index
        smoother.update(track, _observations(PPEStatus.MISSING), frame_index)

    conflict = _observations(PPEStatus.UNKNOWN)
    conflict["helmet"] = PPEAssociation(
        item="helmet",
        state=PPEState(status=PPEStatus.UNKNOWN, confidence=0.0),
        evidence="conflict",
    )
    track.last_seen_frame = 2
    profile, alerts = smoother.update(track, conflict, 2)
    assert profile.ppe_profile["helmet"].status == PPEStatus.UNKNOWN
    assert alerts == []

    track.last_seen_frame = 3
    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 3)

    assert profile.ppe_profile["helmet"].status == PPEStatus.MISSING
    assert alerts[0].start_frame == 0
    assert alerts[0].end_frame == 3


def test_smoothing_rejects_missing_window_shorter_than_threshold() -> None:
    with pytest.raises(ValueError, match="missing_window_frames"):
        TemporalSmoother(
            missing_frames_threshold=4,
            missing_window_frames=3,
        )


def test_smoothing_holds_recent_present_through_one_missing_frame() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=3,
        missing_frames_threshold=3,
        present_hold_frames=2,
    )
    track = _track(1, [0, 0, 100, 300])

    profile, _ = smoother.update(track, _observations(PPEStatus.PRESENT), 0)
    track.last_seen_frame = 1
    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 1)

    assert alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.PRESENT


def test_smoothing_conflict_is_unknown_without_erasing_present_conclusion() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=3,
        missing_frames_threshold=3,
        present_hold_frames=3,
    )
    track = _track(1, [0, 0, 100, 300])

    profile, _ = smoother.update(track, _observations(PPEStatus.PRESENT), 0)
    assert profile.ppe_profile["gloves"].status == PPEStatus.PRESENT

    conflict = _observations(PPEStatus.UNKNOWN)
    conflict["gloves"] = PPEAssociation(
        item="gloves",
        state=PPEState(status=PPEStatus.UNKNOWN, confidence=0.0),
        evidence="conflict",
    )
    track.last_seen_frame = 1
    profile, alerts = smoother.update(track, conflict, 1)

    assert alerts == []
    state = profile.ppe_profile["gloves"]
    assert state.status == PPEStatus.PRESENT
    assert state.current_observation is not None
    assert state.current_observation.status == PPEStatus.UNKNOWN
    assert state.current_observation.reason == PPEObservationReason.CONFLICTING_EVIDENCE


def test_smoothing_blocks_present_switch_and_preserves_confirmed_missing() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=2,
        missing_window_frames=2,
        present_frames_threshold=2,
        present_window_frames=2,
        present_hold_frames=0,
        polarity_switch_window_frames=5,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index in (0, 1):
        track.last_seen_frame = frame_index
        profile, _ = smoother.update(
            track,
            _observations(PPEStatus.MISSING),
            frame_index,
        )
    assert profile.ppe_profile["helmet"].status == PPEStatus.MISSING

    track.last_seen_frame = 2
    smoother.update(track, _observations(PPEStatus.PRESENT), 2)
    track.last_seen_frame = 3
    profile, alerts = smoother.update(track, _observations(PPEStatus.PRESENT), 3)

    assert alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.MISSING
    assert profile.ppe_profile["helmet"].last_seen_frame == 1


def test_smoothing_blocks_missing_switch_and_preserves_confirmed_present() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=2,
        missing_window_frames=2,
        present_frames_threshold=2,
        present_window_frames=2,
        present_hold_frames=0,
        polarity_switch_window_frames=5,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index in (0, 1):
        track.last_seen_frame = frame_index
        profile, _ = smoother.update(
            track,
            _observations(PPEStatus.PRESENT),
            frame_index,
        )
    assert profile.ppe_profile["helmet"].status == PPEStatus.PRESENT

    track.last_seen_frame = 2
    smoother.update(track, _observations(PPEStatus.MISSING), 2)
    track.last_seen_frame = 3
    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 3)

    assert alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.PRESENT
    assert profile.ppe_profile["helmet"].last_seen_frame == 1


def test_smoothing_blocked_switch_without_confirmed_opposite_is_unknown() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=10,
        missing_frames_threshold=2,
        missing_window_frames=2,
        present_frames_threshold=2,
        present_window_frames=2,
        present_hold_frames=0,
        polarity_switch_window_frames=5,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index, status in enumerate(
        (
            PPEStatus.MISSING,
            PPEStatus.MISSING,
            PPEStatus.PRESENT,
            PPEStatus.PRESENT,
        )
    ):
        track.last_seen_frame = frame_index
        profile, alerts = smoother.update(track, _observations(status), frame_index)

    assert alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.UNKNOWN


def test_smoothing_allows_switch_after_opposite_evidence_ages_out() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=2,
        missing_window_frames=2,
        present_frames_threshold=2,
        present_window_frames=2,
        present_hold_frames=0,
        polarity_switch_window_frames=3,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index in (0, 1):
        track.last_seen_frame = frame_index
        smoother.update(track, _observations(PPEStatus.MISSING), frame_index)
    for frame_index in (2, 3):
        track.last_seen_frame = frame_index
        smoother.update(track, _observations(PPEStatus.UNKNOWN), frame_index)

    track.last_seen_frame = 4
    smoother.update(track, _observations(PPEStatus.PRESENT), 4)
    track.last_seen_frame = 5
    profile, alerts = smoother.update(track, _observations(PPEStatus.PRESENT), 5)

    assert alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.PRESENT
    assert profile.ppe_profile["helmet"].last_seen_frame == 5


def test_smoothing_missing_episode_latch_survives_unknown_and_conflict() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=1,
        missing_window_frames=1,
        alert_cooldown_frames=1,
        present_frames_threshold=1,
        present_window_frames=1,
        present_hold_frames=0,
        polarity_switch_window_frames=1,
    )
    track = _track(1, [0, 0, 100, 300])

    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 0)
    assert [alert.event_type for alert in alerts].count("missing_helmet") == 1

    track.last_seen_frame = 1
    smoother.update(track, _observations(PPEStatus.UNKNOWN), 1)

    conflict = _observations(PPEStatus.UNKNOWN)
    conflict["helmet"] = PPEAssociation(
        item="helmet",
        state=PPEState(status=PPEStatus.UNKNOWN, confidence=0.0),
        evidence="conflict",
    )
    track.last_seen_frame = 2
    smoother.update(track, conflict, 2)

    track.last_seen_frame = 3
    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 3)

    assert all(alert.event_type != "missing_helmet" for alert in alerts)
    assert sum(alert.event_type == "missing_helmet" for alert in profile.alerts) == 1


def test_smoothing_blocked_present_does_not_clear_missing_episode_latch() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=2,
        missing_window_frames=2,
        alert_cooldown_frames=1,
        present_frames_threshold=2,
        present_window_frames=2,
        present_hold_frames=0,
        polarity_switch_window_frames=5,
    )
    track = _track(1, [0, 0, 100, 300])

    for frame_index in (0, 1):
        track.last_seen_frame = frame_index
        profile, alerts = smoother.update(
            track,
            _observations(PPEStatus.MISSING),
            frame_index,
        )
    assert any(alert.event_type == "missing_helmet" for alert in alerts)

    for frame_index in (2, 3):
        track.last_seen_frame = frame_index
        profile, _ = smoother.update(
            track,
            _observations(PPEStatus.PRESENT),
            frame_index,
        )
    assert profile.ppe_profile["helmet"].status == PPEStatus.MISSING

    for frame_index in range(4, 9):
        track.last_seen_frame = frame_index
        smoother.update(track, _observations(PPEStatus.UNKNOWN), frame_index)

    repeated_alerts = []
    for frame_index in (9, 10):
        track.last_seen_frame = frame_index
        profile, alerts = smoother.update(
            track,
            _observations(PPEStatus.MISSING),
            frame_index,
        )
        repeated_alerts.extend(alerts)

    assert all(alert.event_type != "missing_helmet" for alert in repeated_alerts)
    assert sum(alert.event_type == "missing_helmet" for alert in profile.alerts) == 1


def test_smoothing_confirmed_present_rearms_missing_alert_after_cooldown() -> None:
    smoother = TemporalSmoother(
        min_frames_visible=1,
        missing_frames_threshold=1,
        missing_window_frames=1,
        alert_cooldown_frames=5,
        present_frames_threshold=1,
        present_window_frames=1,
        present_hold_frames=0,
        polarity_switch_window_frames=1,
    )
    track = _track(1, [0, 0, 100, 300])

    _, initial_alerts = smoother.update(track, _observations(PPEStatus.MISSING), 0)
    assert any(alert.event_type == "missing_helmet" for alert in initial_alerts)

    track.last_seen_frame = 1
    profile, alerts = smoother.update(track, _observations(PPEStatus.PRESENT), 1)
    assert alerts == []
    assert profile.ppe_profile["helmet"].status == PPEStatus.PRESENT

    for frame_index in range(2, 5):
        track.last_seen_frame = frame_index
        _, alerts = smoother.update(
            track,
            _observations(PPEStatus.MISSING),
            frame_index,
        )
        assert all(alert.event_type != "missing_helmet" for alert in alerts)

    track.last_seen_frame = 5
    profile, alerts = smoother.update(track, _observations(PPEStatus.MISSING), 5)

    assert [alert.event_type for alert in alerts].count("missing_helmet") == 1
    assert sum(alert.event_type == "missing_helmet" for alert in profile.alerts) == 2


def test_smoothing_requires_repeated_positive_observations() -> None:
    smoother = TemporalSmoother(
        present_frames_threshold=3,
        present_window_frames=5,
    )
    track = _track(1, [0, 0, 100, 300])

    profile, _ = smoother.update(track, _observations(PPEStatus.PRESENT), 0)
    assert profile.ppe_profile["vest"].status == PPEStatus.UNKNOWN

    track.last_seen_frame = 1
    profile, _ = smoother.update(track, _observations(PPEStatus.UNKNOWN), 1)
    assert profile.ppe_profile["vest"].status == PPEStatus.UNKNOWN

    track.last_seen_frame = 2
    profile, _ = smoother.update(track, _observations(PPEStatus.PRESENT), 2)
    assert profile.ppe_profile["vest"].status == PPEStatus.UNKNOWN

    track.last_seen_frame = 3
    profile, _ = smoother.update(track, _observations(PPEStatus.PRESENT), 3)
    assert profile.ppe_profile["vest"].status == PPEStatus.PRESENT
