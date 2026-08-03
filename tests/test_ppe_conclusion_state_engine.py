from __future__ import annotations

import pytest

from src.detection.mock_detector import mock_detections_for_frame
from src.ppe.association import PPEAssociation, PPEAssociator
from src.ppe.profile import (
    PPEIncidentState,
    PPEObservationReason,
    PPEState,
    PPEStatus,
    PPETransitionType,
)
from src.ppe.smoothing import TemporalSmoother
from src.tracking.base import Track
from src.utils.config import load_ppe_rules_config


def _track(frame: int = 0) -> Track:
    return Track(
        track_id=12,
        bbox=[20, 20, 120, 320],
        confidence=0.9,
        first_seen_frame=0,
        last_seen_frame=frame,
    )


def _vest(status: PPEStatus, confidence: float = 0.86) -> dict[str, PPEAssociation]:
    return {
        "vest": PPEAssociation(
            item="vest",
            state=PPEState(status=status, confidence=confidence),
        )
    }


def _unknown_vest() -> dict[str, PPEAssociation]:
    return {
        "vest": PPEAssociation(
            item="vest",
            state=PPEState(status=PPEStatus.UNKNOWN),
            observation_reason=PPEObservationReason.NO_MODEL_EVIDENCE,
            evaluable=False,
        )
    }


def _two_frame_engine(**overrides: object) -> TemporalSmoother:
    options: dict[str, object] = {
        "min_frames_visible": 1,
        "missing_frames_threshold": 2,
        "missing_window_frames": 2,
        "confirmation_min_evaluable_frames": 2,
        "confirmation_min_missing_frames": 2,
        "min_missing_ratio": 1.0,
        "present_frames_threshold": 1,
        "present_window_frames": 1,
        "resolution_min_evaluable_frames": 2,
        "resolution_min_present_frames": 2,
        "min_present_ratio": 1.0,
        "resolution_window_frames": 2,
        "polarity_switch_window_frames": 2,
        "alert_cooldown_frames": 1,
        "max_unknown_grace_seconds": None,
    }
    options.update(overrides)
    return TemporalSmoother(**options)


def test_detector_silence_is_unknown_even_when_old_absence_capability_is_configured() -> None:
    associator = PPEAssociator(
        required_items=("helmet", "vest"),
        absence_inference_items=("helmet", "vest"),
    )

    result = associator.associate(_track(), [], frame_size=(400, 400))

    assert result["vest"].state.status is PPEStatus.UNKNOWN
    assert result["vest"].is_evaluable is False
    assert result["vest"].observation_reason is PPEObservationReason.NO_MODEL_EVIDENCE


def test_confirmed_missing_survives_unknown_and_exposes_both_state_layers() -> None:
    smoother = _two_frame_engine(max_unknown_grace_frames=3, source_fps=10.0)
    track = _track()

    smoother.update_detailed(track, _vest(PPEStatus.MISSING), 0)
    track.last_seen_frame = 1
    confirmed = smoother.update_detailed(track, _vest(PPEStatus.MISSING), 1)
    track.last_seen_frame = 2
    hidden = smoother.update_detailed(track, _unknown_vest(), 2)

    assert any(
        transition.transition is PPETransitionType.CONFIRMED_MISSING and transition.item == "vest"
        for transition in confirmed.transitions
    )
    state = hidden.profile.ppe_profile["vest"]
    assert state.status is PPEStatus.MISSING
    assert state.last_seen_frame == 1
    assert state.current_observation is not None
    assert state.current_observation.status is PPEStatus.UNKNOWN
    assert state.current_observation.confidence is None
    assert state.current_observation.reason is PPEObservationReason.NO_MODEL_EVIDENCE
    assert state.current_observation.time_seconds == pytest.approx(0.2)
    assert state.track_conclusion is not None
    assert state.track_conclusion.status is PPEStatus.MISSING
    assert state.track_conclusion.stale is False
    assert state.track_conclusion.last_verified_time_seconds == pytest.approx(0.1)
    assert state.evidence is not None
    assert state.evidence.evaluable_frames == 2
    assert state.evidence.missing_frames == 2
    assert state.evidence.unknown_frames == 1
    assert state.evidence.missing_ratio == 1.0
    assert state.incident is not None
    assert state.incident.state is PPEIncidentState.ACTIVE


def test_prolonged_unknown_marks_conclusion_stale_without_erasing_violation() -> None:
    smoother = _two_frame_engine(max_unknown_grace_frames=2)
    track = _track()
    smoother.update(track, _vest(PPEStatus.MISSING), 0)
    track.last_seen_frame = 1
    smoother.update(track, _vest(PPEStatus.MISSING), 1)

    for frame in (2, 3):
        track.last_seen_frame = frame
        result = smoother.update_detailed(track, _unknown_vest(), frame)
        assert not any(
            transition.transition is PPETransitionType.BECAME_STALE
            for transition in result.transitions
        )
    track.last_seen_frame = 4
    stale = smoother.update_detailed(track, _unknown_vest(), 4)

    state = stale.profile.ppe_profile["vest"]
    assert state.status is PPEStatus.MISSING
    assert state.track_conclusion is not None
    assert state.track_conclusion.stale is True
    assert [
        transition.transition for transition in stale.transitions if transition.item == "vest"
    ] == [PPETransitionType.BECAME_STALE]


def test_sustained_present_resolves_and_explicit_missing_can_reopen() -> None:
    smoother = _two_frame_engine()
    track = _track()
    smoother.update(track, _vest(PPEStatus.MISSING), 0)
    track.last_seen_frame = 1
    smoother.update(track, _vest(PPEStatus.MISSING), 1)

    track.last_seen_frame = 2
    one_positive = smoother.update_detailed(track, _vest(PPEStatus.PRESENT), 2)
    assert one_positive.profile.ppe_profile["vest"].status is PPEStatus.MISSING

    track.last_seen_frame = 3
    resolved = smoother.update_detailed(track, _vest(PPEStatus.PRESENT), 3)
    resolved_state = resolved.profile.ppe_profile["vest"]
    assert resolved_state.status is PPEStatus.PRESENT
    assert resolved_state.track_conclusion is not None
    assert resolved_state.track_conclusion.resolved_after_missing is True
    assert resolved_state.incident is not None
    assert resolved_state.incident.state is PPEIncidentState.RESOLVED
    assert any(
        transition.transition is PPETransitionType.RESOLVED_PRESENT and transition.item == "vest"
        for transition in resolved.transitions
    )

    track.last_seen_frame = 4
    smoother.update(track, _vest(PPEStatus.MISSING), 4)
    track.last_seen_frame = 5
    reopened = smoother.update_detailed(track, _vest(PPEStatus.MISSING), 5)

    assert reopened.profile.ppe_profile["vest"].status is PPEStatus.MISSING
    assert any(
        transition.transition is PPETransitionType.REOPENED_MISSING and transition.item == "vest"
        for transition in reopened.transitions
    )


def test_track_finalization_preserves_active_conclusion_and_incident_history() -> None:
    smoother = _two_frame_engine(source_fps=10.0)
    track = _track()
    smoother.update(track, _vest(PPEStatus.MISSING), 0)
    track.last_seen_frame = 1
    smoother.update(track, _vest(PPEStatus.MISSING), 1)
    smoother.set_incident_reference(
        track.track_id,
        "vest",
        incident_id="inc_000012",
        state=PPEIncidentState.ACTIVE,
    )
    track.last_seen_frame = 2
    smoother.update(track, _unknown_vest(), 2)

    finalized = smoother.finalize_track(
        track.track_id,
        8,
        reason=PPEObservationReason.PROCESSING_COMPLETED,
    )

    assert finalized is not None
    state = finalized.profile.ppe_profile["vest"]
    assert state.status is PPEStatus.MISSING
    assert state.current_observation is not None
    assert state.current_observation.status is PPEStatus.UNKNOWN
    assert state.current_observation.reason is PPEObservationReason.NO_MODEL_EVIDENCE
    assert state.current_observation.frame == 2
    assert state.track_conclusion is not None
    assert state.track_conclusion.track_ended is True
    assert state.track_conclusion.end_reason is PPEObservationReason.PROCESSING_COMPLETED
    assert state.track_conclusion.stale is False
    assert state.track_conclusion.ever_confirmed_missing is True
    assert state.incident is not None
    assert state.incident.state is PPEIncidentState.ACTIVE
    assert state.incident.active_at_track_end is True
    assert state.incident.incident_id == "inc_000012"
    assert state.incident.incident_ids == ["inc_000012"]
    assert any(
        transition.transition is PPETransitionType.TRACK_FINALIZED and transition.item == "vest"
        for transition in finalized.transitions
    )

    serialized = finalized.profile.model_dump(mode="json")
    assert smoother.mark_track_unobserved(track.track_id, 9) == ()
    assert finalized.profile.model_dump(mode="json") == serialized


def test_profile_history_is_bounded_while_evidence_counters_are_cumulative() -> None:
    smoother = _two_frame_engine(profile_history_limit=2)
    track = _track()
    for frame in range(3):
        track.last_seen_frame = frame
        profile, _ = smoother.update(track, _unknown_vest(), frame)

    assert profile.frame_history == [1, 2]
    assert len(profile.path_history) == 2
    evidence = profile.ppe_profile["vest"].evidence
    assert evidence is not None
    assert evidence.unknown_frames == 3
    assert evidence.evaluable_frames == 0
    assert evidence.missing_ratio is None


def test_mock_violation_uses_explicit_negative_detection() -> None:
    detections = mock_detections_for_frame(1280, 720, 0)

    assert any(detection.class_name == "no_vest" for detection in detections)


def test_mock_has_a_deterministic_unknown_gap_after_missing_confirmation() -> None:
    detections = mock_detections_for_frame(1280, 720, 35)

    assert not any(detection.class_name == "no_vest" for detection in detections)


def test_track_conclusion_config_defaults_and_contradictions(tmp_path) -> None:
    config = load_ppe_rules_config()

    assert config.track_conclusions.confirmation.min_evaluable_frames == 8
    assert config.track_conclusions.confirmation.min_missing_frames == 6
    assert config.track_conclusions.unknown_grace.max_frames == 45
    assert config.track_conclusions.resolution.min_present_ratio == 0.75
    assert config.track_conclusions.track_end.close_active_incident is False

    invalid = tmp_path / "invalid_ppe_rules.yaml"
    invalid.write_text(
        """
ppe_track_conclusions:
  confirmation:
    min_evaluable_frames: 4
    min_missing_frames: 5
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="min_missing_frames"):
        load_ppe_rules_config(invalid)
