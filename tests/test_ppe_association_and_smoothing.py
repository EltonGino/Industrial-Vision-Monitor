from __future__ import annotations

from src.detection.base import Detection
from src.ppe.association import PPEAssociation, PPEAssociator
from src.ppe.profile import PPE_ITEMS, PPEState, PPEStatus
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
    track = _track(1, [0, 0, 100, 300])
    detections = [
        Detection("helmet", 0.2, [20, 5, 80, 60]),
        Detection("no_helmet", 0.85, [20, 5, 80, 60]),
    ]
    associator = PPEAssociator(detection_confidence=0.5, overlap_threshold=0.2)

    helmet = associator.associate(track, detections, frame_size=(200, 400))["helmet"]

    assert helmet.state.status == PPEStatus.MISSING
    assert helmet.state.confidence == 0.85
    assert helmet.evidence == "negative"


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
