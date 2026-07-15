from __future__ import annotations

from src.tracking.base import Track, TrackState
from src.tracking.lifecycle import TrackLifecycleManager


def _track(track_id: int, frame: int, *, hits: int = 1) -> Track:
    return Track(
        track_id=track_id,
        bbox=[10, 10, 30, 50],
        confidence=0.9,
        first_seen_frame=0,
        last_seen_frame=frame,
        hits=hits,
    )


def test_track_constructor_defaults_to_tentative_state() -> None:
    track = _track(1, 0)

    assert track.state is TrackState.TENTATIVE


def test_default_lifecycle_rejects_three_frame_flicker_and_confirms_four_hits() -> None:
    manager = TrackLifecycleManager()

    first = manager.update([_track(11, 0, hits=1)], frame_index=0)
    second = manager.update([_track(11, 2, hits=2)], frame_index=2)
    third = manager.update([_track(11, 4, hits=3)], frame_index=4)
    fourth_track = _track(11, 6, hits=4)
    fourth = manager.update([fourth_track], frame_index=6)

    assert first.confirmed == second.confirmed == third.confirmed == ()
    assert fourth.confirmed == (fourth_track,)


def test_tentative_track_confirms_with_enough_hits_inside_window() -> None:
    manager = TrackLifecycleManager(
        minimum_hits=2,
        confirmation_window_frames=2,
        expiration_frames=3,
    )

    first = manager.update([_track(7, 0)], frame_index=0)
    second_track = _track(7, 1, hits=2)
    second = manager.update([second_track], frame_index=1)

    assert [track.track_id for track in first.tentative] == [7]
    assert first.confirmed == ()
    assert first.counters.newly_created == 1
    assert first.counters.newly_confirmed == 0
    assert second.tentative == ()
    assert second.confirmed == (second_track,)
    assert second_track.state is TrackState.CONFIRMED
    assert second.newly_created == 0
    assert second.newly_confirmed == 1


def test_absent_track_expires_once_and_expired_id_never_reconfirms() -> None:
    manager = TrackLifecycleManager(
        minimum_hits=2,
        confirmation_window_frames=2,
        expiration_frames=1,
    )
    original = _track(3, 0)

    manager.update([original], frame_index=0)
    tolerated = manager.update([], frame_index=1)
    expired = manager.update([], frame_index=2)
    repeated_empty = manager.update([], frame_index=3)
    reused = _track(3, 4, hits=99)
    reused_result = manager.update([reused], frame_index=4)

    assert tolerated.expired == ()
    assert expired.expired == (original,)
    assert original.state is TrackState.EXPIRED
    assert expired.newly_expired == 1
    assert repeated_empty.expired == ()
    assert repeated_empty.newly_expired == 0
    assert reused_result.all_visible == (reused,)
    assert reused.state is TrackState.EXPIRED
    assert reused_result.tentative == ()
    assert reused_result.confirmed == ()
    assert reused_result.newly_created == 0
    assert reused_result.newly_confirmed == 0


def test_hits_after_confirmation_window_expire_without_confirmation() -> None:
    manager = TrackLifecycleManager(
        minimum_hits=2,
        confirmation_window_frames=1,
        expiration_frames=5,
    )

    manager.update([_track(4, 0)], frame_index=0)
    late_track = _track(4, 2, hits=2)
    late = manager.update([late_track], frame_index=2)

    assert late.tentative == ()
    assert late.confirmed == ()
    assert late.expired == (late_track,)
    assert late.newly_confirmed == 0
    assert late.newly_expired == 1
    assert late_track.state is TrackState.EXPIRED


def test_confirmed_state_persists_after_confirmation_window() -> None:
    manager = TrackLifecycleManager(
        minimum_hits=2,
        confirmation_window_frames=1,
        expiration_frames=5,
    )

    manager.update([_track(9, 0)], frame_index=0)
    manager.update([_track(9, 1, hits=2)], frame_index=1)
    later_track = _track(9, 4, hits=3)
    later = manager.update([later_track], frame_index=4)

    assert later.confirmed == (later_track,)
    assert later.tentative == ()
    assert later.newly_confirmed == 0
    assert later_track.state is TrackState.CONFIRMED


def test_id_returning_after_expiration_gap_is_terminal() -> None:
    manager = TrackLifecycleManager(
        minimum_hits=1,
        confirmation_window_frames=1,
        expiration_frames=1,
    )

    manager.update([_track(2, 0)], frame_index=0)
    returned = _track(2, 3, hits=4)
    result = manager.update([returned], frame_index=3)

    assert result.expired == (returned,)
    assert result.all_visible == (returned,)
    assert result.confirmed == ()
    assert result.newly_expired == 1
    assert returned.state is TrackState.EXPIRED
