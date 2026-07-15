from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.tracking.base import Track, TrackState


@dataclass(frozen=True, slots=True)
class TrackLifecycleCounters:
    """Lifecycle transitions produced by one manager update."""

    newly_created: int = 0
    newly_confirmed: int = 0
    newly_expired: int = 0


@dataclass(frozen=True, slots=True)
class TrackLifecycleResult:
    """Deterministic lifecycle view of one video frame.

    ``tentative`` and ``confirmed`` contain visible, usable tracks in those states.
    ``expired`` contains tracks that transitioned to the terminal expired state on
    this update. ``all_visible`` preserves every track supplied by the backend,
    including a terminal ID if a backend later reuses it.
    """

    frame_index: int
    tentative: tuple[Track, ...]
    confirmed: tuple[Track, ...]
    expired: tuple[Track, ...]
    all_visible: tuple[Track, ...]
    counters: TrackLifecycleCounters

    @property
    def newly_created(self) -> int:
        return self.counters.newly_created

    @property
    def newly_confirmed(self) -> int:
        return self.counters.newly_confirmed

    @property
    def newly_expired(self) -> int:
        return self.counters.newly_expired


@dataclass(slots=True)
class _LifecycleRecord:
    state: TrackState
    first_seen_frame: int
    last_visible_frame: int
    observed_hits: int
    track: Track


class TrackLifecycleManager:
    """Apply one consistent track lifecycle to either supported tracker backend.

    A tentative ID confirms after ``minimum_hits`` visible observations only when
    the confirming observation is no more than ``confirmation_window_frames``
    after its first reported frame. ``expiration_frames`` is the number of absent
    frames tolerated, so a track expires when that allowance is exceeded.

    Expiration is terminal for the lifetime of the manager. This prevents a backend
    that recycles an ID from silently attaching a new worker to old application
    state.
    """

    def __init__(
        self,
        *,
        minimum_hits: int = 4,
        confirmation_window_frames: int = 10,
        expiration_frames: int = 30,
    ) -> None:
        if minimum_hits < 1:
            raise ValueError("minimum_hits must be at least 1.")
        if confirmation_window_frames < 0:
            raise ValueError("confirmation_window_frames must be non-negative.")
        if expiration_frames < 0:
            raise ValueError("expiration_frames must be non-negative.")

        self.minimum_hits = minimum_hits
        self.confirmation_window_frames = confirmation_window_frames
        self.expiration_frames = expiration_frames
        self._records: dict[int, _LifecycleRecord] = {}
        self._last_frame_index: int | None = None

    def update(
        self,
        tracks: Sequence[Track],
        frame_index: int,
    ) -> TrackLifecycleResult:
        """Consume the backend's visible tracks for one strictly increasing frame."""

        self._validate_frame_index(frame_index)
        visible = tuple(sorted(tracks, key=lambda item: item.track_id))
        self._validate_unique_ids(visible)

        newly_created = 0
        newly_confirmed = 0
        visible_ids: set[int] = set()
        newly_expired_tracks: list[Track] = []

        for track in visible:
            visible_ids.add(track.track_id)
            record = self._records.get(track.track_id)
            if record is None:
                newly_created += 1
                record = _LifecycleRecord(
                    state=TrackState.TENTATIVE,
                    first_seen_frame=min(track.first_seen_frame, frame_index),
                    last_visible_frame=frame_index,
                    observed_hits=max(1, track.hits),
                    track=track,
                )
                self._records[track.track_id] = record
            elif record.state is TrackState.EXPIRED:
                track.state = TrackState.EXPIRED
                record.track = track
                continue
            else:
                absent_frames = max(0, frame_index - record.last_visible_frame - 1)
                if absent_frames > self.expiration_frames:
                    record.state = TrackState.EXPIRED
                    record.track.state = TrackState.EXPIRED
                    track.state = TrackState.EXPIRED
                    record.track = track
                    newly_expired_tracks.append(track)
                    continue
                record.last_visible_frame = frame_index
                record.observed_hits = max(record.observed_hits + 1, track.hits)
                record.track = track

            if record.state is TrackState.TENTATIVE and self._can_confirm(record, frame_index):
                record.state = TrackState.CONFIRMED
                newly_confirmed += 1
            elif (
                record.state is TrackState.TENTATIVE
                and frame_index - record.first_seen_frame > self.confirmation_window_frames
            ):
                record.state = TrackState.EXPIRED
                newly_expired_tracks.append(track)
            track.state = record.state

        for track_id, record in self._records.items():
            if track_id in visible_ids or record.state is TrackState.EXPIRED:
                continue
            missing_frames = frame_index - record.last_visible_frame
            if missing_frames > self.expiration_frames:
                record.state = TrackState.EXPIRED
                record.track.state = TrackState.EXPIRED
                newly_expired_tracks.append(record.track)

        tentative = tuple(track for track in visible if track.state is TrackState.TENTATIVE)
        confirmed = tuple(track for track in visible if track.state is TrackState.CONFIRMED)
        expired = tuple(sorted(newly_expired_tracks, key=lambda item: item.track_id))
        counters = TrackLifecycleCounters(
            newly_created=newly_created,
            newly_confirmed=newly_confirmed,
            newly_expired=len(expired),
        )
        self._last_frame_index = frame_index
        return TrackLifecycleResult(
            frame_index=frame_index,
            tentative=tentative,
            confirmed=confirmed,
            expired=expired,
            all_visible=visible,
            counters=counters,
        )

    def _can_confirm(self, record: _LifecycleRecord, frame_index: int) -> bool:
        within_window = frame_index - record.first_seen_frame <= self.confirmation_window_frames
        return record.observed_hits >= self.minimum_hits and within_window

    def _validate_frame_index(self, frame_index: int) -> None:
        if frame_index < 0:
            raise ValueError("frame_index must be non-negative.")
        if self._last_frame_index is not None and frame_index <= self._last_frame_index:
            raise ValueError("frame_index must increase on every lifecycle update.")

    @staticmethod
    def _validate_unique_ids(tracks: Sequence[Track]) -> None:
        track_ids = [track.track_id for track in tracks]
        if len(track_ids) != len(set(track_ids)):
            raise ValueError("Visible tracks must contain unique track IDs.")
