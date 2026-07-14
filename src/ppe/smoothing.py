from __future__ import annotations

from collections import defaultdict, deque

from src.ppe.association import PPEAssociation
from src.ppe.profile import (
    PPE_ITEMS,
    PPEState,
    PPEStatus,
    WorkerAlert,
    WorkerProfile,
    default_ppe_profile,
)
from src.tracking.base import Track


class TemporalSmoother:
    """Gap-aware PPE history smoothing and persistent-missing alert gating."""

    def __init__(
        self,
        min_frames_visible: int = 15,
        missing_frames_threshold: int = 10,
        alert_cooldown_frames: int = 60,
        history_window: int = 30,
        present_hold_frames: int = 3,
        profile_history_limit: int = 300,
    ) -> None:
        self.min_frames_visible = max(1, min_frames_visible)
        self.missing_frames_threshold = max(1, missing_frames_threshold)
        self.alert_cooldown_frames = max(1, alert_cooldown_frames)
        self.present_hold_frames = max(0, present_hold_frames)
        self.profile_history_limit = max(1, profile_history_limit)
        self._profiles: dict[int, WorkerProfile] = {}
        self._history: dict[int, dict[str, deque[PPEStatus]]] = defaultdict(
            lambda: {item: deque(maxlen=history_window) for item in PPE_ITEMS}
        )
        self._missing_streaks: dict[int, dict[str, int]] = defaultdict(
            lambda: {item: 0 for item in PPE_ITEMS}
        )
        self._visible_streaks: dict[int, int] = defaultdict(int)
        self._last_observed_frame: dict[int, int] = {}
        self._alert_cooldowns: dict[tuple[int, str], int] = {}

    def update(
        self,
        track: Track,
        associations: dict[str, PPEAssociation],
        frame_index: int,
    ) -> tuple[WorkerProfile, list[WorkerAlert]]:
        profile = self._profiles.get(track.track_id)
        if profile is None:
            profile = WorkerProfile(
                track_id=track.track_id,
                first_seen_frame=track.first_seen_frame,
                last_seen_frame=frame_index,
                person_bbox=list(track.bbox),
                ppe_profile=default_ppe_profile(),
                confidence_history={item: [] for item in PPE_ITEMS},
            )
            self._profiles[track.track_id] = profile

        self._update_visibility(track.track_id, frame_index)
        profile.last_seen_frame = frame_index
        profile.person_bbox = list(track.bbox)
        self._append_profile_history(profile, frame_index, track.bbox)
        new_alerts: list[WorkerAlert] = []
        visible_frames = self._visible_streaks[track.track_id]

        for item, association in associations.items():
            observed = association.state.status
            history = self._history[track.track_id][item]
            history.append(observed)
            confidences = profile.confidence_history.setdefault(item, [])
            confidences.append(association.state.confidence)
            del confidences[: -self.profile_history_limit]

            if observed == PPEStatus.PRESENT:
                self._missing_streaks[track.track_id][item] = 0
                profile.ppe_profile[item] = PPEState(
                    status=PPEStatus.PRESENT,
                    confidence=association.state.confidence,
                    last_seen_frame=frame_index,
                )
                continue

            if observed == PPEStatus.MISSING:
                self._missing_streaks[track.track_id][item] += 1
                missing_streak = self._missing_streaks[track.track_id][item]
                if (
                    visible_frames >= self.min_frames_visible
                    and missing_streak >= self.missing_frames_threshold
                ):
                    profile.ppe_profile[item] = PPEState(
                        status=PPEStatus.MISSING,
                        confidence=association.state.confidence,
                        last_seen_frame=frame_index,
                    )
                    alert = self._maybe_create_alert(
                        track.track_id, item, frame_index, missing_streak
                    )
                    if alert is not None:
                        profile.alerts.append(alert)
                        new_alerts.append(alert)
                elif not self._hold_recent_present(profile, item, history):
                    profile.ppe_profile[item] = PPEState(status=PPEStatus.UNKNOWN, confidence=0.0)
                continue

            self._missing_streaks[track.track_id][item] = 0
            if not self._hold_recent_present(profile, item, history):
                profile.ppe_profile[item] = PPEState(status=PPEStatus.UNKNOWN, confidence=0.0)

        return profile, new_alerts

    def profiles(self) -> list[WorkerProfile]:
        return sorted(self._profiles.values(), key=lambda item: item.track_id)

    def _update_visibility(self, track_id: int, frame_index: int) -> None:
        previous = self._last_observed_frame.get(track_id)
        if previous is None or frame_index != previous + 1:
            self._visible_streaks[track_id] = 0
            self._missing_streaks[track_id] = {item: 0 for item in PPE_ITEMS}
            if previous is not None:
                self._history[track_id] = {
                    item: deque(maxlen=history.maxlen)
                    for item, history in self._history[track_id].items()
                }
        self._visible_streaks[track_id] += 1
        self._last_observed_frame[track_id] = frame_index

    def _hold_recent_present(
        self,
        profile: WorkerProfile,
        item: str,
        history: deque[PPEStatus],
    ) -> bool:
        current = profile.ppe_profile[item]
        if current.status != PPEStatus.PRESENT or self.present_hold_frames <= 0:
            return False
        recent = list(history)[-self.present_hold_frames :]
        if PPEStatus.PRESENT not in recent:
            return False
        profile.ppe_profile[item] = current
        return True

    def _append_profile_history(
        self, profile: WorkerProfile, frame_index: int, bbox: list[int]
    ) -> None:
        profile.frame_history.append(frame_index)
        x1, y1, x2, y2 = bbox
        profile.path_history.append([(x1 + x2) // 2, (y1 + y2) // 2])
        del profile.frame_history[: -self.profile_history_limit]
        del profile.path_history[: -self.profile_history_limit]

    def _maybe_create_alert(
        self, track_id: int, item: str, frame_index: int, missing_streak: int
    ) -> WorkerAlert | None:
        key = (track_id, item)
        if frame_index < self._alert_cooldowns.get(key, -1):
            return None
        self._alert_cooldowns[key] = frame_index + self.alert_cooldown_frames
        return WorkerAlert(
            event_type=f"missing_{item}",
            start_frame=frame_index - missing_streak + 1,
            end_frame=frame_index,
            severity=_severity_for_missing_item(item),
        )


def _severity_for_missing_item(item: str) -> str:
    if item in {"helmet", "vest"}:
        return "high"
    return "medium"
