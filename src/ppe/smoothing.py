from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

from src.ppe.association import PPEAssociation
from src.ppe.profile import (
    PPE_ITEMS,
    PPEConclusionTransition,
    PPECurrentObservation,
    PPEEvidenceStats,
    PPEIncidentReference,
    PPEIncidentState,
    PPEObservationReason,
    PPEState,
    PPEStatus,
    PPETrackConclusion,
    PPETransitionType,
    WorkerAlert,
    WorkerProfile,
    default_ppe_profile,
)
from src.tracking.base import Track


@dataclass(frozen=True)
class PPEUpdateResult:
    profile: WorkerProfile
    alerts: tuple[WorkerAlert, ...]
    transitions: tuple[PPEConclusionTransition, ...]


@dataclass(frozen=True)
class PPEFinalizationResult:
    profile: WorkerProfile
    transitions: tuple[PPEConclusionTransition, ...]


@dataclass(frozen=True)
class _ObservationSample:
    frame: int
    status: PPEStatus
    confidence: float | None
    reason: PPEObservationReason
    evaluable: bool


@dataclass
class _ItemRuntime:
    history: deque[_ObservationSample]
    conclusion: PPETrackConclusion
    incident: PPEIncidentReference
    evaluable_frames: int = 0
    present_frames: int = 0
    missing_frames: int = 0
    unknown_frames: int = 0
    missing_episode_start_frame: int | None = None
    stale_transition_emitted: bool = False
    finalized: bool = False


@dataclass(frozen=True)
class _WindowEvidence:
    evaluable: int
    present: int
    missing: int
    first_present_frame: int | None
    first_missing_frame: int | None

    @property
    def present_ratio(self) -> float | None:
        if self.evaluable == 0:
            return None
        return self.present / self.evaluable

    @property
    def missing_ratio(self) -> float | None:
        if self.evaluable == 0:
            return None
        return self.missing / self.evaluable


class TemporalSmoother:
    """Single state engine for PPE observations, track conclusions, and alerts.

    Frame-level ``UNKNOWN`` observations are recorded as unevaluable evidence. They
    never increment positive or negative counters and never erase a confirmed
    conclusion. The legacy ``PPEState.status`` field remains a projection of the
    stable track conclusion for stored-artifact compatibility.
    """

    def __init__(
        self,
        min_frames_visible: int = 15,
        missing_frames_threshold: int = 10,
        alert_cooldown_frames: int = 60,
        history_window: int = 30,
        present_frames_threshold: int = 1,
        present_window_frames: int = 5,
        present_hold_frames: int = 3,
        profile_history_limit: int = 300,
        missing_window_frames: int | None = None,
        polarity_switch_window_frames: int = 30,
        *,
        confirmation_min_evaluable_frames: int | None = None,
        confirmation_min_missing_frames: int | None = None,
        min_missing_ratio: float = 0.70,
        resolution_min_evaluable_frames: int | None = None,
        resolution_min_present_frames: int | None = None,
        min_present_ratio: float = 0.75,
        resolution_window_frames: int | None = None,
        max_unknown_grace_frames: int = 45,
        max_unknown_grace_seconds: float | None = 2.0,
        retain_confirmed_missing_during_unknown_frames: bool = True,
        preserve_final_conclusion: bool = True,
        close_active_incident_at_track_end: bool = False,
        source_fps: float | None = None,
        incident_history_limit: int = 20,
    ) -> None:
        self.min_frames_visible = max(1, int(min_frames_visible))
        self.missing_frames_threshold = max(1, int(missing_frames_threshold))
        self.confirmation_min_missing_frames = (
            self.missing_frames_threshold
            if confirmation_min_missing_frames is None
            else int(confirmation_min_missing_frames)
        )
        if self.confirmation_min_missing_frames < 1:
            raise ValueError("confirmation_min_missing_frames must be positive")
        self.missing_window_frames = (
            self.confirmation_min_missing_frames
            if missing_window_frames is None
            else int(missing_window_frames)
        )
        if self.missing_window_frames < self.confirmation_min_missing_frames:
            raise ValueError(
                "missing_window_frames must be greater than or equal to "
                "confirmation_min_missing_frames"
            )

        self.confirmation_min_evaluable_frames = (
            self.confirmation_min_missing_frames
            if confirmation_min_evaluable_frames is None
            else int(confirmation_min_evaluable_frames)
        )
        if self.confirmation_min_evaluable_frames < self.confirmation_min_missing_frames:
            raise ValueError(
                "confirmation_min_evaluable_frames must be greater than or equal to "
                "confirmation_min_missing_frames"
            )
        if self.missing_window_frames < self.confirmation_min_evaluable_frames:
            raise ValueError(
                "missing_window_frames must be greater than or equal to "
                "confirmation_min_evaluable_frames"
            )
        self.min_missing_ratio = _validated_ratio("min_missing_ratio", min_missing_ratio)

        self.present_frames_threshold = max(1, int(present_frames_threshold))
        self.resolution_min_present_frames = (
            self.present_frames_threshold
            if resolution_min_present_frames is None
            else int(resolution_min_present_frames)
        )
        if self.resolution_min_present_frames < 1:
            raise ValueError("resolution_min_present_frames must be positive")
        self.present_window_frames = int(present_window_frames)
        if self.present_window_frames < self.present_frames_threshold:
            raise ValueError(
                "present_window_frames must be greater than or equal to present_frames_threshold"
            )
        self.resolution_min_evaluable_frames = (
            self.resolution_min_present_frames
            if resolution_min_evaluable_frames is None
            else int(resolution_min_evaluable_frames)
        )
        if self.resolution_min_evaluable_frames < self.resolution_min_present_frames:
            raise ValueError(
                "resolution_min_evaluable_frames must be greater than or equal to "
                "resolution_min_present_frames"
            )
        self.polarity_switch_window_frames = max(1, int(polarity_switch_window_frames))
        self.resolution_window_frames = (
            self.polarity_switch_window_frames
            if resolution_window_frames is None
            else int(resolution_window_frames)
        )
        if self.resolution_window_frames < self.resolution_min_evaluable_frames:
            raise ValueError(
                "resolution_window_frames must be greater than or equal to "
                "resolution_min_evaluable_frames"
            )
        self.min_present_ratio = _validated_ratio("min_present_ratio", min_present_ratio)

        self.alert_cooldown_frames = max(1, int(alert_cooldown_frames))
        # Kept as a public compatibility setting. Confirmed conclusions now provide
        # the former hold behavior without using a second smoothing path.
        self.present_hold_frames = max(0, int(present_hold_frames))
        self.profile_history_limit = max(1, int(profile_history_limit))
        self.max_unknown_grace_frames = max(0, int(max_unknown_grace_frames))
        if max_unknown_grace_seconds is not None and max_unknown_grace_seconds < 0:
            raise ValueError("max_unknown_grace_seconds must be non-negative")
        self.max_unknown_grace_seconds = max_unknown_grace_seconds
        if source_fps is not None and source_fps <= 0:
            raise ValueError("source_fps must be positive when provided")
        self.source_fps = source_fps
        self.retain_confirmed_missing_during_unknown_frames = bool(
            retain_confirmed_missing_during_unknown_frames
        )
        self.preserve_final_conclusion = bool(preserve_final_conclusion)
        self.close_active_incident_at_track_end = bool(close_active_incident_at_track_end)
        self.incident_history_limit = max(1, int(incident_history_limit))

        self._history_limit = max(
            1,
            int(history_window),
            self.present_window_frames,
            self.missing_window_frames,
            self.polarity_switch_window_frames,
            self.resolution_window_frames,
        )
        self._profiles: dict[int, WorkerProfile] = {}
        self._runtime: dict[int, dict[str, _ItemRuntime]] = {}
        self._visible_streaks: dict[int, int] = {}
        self._last_observed_frame: dict[int, int] = {}
        self._alert_cooldowns: dict[tuple[int, str], int] = {}
        self._alerted_missing_episodes: set[tuple[int, str]] = set()
        self._last_transitions: tuple[PPEConclusionTransition, ...] = ()

    def update(
        self,
        track: Track,
        associations: dict[str, PPEAssociation],
        frame_index: int,
    ) -> tuple[WorkerProfile, list[WorkerAlert]]:
        """Compatibility API returning the existing two-value result."""

        result = self.update_detailed(track, associations, frame_index)
        return result.profile, list(result.alerts)

    def update_detailed(
        self,
        track: Track,
        associations: dict[str, PPEAssociation],
        frame_index: int,
    ) -> PPEUpdateResult:
        """Update one visible track and expose explicit conclusion transitions."""

        if frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        previous_frame = self._last_observed_frame.get(track.track_id)
        if previous_frame is not None and frame_index <= previous_frame:
            raise ValueError("frame_index must increase for each track update")

        profile = self._profile_for_track(track, frame_index)
        self._update_visibility(track.track_id, frame_index)
        profile.last_seen_frame = frame_index
        profile.person_bbox = list(track.bbox)
        self._append_profile_history(profile, frame_index, track.bbox)

        alerts: list[WorkerAlert] = []
        transitions: list[PPEConclusionTransition] = []
        for item in PPE_ITEMS:
            association = associations.get(item)
            observation = self._observation_for_association(association, frame_index)
            runtime = self._runtime_for(track.track_id, item)
            runtime.finalized = False
            runtime.conclusion.track_ended = False
            runtime.conclusion.end_reason = None
            self._record_observation(runtime, observation)

            confidences = profile.confidence_history.setdefault(item, [])
            confidences.append(observation.confidence or 0.0)
            del confidences[: -self.profile_history_limit]

            item_alerts, item_transitions = self._evaluate_item(
                track.track_id,
                item,
                runtime,
                observation,
                frame_index,
            )
            alerts.extend(item_alerts)
            transitions.extend(item_transitions)
            profile.ppe_profile[item] = self._project_state(runtime, observation)

        profile.alerts.extend(alerts)
        self._last_transitions = tuple(transitions)
        return PPEUpdateResult(
            profile=profile,
            alerts=tuple(alerts),
            transitions=self._last_transitions,
        )

    def mark_track_unobserved(
        self,
        track_id: int,
        frame_index: int,
    ) -> tuple[PPEConclusionTransition, ...]:
        """Record an explicit unevaluable frame for a known, temporarily lost track."""

        profile = self._profiles.get(track_id)
        runtimes = self._runtime.get(track_id)
        if profile is None or runtimes is None:
            return ()
        if all(runtime.finalized for runtime in runtimes.values()):
            self._last_transitions = ()
            return ()
        transitions: list[PPEConclusionTransition] = []
        for item in PPE_ITEMS:
            runtime = runtimes[item]
            if runtime.finalized:
                continue
            if runtime.history and runtime.history[-1].frame == frame_index:
                continue
            observation = PPECurrentObservation(
                status=PPEStatus.UNKNOWN,
                confidence=None,
                frame=frame_index,
                time_seconds=self._time_for_frame(frame_index),
                reason=PPEObservationReason.TRACK_NOT_VISIBLE,
                evaluable=False,
            )
            self._record_observation(runtime, observation)
            transitions.extend(
                self._apply_unknown_policy(
                    track_id,
                    item,
                    runtime,
                    observation,
                    frame_index,
                )
            )
            self._refresh_incident_state(runtime, observation)
            profile.ppe_profile[item] = self._project_state(runtime, observation)
        self._last_transitions = tuple(transitions)
        return self._last_transitions

    def finalize_track(
        self,
        track_id: int,
        frame_index: int | None = None,
        *,
        reason: PPEObservationReason = PPEObservationReason.TRACK_EXPIRED,
    ) -> PPEFinalizationResult | None:
        """Finalize a track without deleting its historical PPE conclusion."""

        profile = self._profiles.get(track_id)
        runtimes = self._runtime.get(track_id)
        if profile is None or runtimes is None:
            return None
        final_frame = profile.last_seen_frame if frame_index is None else frame_index
        if final_frame < 0:
            raise ValueError("frame_index must be non-negative")
        if reason not in {
            PPEObservationReason.TRACK_EXPIRED,
            PPEObservationReason.PROCESSING_COMPLETED,
        }:
            raise ValueError("track finalization requires an explicit track-end reason")

        transitions: list[PPEConclusionTransition] = []
        for item in PPE_ITEMS:
            runtime = runtimes[item]
            if runtime.finalized:
                continue
            previous_status = runtime.conclusion.status
            runtime.finalized = True
            runtime.conclusion.track_ended = True
            runtime.conclusion.end_reason = reason
            # A natural end-of-run snapshot does not make a conclusion stale: the
            # final processed frame can still contain fresh, evaluable evidence.
            # Track expiry, by contrast, explicitly means the conclusion is being
            # retained after the worker disappeared from observation.
            if (
                runtime.conclusion.confirmed
                and reason is PPEObservationReason.TRACK_EXPIRED
            ):
                runtime.conclusion.stale = True
            if not self.preserve_final_conclusion:
                runtime.conclusion.status = PPEStatus.UNKNOWN
                runtime.conclusion.confidence = None
                runtime.conclusion.confirmed = False
            if runtime.incident.state is PPEIncidentState.ACTIVE:
                runtime.incident.active_at_track_end = True
                if self.close_active_incident_at_track_end:
                    runtime.incident.state = PPEIncidentState.CLOSED

            prior_observation = profile.ppe_profile[item].current_observation
            if (
                reason is PPEObservationReason.PROCESSING_COMPLETED
                and prior_observation is not None
            ):
                # Preserve what was actually visible (or why it was not visible)
                # in the final processed observation. Track-end metadata already
                # records that the run completed; replacing the observation here
                # would erase useful reasons such as region_occluded.
                observation = prior_observation
            else:
                observation = PPECurrentObservation(
                    status=PPEStatus.UNKNOWN,
                    confidence=None,
                    frame=final_frame,
                    time_seconds=self._time_for_frame(final_frame),
                    reason=reason,
                    evaluable=False,
                )
            transitions.append(
                self._transition(
                    track_id,
                    item,
                    runtime,
                    PPETransitionType.TRACK_FINALIZED,
                    final_frame,
                    previous_status=previous_status,
                    reason=reason,
                )
            )
            profile.ppe_profile[item] = self._project_state(runtime, observation)

        self._last_transitions = tuple(transitions)
        return PPEFinalizationResult(profile=profile, transitions=self._last_transitions)

    def finalize_all(
        self,
        frame_index: int | None = None,
        *,
        reason: PPEObservationReason = PPEObservationReason.PROCESSING_COMPLETED,
    ) -> tuple[PPEFinalizationResult, ...]:
        results: list[PPEFinalizationResult] = []
        for track_id in sorted(self._profiles):
            result = self.finalize_track(track_id, frame_index, reason=reason)
            if result is not None:
                results.append(result)
        return tuple(results)

    def set_incident_reference(
        self,
        track_id: int,
        item: str,
        *,
        incident_id: str | None = None,
        state: PPEIncidentState | str | None = None,
        incident_ids: Iterable[str] = (),
    ) -> PPEState:
        """Attach incident-manager IDs without making the smoother mint IDs."""

        if item not in PPE_ITEMS:
            raise ValueError(f"Unsupported PPE item: {item}")
        profile = self._profiles.get(track_id)
        if profile is None:
            raise KeyError(f"Unknown track_id: {track_id}")
        runtime = self._runtime_for(track_id, item)
        if state is not None:
            runtime.incident.state = PPEIncidentState(state)
        if incident_id is not None:
            runtime.incident.incident_id = incident_id
        combined = [*runtime.incident.incident_ids, *incident_ids]
        if incident_id is not None:
            combined.append(incident_id)
        runtime.incident.incident_ids = _bounded_unique(
            combined,
            self.incident_history_limit,
        )
        current = profile.ppe_profile[item].current_observation or PPECurrentObservation()
        profile.ppe_profile[item] = self._project_state(runtime, current)
        return profile.ppe_profile[item]

    def profiles(self) -> list[WorkerProfile]:
        return sorted(self._profiles.values(), key=lambda profile: profile.track_id)

    def last_transitions(self) -> tuple[PPEConclusionTransition, ...]:
        return self._last_transitions

    def _profile_for_track(self, track: Track, frame_index: int) -> WorkerProfile:
        profile = self._profiles.get(track.track_id)
        if profile is not None:
            return profile
        profile = WorkerProfile(
            track_id=track.track_id,
            first_seen_frame=track.first_seen_frame,
            last_seen_frame=frame_index,
            person_bbox=list(track.bbox),
            ppe_profile=default_ppe_profile(),
            confidence_history={item: [] for item in PPE_ITEMS},
        )
        self._profiles[track.track_id] = profile
        self._runtime[track.track_id] = {
            item: _ItemRuntime(
                history=deque(maxlen=self._history_limit),
                conclusion=PPETrackConclusion(),
                incident=PPEIncidentReference(),
            )
            for item in PPE_ITEMS
        }
        return profile

    def _runtime_for(self, track_id: int, item: str) -> _ItemRuntime:
        return self._runtime[track_id][item]

    def _update_visibility(self, track_id: int, frame_index: int) -> None:
        previous = self._last_observed_frame.get(track_id)
        if previous is None or frame_index != previous + 1:
            self._visible_streaks[track_id] = 0
            if previous is not None:
                for runtime in self._runtime[track_id].values():
                    runtime.history.clear()
                    if runtime.conclusion.status is PPEStatus.UNKNOWN:
                        runtime.incident.state = PPEIncidentState.NONE
        self._visible_streaks[track_id] = self._visible_streaks.get(track_id, 0) + 1
        self._last_observed_frame[track_id] = frame_index

    def _observation_for_association(
        self,
        association: PPEAssociation | None,
        frame_index: int,
    ) -> PPECurrentObservation:
        if association is None:
            return PPECurrentObservation(
                status=PPEStatus.UNKNOWN,
                confidence=None,
                frame=frame_index,
                time_seconds=self._time_for_frame(frame_index),
                reason=PPEObservationReason.CROP_NOT_EVALUATED,
                evaluable=False,
            )

        status = association.state.status
        evaluable = association.is_evaluable and status is not PPEStatus.UNKNOWN
        reason = association.observation_reason
        if association.evidence == "conflict":
            status = PPEStatus.UNKNOWN
            evaluable = False
            reason = PPEObservationReason.CONFLICTING_EVIDENCE
        elif not evaluable:
            status = PPEStatus.UNKNOWN
            reason = reason or PPEObservationReason.NO_MODEL_EVIDENCE
        elif reason is None:
            reason = (
                PPEObservationReason.POSITIVE_DETECTION
                if status is PPEStatus.PRESENT
                else PPEObservationReason.EXPLICIT_NEGATIVE_DETECTION
            )

        return PPECurrentObservation(
            status=status,
            confidence=association.state.confidence if evaluable else None,
            frame=frame_index,
            time_seconds=self._time_for_frame(frame_index),
            reason=reason,
            evaluable=evaluable,
        )

    def _record_observation(
        self,
        runtime: _ItemRuntime,
        observation: PPECurrentObservation,
    ) -> None:
        if observation.frame is None or observation.reason is None:
            raise ValueError("current PPE observations require frame and reason")
        sample = _ObservationSample(
            frame=observation.frame,
            status=observation.status,
            confidence=observation.confidence,
            reason=observation.reason,
            evaluable=observation.evaluable,
        )
        runtime.history.append(sample)
        if not sample.evaluable:
            runtime.unknown_frames += 1
            return
        runtime.evaluable_frames += 1
        if sample.status is PPEStatus.PRESENT:
            runtime.present_frames += 1
        elif sample.status is PPEStatus.MISSING:
            runtime.missing_frames += 1

    def _evaluate_item(
        self,
        track_id: int,
        item: str,
        runtime: _ItemRuntime,
        observation: PPECurrentObservation,
        frame_index: int,
    ) -> tuple[list[WorkerAlert], list[PPEConclusionTransition]]:
        alerts: list[WorkerAlert] = []
        transitions: list[PPEConclusionTransition] = []
        conclusion = runtime.conclusion

        if observation.status is PPEStatus.UNKNOWN:
            transitions.extend(
                self._apply_unknown_policy(
                    track_id,
                    item,
                    runtime,
                    observation,
                    frame_index,
                )
            )
            self._refresh_incident_state(runtime, observation)
            return alerts, transitions

        if observation.status is conclusion.status and conclusion.confirmed:
            conclusion.confidence = observation.confidence
            conclusion.last_verified_frame = frame_index
            conclusion.last_verified_time_seconds = self._time_for_frame(frame_index)
            conclusion.stale = False
            runtime.stale_transition_emitted = False
            if observation.status is PPEStatus.MISSING:
                episode_start = runtime.missing_episode_start_frame
                alert = self._maybe_create_alert(
                    track_id,
                    item,
                    frame_index,
                    start_frame=frame_index if episode_start is None else episode_start,
                )
                if alert is not None:
                    alerts.append(alert)
            self._refresh_incident_state(runtime, observation)
            return alerts, transitions

        if observation.status is PPEStatus.MISSING:
            transition_type = self._missing_transition_if_ready(runtime)
            if (
                transition_type is not None
                and self._visible_streaks[track_id] >= self.min_frames_visible
            ):
                previous_status = conclusion.status
                evidence = self._window_evidence(runtime, self.missing_window_frames)
                self._confirm_conclusion(
                    runtime,
                    PPEStatus.MISSING,
                    observation.confidence,
                    frame_index,
                )
                runtime.incident.state = PPEIncidentState.ACTIVE
                runtime.incident.active_at_track_end = False
                runtime.missing_episode_start_frame = (
                    evidence.first_missing_frame
                    if evidence.first_missing_frame is not None
                    else frame_index
                )
                if transition_type is PPETransitionType.REOPENED_MISSING:
                    runtime.incident.incident_id = None
                transition = self._transition(
                    track_id,
                    item,
                    runtime,
                    transition_type,
                    frame_index,
                    previous_status=previous_status,
                    reason=observation.reason,
                )
                transitions.append(transition)
                alert = self._maybe_create_alert(
                    track_id,
                    item,
                    frame_index,
                    start_frame=runtime.missing_episode_start_frame,
                )
                if alert is not None:
                    alerts.append(alert)
            else:
                self._refresh_incident_state(runtime, observation)
            return alerts, transitions

        transition_type = self._present_transition_if_ready(runtime)
        if transition_type is not None:
            previous_status = conclusion.status
            self._confirm_conclusion(
                runtime,
                PPEStatus.PRESENT,
                observation.confidence,
                frame_index,
            )
            if transition_type is PPETransitionType.RESOLVED_PRESENT:
                conclusion.resolved_frame = frame_index
                conclusion.resolved_time_seconds = self._time_for_frame(frame_index)
                conclusion.resolved_after_missing = True
                runtime.incident.state = PPEIncidentState.RESOLVED
            else:
                runtime.incident.state = PPEIncidentState.NONE
            self._alerted_missing_episodes.discard((track_id, item))
            runtime.missing_episode_start_frame = None
            transitions.append(
                self._transition(
                    track_id,
                    item,
                    runtime,
                    transition_type,
                    frame_index,
                    previous_status=previous_status,
                    reason=observation.reason,
                )
            )
        else:
            self._refresh_incident_state(runtime, observation)
        return alerts, transitions

    def _missing_transition_if_ready(
        self,
        runtime: _ItemRuntime,
    ) -> PPETransitionType | None:
        conclusion = runtime.conclusion
        evidence = self._window_evidence(runtime, self.missing_window_frames)
        if not self._missing_evidence_passes(evidence):
            return None
        opposite = self._window_evidence(runtime, self.polarity_switch_window_frames)
        if opposite.present >= self.resolution_min_present_frames:
            return None
        if conclusion.status is PPEStatus.MISSING and conclusion.confirmed:
            return None
        if conclusion.ever_confirmed_missing or conclusion.resolved_after_missing:
            return PPETransitionType.REOPENED_MISSING
        return PPETransitionType.CONFIRMED_MISSING

    def _present_transition_if_ready(
        self,
        runtime: _ItemRuntime,
    ) -> PPETransitionType | None:
        conclusion = runtime.conclusion
        if conclusion.status is PPEStatus.MISSING and conclusion.confirmed:
            evidence = self._window_evidence(runtime, self.resolution_window_frames)
            if not self._present_evidence_passes(
                evidence,
                min_evaluable=self.resolution_min_evaluable_frames,
                min_present=self.resolution_min_present_frames,
            ):
                return None
            return PPETransitionType.RESOLVED_PRESENT

        evidence = self._window_evidence(runtime, self.present_window_frames)
        if not self._present_evidence_passes(
            evidence,
            min_evaluable=self.present_frames_threshold,
            min_present=self.present_frames_threshold,
        ):
            return None
        opposite = self._window_evidence(runtime, self.polarity_switch_window_frames)
        if opposite.missing >= self.confirmation_min_missing_frames:
            return None
        if conclusion.status is PPEStatus.PRESENT and conclusion.confirmed:
            return None
        return PPETransitionType.CONFIRMED_PRESENT

    def _missing_evidence_passes(self, evidence: _WindowEvidence) -> bool:
        return (
            evidence.evaluable >= self.confirmation_min_evaluable_frames
            and evidence.missing >= self.confirmation_min_missing_frames
            and evidence.missing_ratio is not None
            and evidence.missing_ratio >= self.min_missing_ratio
        )

    def _present_evidence_passes(
        self,
        evidence: _WindowEvidence,
        *,
        min_evaluable: int,
        min_present: int,
    ) -> bool:
        return (
            evidence.evaluable >= min_evaluable
            and evidence.present >= min_present
            and evidence.present_ratio is not None
            and evidence.present_ratio >= self.min_present_ratio
        )

    def _confirm_conclusion(
        self,
        runtime: _ItemRuntime,
        status: PPEStatus,
        confidence: float | None,
        frame_index: int,
    ) -> None:
        conclusion = runtime.conclusion
        conclusion.status = status
        conclusion.confidence = confidence
        conclusion.confirmed = True
        conclusion.stale = False
        conclusion.track_ended = False
        conclusion.end_reason = None
        if conclusion.first_confirmed_frame is None:
            conclusion.first_confirmed_frame = frame_index
            conclusion.first_confirmed_time_seconds = self._time_for_frame(frame_index)
        if status is PPEStatus.MISSING:
            conclusion.ever_confirmed_missing = True
            if conclusion.first_missing_confirmed_frame is None:
                conclusion.first_missing_confirmed_frame = frame_index
                conclusion.first_missing_confirmed_time_seconds = self._time_for_frame(frame_index)
        conclusion.last_verified_frame = frame_index
        conclusion.last_verified_time_seconds = self._time_for_frame(frame_index)
        runtime.stale_transition_emitted = False

    def _apply_unknown_policy(
        self,
        track_id: int,
        item: str,
        runtime: _ItemRuntime,
        observation: PPECurrentObservation,
        frame_index: int,
    ) -> list[PPEConclusionTransition]:
        conclusion = runtime.conclusion
        if not conclusion.confirmed or conclusion.last_verified_frame is None:
            return []
        if not self._unknown_grace_exceeded(conclusion.last_verified_frame, frame_index):
            return []
        conclusion.stale = True
        transitions: list[PPEConclusionTransition] = []
        if not runtime.stale_transition_emitted:
            runtime.stale_transition_emitted = True
            transitions.append(
                self._transition(
                    track_id,
                    item,
                    runtime,
                    PPETransitionType.BECAME_STALE,
                    frame_index,
                    previous_status=conclusion.status,
                    reason=observation.reason,
                )
            )
        if (
            conclusion.status is PPEStatus.MISSING
            and not self.retain_confirmed_missing_during_unknown_frames
        ):
            conclusion.status = PPEStatus.UNKNOWN
            conclusion.confidence = None
            conclusion.confirmed = False
        return transitions

    def _unknown_grace_exceeded(self, last_verified_frame: int, frame_index: int) -> bool:
        frame_gap = max(0, frame_index - last_verified_frame)
        exceeded_frames = frame_gap > self.max_unknown_grace_frames
        exceeded_seconds = False
        if self.source_fps is not None and self.max_unknown_grace_seconds is not None:
            exceeded_seconds = frame_gap / self.source_fps > self.max_unknown_grace_seconds
        return exceeded_frames or exceeded_seconds

    def _refresh_incident_state(
        self,
        runtime: _ItemRuntime,
        observation: PPECurrentObservation,
    ) -> None:
        conclusion = runtime.conclusion
        if conclusion.status is PPEStatus.MISSING and conclusion.confirmed:
            runtime.incident.state = PPEIncidentState.ACTIVE
            return
        if runtime.incident.state is PPEIncidentState.ACTIVE:
            # An active historical incident is resolved only by the sustained
            # positive transition above, never by detector abstention.
            return
        if observation.status is PPEStatus.MISSING:
            runtime.incident.state = PPEIncidentState.PENDING
            return
        if conclusion.resolved_after_missing:
            runtime.incident.state = PPEIncidentState.RESOLVED
            return
        if self._window_evidence(runtime, self.missing_window_frames).missing > 0:
            runtime.incident.state = PPEIncidentState.PENDING
            return
        runtime.incident.state = PPEIncidentState.NONE

    def _window_evidence(
        self,
        runtime: _ItemRuntime,
        window_frames: int,
    ) -> _WindowEvidence:
        recent = list(runtime.history)[-window_frames:]
        evaluable = [sample for sample in recent if sample.evaluable]
        present = [sample for sample in evaluable if sample.status is PPEStatus.PRESENT]
        missing = [sample for sample in evaluable if sample.status is PPEStatus.MISSING]
        return _WindowEvidence(
            evaluable=len(evaluable),
            present=len(present),
            missing=len(missing),
            first_present_frame=present[0].frame if present else None,
            first_missing_frame=missing[0].frame if missing else None,
        )

    def _project_state(
        self,
        runtime: _ItemRuntime,
        observation: PPECurrentObservation,
    ) -> PPEState:
        conclusion = runtime.conclusion
        evaluable = runtime.evaluable_frames
        evidence = PPEEvidenceStats(
            evaluable_frames=evaluable,
            present_frames=runtime.present_frames,
            missing_frames=runtime.missing_frames,
            unknown_frames=runtime.unknown_frames,
            missing_ratio=(runtime.missing_frames / evaluable if evaluable else None),
            present_ratio=(runtime.present_frames / evaluable if evaluable else None),
        )
        return PPEState(
            status=conclusion.status,
            confidence=conclusion.confidence or 0.0,
            last_seen_frame=conclusion.last_verified_frame,
            current_observation=observation.model_copy(deep=True),
            track_conclusion=conclusion.model_copy(deep=True),
            evidence=evidence,
            incident=runtime.incident.model_copy(deep=True),
        )

    def _transition(
        self,
        track_id: int,
        item: str,
        runtime: _ItemRuntime,
        transition_type: PPETransitionType,
        frame_index: int,
        *,
        previous_status: PPEStatus,
        reason: PPEObservationReason | None,
    ) -> PPEConclusionTransition:
        return PPEConclusionTransition(
            track_id=track_id,
            item=item,
            transition=transition_type,
            frame=frame_index,
            time_seconds=self._time_for_frame(frame_index),
            previous_status=previous_status,
            status=runtime.conclusion.status,
            incident_state=runtime.incident.state,
            incident_id=runtime.incident.incident_id,
            reason=reason,
        )

    def _time_for_frame(self, frame_index: int) -> float | None:
        if self.source_fps is None:
            return None
        return frame_index / self.source_fps

    def _append_profile_history(
        self,
        profile: WorkerProfile,
        frame_index: int,
        bbox: list[int],
    ) -> None:
        profile.frame_history.append(frame_index)
        x1, y1, x2, y2 = bbox
        profile.path_history.append([(x1 + x2) // 2, (y1 + y2) // 2])
        del profile.frame_history[: -self.profile_history_limit]
        del profile.path_history[: -self.profile_history_limit]

    def _maybe_create_alert(
        self,
        track_id: int,
        item: str,
        frame_index: int,
        *,
        start_frame: int,
    ) -> WorkerAlert | None:
        key = (track_id, item)
        if key in self._alerted_missing_episodes:
            return None
        if frame_index < self._alert_cooldowns.get(key, -1):
            return None
        self._alert_cooldowns[key] = frame_index + self.alert_cooldown_frames
        self._alerted_missing_episodes.add(key)
        return WorkerAlert(
            event_type=f"missing_{item}",
            start_frame=start_frame,
            end_frame=frame_index,
            severity=_severity_for_missing_item(item),
            incident_state=PPEIncidentState.ACTIVE,
        )


def _validated_ratio(name: str, value: float) -> float:
    ratio = float(value)
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1")
    return ratio


def _bounded_unique(values: Iterable[str], limit: int) -> list[str]:
    unique: list[str] = []
    for value in values:
        if value and value not in unique:
            unique.append(value)
    return unique[-limit:]


def _severity_for_missing_item(item: str) -> str:
    if item in {"helmet", "vest"}:
        return "high"
    return "medium"
