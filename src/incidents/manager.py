from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from src.events.schemas import Event, EventSeverity
from src.incidents.schemas import Incident, IncidentsArtifact, IncidentState
from src.ppe.profile import PPE_ITEMS

_SEVERITY_RANK = {
    EventSeverity.INFO: 0,
    EventSeverity.LOW: 1,
    EventSeverity.MEDIUM: 2,
    EventSeverity.HIGH: 3,
    EventSeverity.CRITICAL: 4,
}
_RESOLVED_TRANSITIONS = frozenset({"resolved", "resolve", "ended", "end", "closed", "close"})
_PPE_RESOLUTION_TRANSITIONS = frozenset({"resolved_present"})
_PPE_UPDATE_TRANSITIONS = frozenset({"became_stale", "track_finalized"})


@dataclass(frozen=True, slots=True)
class IncidentConfig:
    merge_gap_frames: int = 15
    merge_gap_seconds: float = 0.75
    max_representative_screenshots: int = 3

    def __post_init__(self) -> None:
        if self.merge_gap_frames < 0:
            raise ValueError("merge_gap_frames must be non-negative")
        if not math.isfinite(self.merge_gap_seconds) or self.merge_gap_seconds < 0:
            raise ValueError("merge_gap_seconds must be a finite non-negative value")
        if self.max_representative_screenshots < 1:
            raise ValueError("max_representative_screenshots must be at least 1")


@dataclass(frozen=True, slots=True)
class _Descriptor:
    type: str
    key: tuple[str, int | None, str | None, str | None, str | None]
    phase: Literal["started", "updated", "resolved", "closed"]
    track_id: int | None
    ppe_item: str | None = None
    zone_name: str | None = None
    vehicle_class: str | None = None
    rule_name: str | None = None


@dataclass(slots=True)
class _IncidentDraft:
    sequence: int
    descriptor: _Descriptor
    start_frame: int
    start_time_seconds: float
    last_frame: int
    last_time_seconds: float
    severity: EventSeverity
    events: list[Event] = field(default_factory=list)
    state: IncidentState = IncidentState.ACTIVE
    end_frame: int | None = None
    end_time_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def add(self, event: Event) -> None:
        self.last_frame = event.frame
        self.last_time_seconds = event.time_seconds
        if _SEVERITY_RANK[event.severity] > _SEVERITY_RANK[self.severity]:
            self.severity = event.severity
        if all(existing.event_id != event.event_id for existing in self.events):
            self.events.append(event)
        self.metadata["last_event_id"] = event.event_id
        self.metadata["last_event_type"] = event.event_type
        resolution_reason = event.metadata.get("resolution_reason")
        if isinstance(resolution_reason, str) and resolution_reason:
            self.metadata["resolution_reason"] = resolution_reason


class IncidentManager:
    """Group compatible raw events without changing the raw audit records.

    Group identity is deliberately anonymous and rule-scoped. A worker track, PPE item,
    zone, or vehicle class is part of the key whenever the source event exposes it. An
    explicit resolution always ends the current incident, so a later start is a genuine
    new incident even when it falls inside the generic merge window.
    """

    def __init__(
        self,
        *,
        video_id: str,
        merge_gap_frames: int = 15,
        merge_gap_seconds: float = 0.75,
        max_representative_screenshots: int = 3,
    ) -> None:
        if not video_id.strip():
            raise ValueError("video_id must not be blank")
        self.video_id = video_id
        self.config = IncidentConfig(
            merge_gap_frames=merge_gap_frames,
            merge_gap_seconds=merge_gap_seconds,
            max_representative_screenshots=max_representative_screenshots,
        )
        self._active: dict[
            tuple[str, int | None, str | None, str | None, str | None], _IncidentDraft
        ] = {}
        self._drafts: list[_IncidentDraft] = []
        self._seen_event_ids: set[str] = set()
        self._raw_event_count = 0
        self._last_frame: int | None = None

    def observe(self, event: Event) -> None:
        if event.video_id != self.video_id:
            raise ValueError(
                f"Event {event.event_id} belongs to {event.video_id}, expected {self.video_id}"
            )
        if event.event_id in self._seen_event_ids:
            raise ValueError(f"Duplicate raw event ID: {event.event_id}")
        if self._last_frame is not None and event.frame < self._last_frame:
            raise ValueError("Raw events must be observed in non-decreasing frame order")
        self._seen_event_ids.add(event.event_id)
        self._raw_event_count += 1
        self._last_frame = event.frame

        for descriptor in _descriptors_for_event(event):
            self._apply_descriptor(descriptor, event)

    def observe_many(self, events: list[Event]) -> None:
        for event in events:
            self.observe(event)

    def track_expired(
        self,
        track_id: int,
        *,
        frame: int,
        time_seconds: float,
        close_missing_ppe: bool = False,
    ) -> None:
        """Close non-PPE conditions and apply the configured missing-PPE end policy."""

        if frame < 0 or time_seconds < 0:
            raise ValueError("track expiry frame and time must be non-negative")
        for key, draft in list(self._active.items()):
            if draft.descriptor.track_id != track_id:
                continue
            if draft.descriptor.type == "missing_ppe":
                if close_missing_ppe:
                    self._close_without_event(
                        draft,
                        frame=frame,
                        time_seconds=time_seconds,
                        state=IncidentState.CLOSED,
                        reason="configured_track_expiry",
                    )
                    self._active.pop(key, None)
                    continue
                draft.metadata.update(
                    {
                        "active_at_track_end": True,
                        "track_expired_frame": frame,
                        "track_expired_time_seconds": time_seconds,
                    }
                )
                continue
            self._close_without_event(
                draft,
                frame=frame,
                time_seconds=time_seconds,
                state=IncidentState.CLOSED,
                reason="track_expired",
            )
            self._active.pop(key, None)

    def artifact(
        self,
        *,
        run_end_frame: int | None = None,
        run_end_time_seconds: float | None = None,
    ) -> IncidentsArtifact:
        if (run_end_frame is None) != (run_end_time_seconds is None):
            raise ValueError("run end frame and time must be provided together")
        if run_end_frame is not None and run_end_frame < 0:
            raise ValueError("run_end_frame must be non-negative")
        if run_end_time_seconds is not None and run_end_time_seconds < 0:
            raise ValueError("run_end_time_seconds must be non-negative")
        incidents = [
            self._materialize(
                draft,
                run_end_frame=run_end_frame,
                run_end_time_seconds=run_end_time_seconds,
            )
            for draft in sorted(self._drafts, key=lambda item: item.sequence)
        ]
        return IncidentsArtifact(
            video_id=self.video_id,
            raw_event_count=self._raw_event_count,
            incidents=incidents,
        )

    def _apply_descriptor(self, descriptor: _Descriptor, event: Event) -> None:
        active = self._active.get(descriptor.key)
        if descriptor.phase in {"resolved", "closed"}:
            if active is None:
                return
            active.add(event)
            active.state = (
                IncidentState.CLOSED if descriptor.phase == "closed" else IncidentState.RESOLVED
            )
            active.end_frame = event.frame
            active.end_time_seconds = event.time_seconds
            self._active.pop(descriptor.key, None)
            return

        if active is not None and not self._within_merge_window(active, event):
            self._close_without_event(
                active,
                frame=active.last_frame,
                time_seconds=active.last_time_seconds,
                state=IncidentState.CLOSED,
                reason="merge_gap_exceeded",
            )
            self._active.pop(descriptor.key, None)
            active = None

        if active is None:
            active = _IncidentDraft(
                sequence=len(self._drafts) + 1,
                descriptor=descriptor,
                start_frame=event.frame,
                start_time_seconds=event.time_seconds,
                last_frame=event.frame,
                last_time_seconds=event.time_seconds,
                severity=event.severity,
                metadata={
                    "rule_name": descriptor.rule_name,
                    "grouping": "anonymous_rule_continuity",
                },
            )
            self._drafts.append(active)
            self._active[descriptor.key] = active
        active.add(event)

    def _within_merge_window(self, draft: _IncidentDraft, event: Event) -> bool:
        if draft.descriptor.type == "missing_ppe":
            # A confirmed missing episode stays active until contradictory evidence
            # explicitly resolves it. Silence and track expiry are not resolutions.
            return True
        frame_gap = max(0, event.frame - draft.last_frame)
        time_gap = max(0.0, event.time_seconds - draft.last_time_seconds)
        return (
            frame_gap <= self.config.merge_gap_frames or time_gap <= self.config.merge_gap_seconds
        )

    @staticmethod
    def _close_without_event(
        draft: _IncidentDraft,
        *,
        frame: int,
        time_seconds: float,
        state: IncidentState,
        reason: str,
    ) -> None:
        draft.state = state
        draft.end_frame = max(frame, draft.start_frame)
        draft.end_time_seconds = max(time_seconds, draft.start_time_seconds)
        draft.metadata["closure_reason"] = reason

    def _materialize(
        self,
        draft: _IncidentDraft,
        *,
        run_end_frame: int | None,
        run_end_time_seconds: float | None,
    ) -> Incident:
        terminal = draft.state in {IncidentState.RESOLVED, IncidentState.CLOSED}
        if terminal:
            duration_end = draft.end_time_seconds
        elif run_end_time_seconds is not None:
            duration_end = max(run_end_time_seconds, draft.start_time_seconds)
        else:
            duration_end = max(draft.last_time_seconds, draft.start_time_seconds)
        assert duration_end is not None
        metadata = {key: value for key, value in draft.metadata.items() if value is not None}
        if not terminal and run_end_frame is not None and run_end_time_seconds is not None:
            metadata.update(
                {
                    "observed_through_run_frame": run_end_frame,
                    "observed_through_run_time_seconds": run_end_time_seconds,
                }
            )
        return Incident(
            incident_id=f"inc_{draft.sequence:06d}",
            incident_type=draft.descriptor.type,
            severity=draft.severity,
            track_id=draft.descriptor.track_id,
            state=draft.state,
            start_frame=draft.start_frame,
            end_frame=draft.end_frame if terminal else None,
            start_time_seconds=draft.start_time_seconds,
            end_time_seconds=draft.end_time_seconds if terminal else None,
            duration_seconds=round(max(0.0, duration_end - draft.start_time_seconds), 6),
            event_count=len(draft.events),
            resolution_reason=metadata.get("resolution_reason"),
            ppe_item=draft.descriptor.ppe_item,
            zone_name=draft.descriptor.zone_name,
            vehicle_class=draft.descriptor.vehicle_class,
            representative_screenshot_ids=_representative_event_ids(
                draft.events,
                self.config.max_representative_screenshots,
            ),
            raw_event_ids=[event.event_id for event in draft.events],
            metadata=metadata,
        )


def build_incidents(
    events: list[Event],
    *,
    video_id: str,
    merge_gap_frames: int = 15,
    merge_gap_seconds: float = 0.75,
    max_representative_screenshots: int = 3,
    run_end_frame: int | None = None,
    run_end_time_seconds: float | None = None,
) -> IncidentsArtifact:
    manager = IncidentManager(
        video_id=video_id,
        merge_gap_frames=merge_gap_frames,
        merge_gap_seconds=merge_gap_seconds,
        max_representative_screenshots=max_representative_screenshots,
    )
    manager.observe_many(events)
    return manager.artifact(
        run_end_frame=run_end_frame,
        run_end_time_seconds=run_end_time_seconds,
    )


def _descriptors_for_event(event: Event) -> tuple[_Descriptor, ...]:
    metadata = event.metadata
    event_type = event.event_type.casefold()
    transition = str(metadata.get("transition", "")).casefold()
    phase: Literal["started", "updated", "resolved", "closed"]
    if transition in _RESOLVED_TRANSITIONS | _PPE_RESOLUTION_TRANSITIONS:
        phase = "closed" if transition in {"closed", "close"} else "resolved"
    elif transition in {"updated", "update", "active", "escalated"} | _PPE_UPDATE_TRANSITIONS:
        phase = "updated"
    else:
        phase = "started"

    ppe_item = _ppe_item(event)
    if event_type.endswith("_resolved"):
        phase = "resolved"
    elif event_type.endswith("_closed"):
        phase = "closed"
    if ppe_item is not None and (
        event_type.startswith("missing_") or metadata.get("incident_type") == "missing_ppe"
    ):
        _require_track(event, "missing PPE")
        descriptor = _descriptor(
            "missing_ppe",
            phase,
            event,
            ppe_item=ppe_item,
        )
        return (descriptor,)

    zone_name = _metadata_string(metadata, "zone_name")
    if event_type == "restricted_zone_entry":
        _require_track(event, "restricted-zone occupancy")
        _require_identity(zone_name, event, "zone_name")
        return (
            _descriptor(
                "restricted_zone_occupancy",
                "started",
                event,
                zone_name=zone_name,
            ),
        )
    if event_type in {"restricted_zone_exit", "restricted_zone_resolved", "zone_exit"}:
        _require_track(event, "restricted-zone resolution")
        _require_identity(zone_name, event, "zone_name")
        return (
            _descriptor(
                "restricted_zone_occupancy",
                "resolved",
                event,
                zone_name=zone_name,
            ),
            _descriptor(
                "dwell_violation",
                "resolved",
                event,
                zone_name=zone_name,
            ),
        )
    if event_type == "zone_dwell_time":
        _require_track(event, "zone dwell")
        _require_identity(zone_name, event, "zone_name")
        return (
            _descriptor(
                "dwell_violation",
                phase,
                event,
                zone_name=zone_name,
            ),
        )
    if event_type in {"zone_congestion", "zone_congestion_resolved"}:
        _require_identity(zone_name, event, "zone_name")
        resolved = event_type.endswith("_resolved") or phase in {"resolved", "closed"}
        return (
            _descriptor(
                "congestion_condition",
                "resolved" if resolved else phase,
                event,
                zone_name=zone_name,
            ),
        )
    if event_type in {
        "unsafe_worker_vehicle_proximity",
        "unsafe_worker_vehicle_proximity_resolved",
    }:
        _require_track(event, "unsafe worker/vehicle proximity")
        vehicle_class = _metadata_string(metadata, "vehicle_class")
        _require_identity(vehicle_class, event, "vehicle_class")
        resolved = event_type.endswith("_resolved") or phase in {"resolved", "closed"}
        return (
            _descriptor(
                "unsafe_worker_vehicle_proximity",
                "resolved" if resolved else phase,
                event,
                vehicle_class=vehicle_class,
            ),
        )
    return ()


def _descriptor(
    incident_type: str,
    phase: Literal["started", "updated", "resolved", "closed"],
    event: Event,
    *,
    ppe_item: str | None = None,
    zone_name: str | None = None,
    vehicle_class: str | None = None,
) -> _Descriptor:
    rule_name = _metadata_string(event.metadata, "rule_name")
    identity = ppe_item or zone_name or vehicle_class or rule_name
    return _Descriptor(
        type=incident_type,
        key=(incident_type, event.track_id, identity, zone_name, vehicle_class),
        phase=phase,
        track_id=event.track_id,
        ppe_item=ppe_item,
        zone_name=zone_name,
        vehicle_class=vehicle_class,
        rule_name=rule_name,
    )


def _ppe_item(event: Event) -> str | None:
    if event.ppe_item in PPE_ITEMS:
        return event.ppe_item
    event_type = event.event_type.casefold()
    if not event_type.startswith("missing_"):
        return None
    suffix = event_type.removeprefix("missing_")
    for ending in ("_resolved", "_closed"):
        suffix = suffix.removesuffix(ending)
    return suffix if suffix in PPE_ITEMS else None


def _require_track(event: Event, condition: str) -> None:
    if event.track_id is None:
        raise ValueError(f"{condition} event {event.event_id} requires track_id")


def _require_identity(value: str | None, event: Event, field_name: str) -> None:
    if value is None:
        raise ValueError(
            f"Incident event {event.event_id} requires non-blank metadata.{field_name}"
        )


def _metadata_string(metadata: dict[str, Any], key: str) -> str | None:
    value = metadata.get(key)
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _representative_event_ids(events: list[Event], maximum: int) -> list[str]:
    if maximum <= 0:
        return []
    candidates = [event for event in events if event.screenshot_path]
    if not candidates:
        return []
    first = candidates[0]
    peak = max(
        candidates,
        key=lambda event: (
            _SEVERITY_RANK[event.severity],
            event.confidence,
            -event.frame,
            event.event_id,
        ),
    )
    latest = candidates[-1]
    selected: list[str] = []
    for event in (first, peak, latest):
        if event.event_id not in selected:
            selected.append(event.event_id)
        if len(selected) == maximum:
            break
    if len(selected) < maximum:
        for event in candidates:
            if event.event_id not in selected:
                selected.append(event.event_id)
            if len(selected) == maximum:
                break
    return selected
