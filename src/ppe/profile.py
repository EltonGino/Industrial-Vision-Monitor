from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

PPE_ITEMS = ("helmet", "vest", "gloves", "boots", "goggles")


class PPEStatus(str, Enum):
    PRESENT = "present"
    MISSING = "missing"
    UNKNOWN = "unknown"


class PPEObservationReason(str, Enum):
    """Truthful explanations for one frame-level PPE observation.

    ``region_occluded`` is intentionally absent: the current geometric pipeline
    cannot distinguish occlusion from detector abstention. Add that reason only
    when a real visibility or pose signal is available.
    """

    POSITIVE_DETECTION = "positive_detection"
    EXPLICIT_NEGATIVE_DETECTION = "explicit_negative_detection"
    CONFLICTING_EVIDENCE = "conflicting_evidence"
    PERSON_TOO_SMALL = "person_too_small"
    REGION_OUT_OF_FRAME = "region_out_of_frame"
    PERSON_AT_FRAME_EDGE = "person_at_frame_edge"
    NO_MODEL_EVIDENCE = "no_model_evidence"
    CROP_NOT_EVALUATED = "crop_not_evaluated"
    INSUFFICIENT_CONFIDENCE = "insufficient_confidence"
    TRACK_NOT_VISIBLE = "track_not_visible"
    TRACK_EXPIRED = "track_expired"
    PROCESSING_COMPLETED = "processing_completed"


class PPEIncidentState(str, Enum):
    NONE = "none"
    PENDING = "pending"
    ACTIVE = "active"
    RESOLVED = "resolved"
    CLOSED = "closed"


class PPETransitionType(str, Enum):
    CONFIRMED_PRESENT = "confirmed_present"
    CONFIRMED_MISSING = "confirmed_missing"
    RESOLVED_PRESENT = "resolved_present"
    REOPENED_MISSING = "reopened_missing"
    BECAME_STALE = "became_stale"
    TRACK_FINALIZED = "track_finalized"


class PPECurrentObservation(BaseModel):
    status: PPEStatus = PPEStatus.UNKNOWN
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    frame: int | None = Field(default=None, ge=0)
    time_seconds: float | None = Field(default=None, ge=0.0)
    reason: PPEObservationReason | None = None
    evaluable: bool = False


class PPETrackConclusion(BaseModel):
    status: PPEStatus = PPEStatus.UNKNOWN
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confirmed: bool = False
    stale: bool = False
    first_confirmed_frame: int | None = Field(default=None, ge=0)
    first_confirmed_time_seconds: float | None = Field(default=None, ge=0.0)
    first_missing_confirmed_frame: int | None = Field(default=None, ge=0)
    first_missing_confirmed_time_seconds: float | None = Field(default=None, ge=0.0)
    last_verified_frame: int | None = Field(default=None, ge=0)
    last_verified_time_seconds: float | None = Field(default=None, ge=0.0)
    resolved_frame: int | None = Field(default=None, ge=0)
    resolved_time_seconds: float | None = Field(default=None, ge=0.0)
    ever_confirmed_missing: bool = False
    resolved_after_missing: bool = False
    track_ended: bool = False
    end_reason: PPEObservationReason | None = None


class PPEEvidenceStats(BaseModel):
    evaluable_frames: int = Field(default=0, ge=0)
    present_frames: int = Field(default=0, ge=0)
    missing_frames: int = Field(default=0, ge=0)
    unknown_frames: int = Field(default=0, ge=0)
    missing_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    present_ratio: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_counts(self) -> PPEEvidenceStats:
        if self.evaluable_frames != self.present_frames + self.missing_frames:
            raise ValueError("evaluable_frames must equal present_frames + missing_frames")
        return self


class PPEIncidentReference(BaseModel):
    state: PPEIncidentState = PPEIncidentState.NONE
    incident_id: str | None = None
    incident_ids: list[str] = Field(default_factory=list)
    active_at_track_end: bool = False

    @field_validator("incident_ids")
    @classmethod
    def validate_incident_ids(cls, value: list[str]) -> list[str]:
        if any(not incident_id.strip() for incident_id in value):
            raise ValueError("incident_ids cannot contain empty values")
        return value


class PPEState(BaseModel):
    """Legacy PPE projection with optional operator-facing temporal detail.

    ``status``, ``confidence``, and ``last_seen_frame`` remain the compatibility
    projection used by existing artifacts and clients. New runs project the track
    conclusion into those fields while exposing the current frame separately.
    """

    status: PPEStatus = PPEStatus.UNKNOWN
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    last_seen_frame: int | None = None
    current_observation: PPECurrentObservation | None = None
    track_conclusion: PPETrackConclusion | None = None
    evidence: PPEEvidenceStats | None = None
    incident: PPEIncidentReference | None = None


class WorkerAlert(BaseModel):
    event_type: str
    start_frame: int
    end_frame: int | None = None
    severity: str
    incident_id: str | None = None
    incident_state: PPEIncidentState | None = None


class PPEConclusionTransition(BaseModel):
    track_id: int
    item: str
    transition: PPETransitionType
    frame: int = Field(ge=0)
    time_seconds: float | None = Field(default=None, ge=0.0)
    previous_status: PPEStatus
    status: PPEStatus
    incident_state: PPEIncidentState
    incident_id: str | None = None
    reason: PPEObservationReason | None = None

    @field_validator("item")
    @classmethod
    def validate_item(cls, value: str) -> str:
        if value not in PPE_ITEMS:
            raise ValueError(f"Unsupported PPE item: {value}")
        return value


class WorkerProfile(BaseModel):
    track_id: int
    first_seen_frame: int
    last_seen_frame: int
    person_bbox: list[int] = Field(min_length=4, max_length=4)
    frame_history: list[int] = Field(default_factory=list)
    path_history: list[list[int]] = Field(default_factory=list)
    confidence_history: dict[str, list[float]] = Field(default_factory=dict)
    ppe_profile: dict[str, PPEState] = Field(default_factory=dict)
    alerts: list[WorkerAlert] = Field(default_factory=list)
    duration_frames: int | None = Field(default=None, ge=0)
    duration_seconds: float | None = Field(default=None, ge=0.0)
    short_track: bool = False
    probable_fragment_source: bool = False
    probable_fragment_target: bool = False
    incident_ids: list[str] = Field(default_factory=list)

    @field_validator("ppe_profile")
    @classmethod
    def validate_ppe_keys(cls, value: dict[str, PPEState]) -> dict[str, PPEState]:
        unknown = sorted(set(value) - set(PPE_ITEMS))
        if unknown:
            raise ValueError(f"Unsupported PPE item(s): {', '.join(unknown)}")
        return value

    @field_validator("incident_ids")
    @classmethod
    def validate_worker_incident_ids(cls, value: list[str]) -> list[str]:
        if any(not incident_id.strip() for incident_id in value):
            raise ValueError("incident_ids cannot contain empty values")
        return value


def default_ppe_profile() -> dict[str, PPEState]:
    return {
        item: PPEState(
            current_observation=PPECurrentObservation(),
            track_conclusion=PPETrackConclusion(),
            evidence=PPEEvidenceStats(),
            incident=PPEIncidentReference(),
        )
        for item in PPE_ITEMS
    }


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")
