from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator

PPE_ITEMS = ("helmet", "vest", "gloves", "boots", "goggles")


class PPEStatus(str, Enum):
    PRESENT = "present"
    MISSING = "missing"
    UNKNOWN = "unknown"


class PPEState(BaseModel):
    status: PPEStatus = PPEStatus.UNKNOWN
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    last_seen_frame: int | None = None


class WorkerAlert(BaseModel):
    event_type: str
    start_frame: int
    end_frame: int | None = None
    severity: str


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

    @field_validator("ppe_profile")
    @classmethod
    def validate_ppe_keys(cls, value: dict[str, PPEState]) -> dict[str, PPEState]:
        unknown = sorted(set(value) - set(PPE_ITEMS))
        if unknown:
            raise ValueError(f"Unsupported PPE item(s): {', '.join(unknown)}")
        return value


def default_ppe_profile() -> dict[str, PPEState]:
    return {item: PPEState() for item in PPE_ITEMS}


def model_to_dict(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")
