from __future__ import annotations

from enum import Enum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.utils.config import load_yaml
from src.utils.paths import project_path


class AnnotationMode(str, Enum):
    OPERATOR = "operator"
    DIAGNOSTIC = "diagnostic"


class IncidentsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    merge_gap_frames: int = Field(default=15, ge=0)
    merge_gap_seconds: float = Field(default=0.75, ge=0.0)
    max_representative_screenshots: int = Field(default=3, ge=1, le=10)

    @model_validator(mode="after")
    def validate_merge_window(self) -> IncidentsConfig:
        if self.merge_gap_frames == 0 and self.merge_gap_seconds == 0:
            raise ValueError("at least one incident merge window must be greater than zero")
        return self


class TrackingDiagnosticsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    short_track_max_frames: int = Field(default=12, ge=0)
    probable_fragmentation_max_gap_frames: int = Field(default=20, ge=0)
    probable_fragmentation_max_distance_ratio: float = Field(
        default=0.20,
        ge=0.0,
        le=1.0,
    )
    max_fragmentation_candidates: int = Field(default=100, ge=0, le=10_000)


class AnnotationsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: AnnotationMode = AnnotationMode.OPERATOR
    show_current_observation: bool = False
    show_track_conclusion: bool = True
    show_unverified_items: bool = False
    max_label_lines: int = Field(default=3, ge=1, le=8)

    @model_validator(mode="after")
    def validate_operator_content(self) -> AnnotationsConfig:
        if self.mode is AnnotationMode.OPERATOR and not self.show_track_conclusion:
            raise ValueError("operator annotations must show the track conclusion")
        return self


class OperatorConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incidents: IncidentsConfig = Field(default_factory=IncidentsConfig)
    tracking_diagnostics: TrackingDiagnosticsConfig = Field(
        default_factory=TrackingDiagnosticsConfig
    )
    annotations: AnnotationsConfig = Field(default_factory=AnnotationsConfig)


def load_operator_config(path: Path | None = None) -> OperatorConfig:
    payload = load_yaml(path or project_path("configs", "operator.yaml"))
    return OperatorConfig.model_validate(payload)
