from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, model_validator

from src.utils.paths import project_path


class AppConfig(BaseModel):
    app_name: str = "Industrial Vision Monitor"
    version: str = "0.1.0"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    data_raw_dir: str = "data/raw"
    data_processed_dir: str = "data/processed"
    data_samples_dir: str = "data/samples"
    uploads_dir: str = "data/raw/uploads"
    runs_dir: str = "data/processed/runs"
    default_video_id: str = "sample"
    default_detector: str = "mock"
    default_tracker: str = "simple_iou"
    max_upload_mb: int = Field(default=1024, ge=1)


class PPEConclusionConfirmationConfig(BaseModel):
    min_evaluable_frames: int = Field(default=8, ge=1)
    min_missing_frames: int = Field(default=6, ge=1)
    min_missing_ratio: float = Field(default=0.70, ge=0.0, le=1.0)
    window_frames: int = Field(default=15, ge=1)

    @model_validator(mode="after")
    def validate_confirmation(self) -> PPEConclusionConfirmationConfig:
        if self.min_missing_frames > self.min_evaluable_frames:
            raise ValueError("min_missing_frames cannot exceed min_evaluable_frames")
        if self.min_evaluable_frames > self.window_frames:
            raise ValueError("min_evaluable_frames cannot exceed confirmation window_frames")
        return self


class PPEUnknownGraceConfig(BaseModel):
    retain_confirmed_missing_during_unknown_frames: bool = True
    max_frames: int = Field(default=45, ge=0)
    max_seconds: float = Field(default=2.0, ge=0.0)


class PPEResolutionConfig(BaseModel):
    min_evaluable_frames: int = Field(default=8, ge=1)
    min_present_frames: int = Field(default=8, ge=1)
    min_present_ratio: float = Field(default=0.75, ge=0.0, le=1.0)
    window_frames: int = Field(default=30, ge=1)

    @model_validator(mode="after")
    def validate_resolution(self) -> PPEResolutionConfig:
        if self.min_present_frames > self.min_evaluable_frames:
            raise ValueError("min_present_frames cannot exceed min_evaluable_frames")
        if self.min_evaluable_frames > self.window_frames:
            raise ValueError("min_evaluable_frames cannot exceed resolution window_frames")
        return self


class PPETrackEndConfig(BaseModel):
    preserve_final_conclusion: bool = True
    close_active_incident: bool = False


class PPETrackConclusionsConfig(BaseModel):
    confirmation: PPEConclusionConfirmationConfig = Field(
        default_factory=PPEConclusionConfirmationConfig
    )
    unknown_grace: PPEUnknownGraceConfig = Field(default_factory=PPEUnknownGraceConfig)
    resolution: PPEResolutionConfig = Field(default_factory=PPEResolutionConfig)
    track_end: PPETrackEndConfig = Field(default_factory=PPETrackEndConfig)


class PPERulesConfig(BaseModel):
    required_items: list[str] = Field(default_factory=lambda: ["helmet", "vest"])
    optional_items: list[str] = Field(default_factory=lambda: ["gloves", "boots", "goggles"])
    status_values: list[str] = Field(default_factory=lambda: ["present", "missing", "unknown"])
    detection_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    association_overlap: float = Field(default=0.25, ge=0.0, le=1.0)
    min_person_height_px: int = Field(default=80, ge=1)
    min_frames_visible: int = Field(default=15, ge=1)
    missing_frames_threshold: int = Field(default=10, ge=1)
    missing_window_frames: int = Field(default=15, ge=1)
    alert_cooldown_frames: int = Field(default=60, ge=1)
    present_frames_threshold: int = Field(default=3, ge=1)
    present_window_frames: int = Field(default=5, ge=1)
    present_hold_frames: int = Field(default=3, ge=0)
    polarity_switch_window_frames: int = Field(default=30, ge=1)
    track_conclusions: PPETrackConclusionsConfig = Field(default_factory=PPETrackConclusionsConfig)

    @model_validator(mode="after")
    def validate_temporal_windows(self) -> PPERulesConfig:
        if self.missing_window_frames < self.missing_frames_threshold:
            raise ValueError("missing_window_frames must be at least missing_frames_threshold")
        if self.present_window_frames < self.present_frames_threshold:
            raise ValueError("present_window_frames must be at least present_frames_threshold")
        return self

    # Flat read-only aliases keep call sites concise while the serialized config
    # remains grouped by lifecycle phase.
    @property
    def confirmation_min_evaluable_frames(self) -> int:
        return self.track_conclusions.confirmation.min_evaluable_frames

    @property
    def confirmation_min_missing_frames(self) -> int:
        return self.track_conclusions.confirmation.min_missing_frames

    @property
    def min_missing_ratio(self) -> float:
        return self.track_conclusions.confirmation.min_missing_ratio

    @property
    def confirmation_window_frames(self) -> int:
        return self.track_conclusions.confirmation.window_frames

    @property
    def resolution_min_evaluable_frames(self) -> int:
        return self.track_conclusions.resolution.min_evaluable_frames

    @property
    def resolution_min_present_frames(self) -> int:
        return self.track_conclusions.resolution.min_present_frames

    @property
    def min_present_ratio(self) -> float:
        return self.track_conclusions.resolution.min_present_ratio

    @property
    def resolution_window_frames(self) -> int:
        return self.track_conclusions.resolution.window_frames

    @property
    def retain_confirmed_missing_during_unknown_frames(self) -> bool:
        return self.track_conclusions.unknown_grace.retain_confirmed_missing_during_unknown_frames

    @property
    def max_unknown_grace_frames(self) -> int:
        return self.track_conclusions.unknown_grace.max_frames

    @property
    def max_unknown_grace_seconds(self) -> float:
        return self.track_conclusions.unknown_grace.max_seconds

    @property
    def preserve_final_conclusion(self) -> bool:
        return self.track_conclusions.track_end.preserve_final_conclusion

    @property
    def close_active_incident_at_track_end(self) -> bool:
        return self.track_conclusions.track_end.close_active_incident


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return loaded


def load_app_config(path: Path | None = None) -> AppConfig:
    payload = load_yaml(path or project_path("configs", "app.yaml"))
    return AppConfig(**payload.get("app", payload))


def load_ppe_rules_config(path: Path | None = None) -> PPERulesConfig:
    payload = load_yaml(path or project_path("configs", "ppe_rules.yaml"))
    ppe = payload.get("ppe", {})
    thresholds = ppe.get("thresholds", {})
    track_conclusions = payload.get(
        "ppe_track_conclusions",
        ppe.get("track_conclusions", {}),
    )
    return PPERulesConfig(
        required_items=ppe.get("required_items", ["helmet", "vest"]),
        optional_items=ppe.get("optional_items", ["gloves", "boots", "goggles"]),
        status_values=ppe.get("status_values", ["present", "missing", "unknown"]),
        detection_confidence=thresholds.get("detection_confidence", 0.0),
        association_overlap=thresholds.get("association_overlap", 0.25),
        min_person_height_px=thresholds.get("min_person_height_px", 80),
        min_frames_visible=thresholds.get("min_frames_before_alert", 15),
        missing_frames_threshold=thresholds.get("missing_frames_threshold", 10),
        missing_window_frames=thresholds.get("missing_window_frames", 15),
        alert_cooldown_frames=thresholds.get("alert_cooldown_frames", 60),
        present_frames_threshold=thresholds.get("present_frames_threshold", 3),
        present_window_frames=thresholds.get("present_window_frames", 5),
        present_hold_frames=thresholds.get("present_hold_frames", 3),
        polarity_switch_window_frames=thresholds.get("polarity_switch_window_frames", 30),
        track_conclusions=track_conclusions,
    )


def load_zones_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or project_path("configs", "zones.yaml"))
