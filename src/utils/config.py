from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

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


class PPERulesConfig(BaseModel):
    required_items: list[str] = Field(default_factory=lambda: ["helmet", "vest"])
    optional_items: list[str] = Field(default_factory=lambda: ["gloves", "boots", "goggles"])
    status_values: list[str] = Field(default_factory=lambda: ["present", "missing", "unknown"])
    detection_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    association_overlap: float = Field(default=0.25, ge=0.0, le=1.0)
    min_person_height_px: int = Field(default=80, ge=1)
    min_frames_visible: int = Field(default=15, ge=1)
    missing_frames_threshold: int = Field(default=10, ge=1)
    alert_cooldown_frames: int = Field(default=60, ge=1)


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
    return PPERulesConfig(
        required_items=ppe.get("required_items", ["helmet", "vest"]),
        optional_items=ppe.get("optional_items", ["gloves", "boots", "goggles"]),
        status_values=ppe.get("status_values", ["present", "missing", "unknown"]),
        detection_confidence=thresholds.get("detection_confidence", 0.0),
        association_overlap=thresholds.get("association_overlap", 0.25),
        min_person_height_px=thresholds.get("min_person_height_px", 80),
        min_frames_visible=thresholds.get("min_frames_before_alert", 15),
        missing_frames_threshold=thresholds.get("missing_frames_threshold", 10),
        alert_cooldown_frames=thresholds.get("alert_cooldown_frames", 60),
    )


def load_zones_config(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or project_path("configs", "zones.yaml"))
