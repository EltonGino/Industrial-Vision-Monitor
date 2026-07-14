from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from src.tracking.base import Tracker
from src.tracking.bytetrack_tracker import ByteTrackTracker, SimpleIoUTracker


def create_tracker(tracker_type: str, **options: Any) -> Tracker:
    """Create the explicitly selected tracker without an implicit fallback."""

    normalised = tracker_type.casefold().replace("-", "_")
    if normalised in {"simple_iou", "iou", "simple_iou_tracker"}:
        return SimpleIoUTracker(**options)
    if normalised in {"bytetrack", "byte_track", "bytetrack_tracker"}:
        return ByteTrackTracker(**options)
    raise ValueError(f"Unknown tracker type '{tracker_type}'. Expected simple_iou or bytetrack.")


def tracker_from_config(config: Mapping[str, Any]) -> Tracker:
    """Build the active tracker from the ``tracking`` YAML mapping."""

    section = config.get("tracking", config)
    if not isinstance(section, Mapping):
        raise ValueError("The tracking configuration must be a mapping.")
    active = str(section.get("active_tracker", "simple_iou"))
    profile = section.get(active, {})
    if not isinstance(profile, Mapping):
        raise ValueError(f"Tracking profile '{active}' must be a mapping.")
    if profile.get("enabled") is False:
        raise ValueError(
            f"Tracking profile '{active}' is disabled. Enable it or select another tracker."
        )
    tracker_type = str(profile.get("type", active))
    options = {
        key: value for key, value in profile.items() if key not in {"enabled", "notes", "type"}
    }
    return create_tracker(tracker_type, **options)
