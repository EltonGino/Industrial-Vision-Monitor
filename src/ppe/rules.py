from __future__ import annotations

MISSING_PPE_EVENT_TYPES = {
    "helmet": "missing_helmet",
    "vest": "missing_vest",
    "gloves": "missing_gloves",
    "boots": "missing_boots",
    "goggles": "missing_goggles",
}


def severity_for_event(event_type: str) -> str:
    if event_type in {"unsafe_worker_vehicle_proximity"}:
        return "critical"
    if event_type in {"missing_helmet", "missing_vest", "restricted_zone_entry"}:
        return "high"
    if event_type in {"zone_dwell_time", "zone_congestion"}:
        return "medium"
    if event_type.startswith("missing_"):
        return "medium"
    return "info"
