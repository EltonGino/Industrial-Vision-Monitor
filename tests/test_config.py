from __future__ import annotations

from src.utils.config import load_app_config, load_ppe_rules_config, load_zones_config


def test_config_loading_uses_local_defaults() -> None:
    config = load_app_config()

    assert config.api_host == "127.0.0.1"
    assert config.default_video_id == "sample"
    assert config.default_detector == "mock"
    assert config.default_tracker == "simple_iou"


def test_ppe_rules_config_contains_required_status_values() -> None:
    config = load_ppe_rules_config()

    assert config.required_items == ["helmet", "vest"]
    assert config.status_values == ["present", "missing", "unknown"]
    assert config.present_frames_threshold == 3
    assert config.present_window_frames == 5
    assert config.missing_frames_threshold == 10
    assert config.missing_window_frames == 15
    assert config.polarity_switch_window_frames == 30


def test_zone_config_contains_rule_thresholds() -> None:
    payload = load_zones_config()

    assert payload["zones"][0]["type"] == "restricted"
    assert payload["proximity"]["distance_threshold_px"] > 0
