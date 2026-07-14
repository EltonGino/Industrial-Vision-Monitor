from __future__ import annotations

import pytest

from src.ppe.profile import PPEStatus


def test_ppe_status_values_are_fixed() -> None:
    assert {status.value for status in PPEStatus} == {"present", "missing", "unknown"}


def test_ppe_status_rejects_invalid_value() -> None:
    with pytest.raises(ValueError):
        PPEStatus("maybe")
