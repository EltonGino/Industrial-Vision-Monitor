from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from src.events.schemas import Event


def model_dump(model: BaseModel) -> dict[str, Any]:
    return model.model_dump(mode="json")


def write_events(path: Path, events: list[Event]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"events": [model_dump(event) for event in events]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
