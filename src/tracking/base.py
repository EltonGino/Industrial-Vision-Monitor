from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum

from src.detection.base import BBox, Detection


class TrackState(str, Enum):
    """Application-level lifecycle state for a tracker-local ID."""

    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    EXPIRED = "expired"


@dataclass
class Track:
    track_id: int
    bbox: BBox
    confidence: float
    first_seen_frame: int
    last_seen_frame: int
    hits: int = 1
    path_history: list[tuple[int, int]] = field(default_factory=list)
    state: TrackState = TrackState.TENTATIVE


class Tracker(ABC):
    name = "base-tracker"

    @abstractmethod
    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        """Update tracker state from person detections."""
