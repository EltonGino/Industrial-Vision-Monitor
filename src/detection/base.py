from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

BBox = list[int]


@dataclass(frozen=True)
class Detection:
    """Single detector output in xyxy pixel coordinates."""

    class_name: str
    confidence: float
    bbox: BBox
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return max(0, x2 - x1) * max(0, y2 - y1)


class Detector(ABC):
    """Base detector interface for YOLO, RT-DETR, or deterministic mocks."""

    name = "base-detector"

    @abstractmethod
    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        """Return detections for a video frame."""
