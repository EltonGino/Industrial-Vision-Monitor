from __future__ import annotations

from typing import Any

from src.detection.base import Detection, Detector


class MockDetector(Detector):
    """Deterministic local detector for Milestone 1 demos and tests.

    It creates two moving workers. Worker 1 is consistently missing a vest,
    while Worker 2 has helmet and vest detections. The explicit no-vest signal
    briefly abstains late in each cycle so the sample also demonstrates that a
    current UNKNOWN observation does not erase a confirmed track conclusion.
    """

    name = "mock-detector"
    # The mock emits an explicit negative class for its deterministic violation;
    # detector silence is never used as negative PPE evidence.
    absence_inference_items: tuple[str, ...] = ()

    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        width, height = _infer_frame_size(frame)
        return mock_detections_for_frame(width, height, frame_index)


def mock_detections_for_frame(width: int, height: int, frame_index: int) -> list[Detection]:
    """Return the canonical mock scene geometry for rendering and detection."""

    detections: list[Detection] = []
    worker_a = _person_box(width, height, start_x=0.14, step=frame_index * 3)
    detections.append(Detection("person", 0.94, worker_a, {"mock_worker": "A"}))
    if frame_index % 42 not in {34, 35, 36}:
        detections.append(
            Detection(
                "no_vest",
                0.87,
                _vest_box(worker_a),
                {"track_hint": "A", "explicit_negative": True},
            )
        )

    if frame_index % 42 not in {18, 19, 20}:
        detections.append(Detection("helmet", 0.88, _helmet_box(worker_a), {"track_hint": "A"}))

    if frame_index >= 12:
        worker_b = _person_box(width, height, start_x=0.56, step=-(frame_index - 12) * 2)
        detections.append(Detection("person", 0.91, worker_b, {"mock_worker": "B"}))
        detections.append(Detection("helmet", 0.9, _helmet_box(worker_b), {"track_hint": "B"}))
        detections.append(Detection("vest", 0.86, _vest_box(worker_b), {"track_hint": "B"}))

    if frame_index >= 24:
        detections.append(
            Detection(
                "forklift",
                0.89,
                _forklift_box(width, height, frame_index),
                {"mock_vehicle": "forklift", "category": "vehicle"},
            )
        )

    return detections


def _infer_frame_size(frame: Any) -> tuple[int, int]:
    if hasattr(frame, "shape") and len(frame.shape) >= 2:
        height, width = frame.shape[:2]
        return int(width), int(height)
    return 1280, 720


def _person_box(width: int, height: int, start_x: float, step: int) -> list[int]:
    person_w = int(width * 0.15)
    person_h = int(height * 0.58)
    x1 = int(width * start_x) + step
    y1 = int(height * 0.24)
    x1 = max(12, min(width - person_w - 12, x1))
    y2 = min(height - 16, y1 + person_h)
    return [x1, y1, x1 + person_w, y2]


def _helmet_box(person_bbox: list[int]) -> list[int]:
    x1, y1, x2, y2 = person_bbox
    width = x2 - x1
    height = y2 - y1
    return [
        x1 + int(width * 0.28),
        y1 + int(height * 0.02),
        x1 + int(width * 0.72),
        y1 + int(height * 0.17),
    ]


def _vest_box(person_bbox: list[int]) -> list[int]:
    x1, y1, x2, y2 = person_bbox
    width = x2 - x1
    height = y2 - y1
    return [
        x1 + int(width * 0.18),
        y1 + int(height * 0.28),
        x1 + int(width * 0.82),
        y1 + int(height * 0.62),
    ]


def _forklift_box(width: int, height: int, frame_index: int) -> list[int]:
    vehicle_w = max(80, int(width * 0.22))
    vehicle_h = max(50, int(height * 0.22))
    x1 = int(width * 0.72) - (frame_index - 24) * 4
    x1 = max(12, min(width - vehicle_w - 12, x1))
    y2 = height - max(16, int(height * 0.06))
    return [x1, y2 - vehicle_h, x1 + vehicle_w, y2]
