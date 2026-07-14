from __future__ import annotations

import cv2
import numpy as np

from src.detection.base import Detection
from src.detection.mock_detector import MockDetector
from src.video.process_video import _synthetic_frame

FRAME_WIDTH = 640
FRAME_HEIGHT = 360


def _crop(frame: np.ndarray, detection: Detection) -> np.ndarray:
    x1, y1, x2, y2 = detection.bbox
    assert 0 <= x1 < x2 <= frame.shape[1]
    assert 0 <= y1 < y2 <= frame.shape[0]
    return frame[y1:y2, x1:x2]


def _surrounding_color(frame: np.ndarray, detection: Detection) -> np.ndarray:
    """Estimate nearby background without depending on a particular scene palette."""
    x1, y1, x2, y2 = detection.bbox
    pad_x = max(6, (x2 - x1) // 4)
    pad_y = max(6, (y2 - y1) // 4)
    outer_x1 = max(0, x1 - pad_x)
    outer_y1 = max(0, y1 - pad_y)
    outer_x2 = min(frame.shape[1], x2 + pad_x)
    outer_y2 = min(frame.shape[0], y2 + pad_y)

    outer = frame[outer_y1:outer_y2, outer_x1:outer_x2]
    mask = np.ones(outer.shape[:2], dtype=bool)
    mask[y1 - outer_y1 : y2 - outer_y1, x1 - outer_x1 : x2 - outer_x1] = False
    return np.median(outer[mask], axis=0)


def _colorfulness(image: np.ndarray) -> np.ndarray:
    pixels = image.astype(np.int16)
    return pixels.max(axis=2) - pixels.min(axis=2)


def test_synthetic_scene_has_meaningful_light_and_color() -> None:
    frame = _synthetic_frame(FRAME_WIDTH, FRAME_HEIGHT, frame_index=12)

    assert frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, 3)
    assert frame.dtype == np.uint8

    luminance = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    colorful_pixels = _colorfulness(frame) > 40

    # Percentile and coverage checks tolerate palette changes while rejecting the
    # former almost-uniform charcoal frame with only labels and a dark rectangle.
    assert np.percentile(luminance, 90) > 65
    assert colorful_pixels.mean() > 0.02


def test_worker_bodies_are_visible_inside_mock_person_boxes() -> None:
    detector = MockDetector()

    for frame_index in (0, 12, 24):
        frame = _synthetic_frame(FRAME_WIDTH, FRAME_HEIGHT, frame_index)
        people = [
            detection
            for detection in detector.detect(frame, frame_index)
            if detection.class_name == "person"
        ]

        assert people
        for person in people:
            person_crop = _crop(frame, person)
            background = _surrounding_color(frame, person)
            distance_from_background = np.linalg.norm(
                person_crop.astype(np.float32) - background,
                axis=2,
            )

            # A rendered body must occupy a meaningful part of the detection box.
            # This deliberately does not prescribe its exact shape, position, or color.
            assert (distance_from_background > 45).mean() > 0.18
            assert (_colorfulness(person_crop) > 40).mean() > 0.04


def test_positive_ppe_is_visually_distinct_inside_mock_ppe_boxes() -> None:
    frame_index = 12
    frame = _synthetic_frame(FRAME_WIDTH, FRAME_HEIGHT, frame_index)
    detections = MockDetector().detect(frame, frame_index)
    ppe_detections = [
        detection for detection in detections if detection.class_name in {"helmet", "vest"}
    ]

    assert {detection.class_name for detection in ppe_detections} == {"helmet", "vest"}
    for ppe in ppe_detections:
        ppe_crop = _crop(frame, ppe)
        nearby_color = _surrounding_color(frame, ppe)
        distance_from_surroundings = np.linalg.norm(
            ppe_crop.astype(np.float32) - nearby_color,
            axis=2,
        )

        # PPE should read as an actual high-visibility item, not merely inherit a
        # uniformly dark background within a correctly positioned detection box.
        assert (_colorfulness(ppe_crop) > 50).mean() > 0.25
        assert (distance_from_surroundings > 55).mean() > 0.25
