from __future__ import annotations

from typing import Any

from src.detection.mock_detector import mock_detections_for_frame

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - environment verification covers normal use
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


def render_synthetic_frame(width: int, height: int, frame_index: int) -> Any:
    """Render a visible industrial demo scene aligned with ``MockDetector`` output."""

    if cv2 is None or np is None:
        raise RuntimeError("OpenCV and NumPy are required to generate a synthetic frame")
    if width < 160 or height < 120:
        raise ValueError("Synthetic frames must be at least 160x120 pixels")

    frame = _factory_background(width, height)
    _draw_camera_zones(frame)

    detections = mock_detections_for_frame(width, height, frame_index)
    ppe_by_worker: dict[str, set[str]] = {}
    for detection in detections:
        hint = detection.metadata.get("track_hint")
        if isinstance(hint, str):
            ppe_by_worker.setdefault(hint, set()).add(detection.class_name)

    for detection in detections:
        if detection.class_name == "person":
            worker = str(detection.metadata.get("mock_worker", "?"))
            _draw_worker(
                frame,
                detection.bbox,
                worker,
                has_helmet="helmet" in ppe_by_worker.get(worker, set()),
                has_vest="vest" in ppe_by_worker.get(worker, set()),
            )
        elif detection.class_name == "forklift":
            _draw_forklift(frame, detection.bbox, frame_index)

    _draw_title_panel(frame, frame_index)
    return frame


def _factory_background(width: int, height: int):
    if np is None or cv2 is None:  # pragma: no cover - guarded by public renderer
        raise RuntimeError("OpenCV and NumPy are required")

    frame = np.empty((height, width, 3), dtype=np.uint8)
    wall_end = int(height * 0.70)
    wall_gradient = np.linspace(0, 18, wall_end, dtype=np.uint8)[:, None]
    frame[:wall_end, :, 0] = 62 + wall_gradient
    frame[:wall_end, :, 1] = 68 + wall_gradient
    frame[:wall_end, :, 2] = 76 + wall_gradient
    floor_gradient = np.linspace(0, 24, height - wall_end, dtype=np.uint8)[:, None]
    frame[wall_end:, :, 0] = 52 + floor_gradient
    frame[wall_end:, :, 1] = 58 + floor_gradient
    frame[wall_end:, :, 2] = 63 + floor_gradient

    cv2.rectangle(frame, (0, 0), (width, int(height * 0.12)), (31, 38, 47), -1)
    for x_ratio in (0.08, 0.42, 0.76):
        x = int(width * x_ratio)
        cv2.rectangle(
            frame,
            (x, int(height * 0.12)),
            (x + max(12, width // 85), wall_end),
            (42, 49, 57),
            -1,
        )
    for x_ratio in (0.17, 0.5, 0.83):
        x1 = int(width * x_ratio)
        x2 = min(width - 8, x1 + int(width * 0.13))
        cv2.rectangle(
            frame,
            (x1, int(height * 0.145)),
            (x2, int(height * 0.19)),
            (205, 218, 224),
            -1,
        )
        cv2.rectangle(
            frame,
            (x1 + 4, int(height * 0.19)),
            (x2 - 4, int(height * 0.205)),
            (104, 119, 132),
            -1,
        )

    horizon = int(height * 0.70)
    cv2.line(frame, (0, horizon), (width, horizon), (115, 126, 134), 3)
    for x in range(-width // 2, width + width // 2, max(90, width // 9)):
        cv2.line(frame, (width // 2, horizon), (x, height), (91, 101, 108), 1)
    for ratio in (0.78, 0.88, 0.96):
        y = int(height * ratio)
        cv2.line(frame, (0, y), (width, y), (91, 101, 108), 1)

    cv2.rectangle(
        frame,
        (int(width * 0.84), int(height * 0.34)),
        (int(width * 0.96), int(height * 0.62)),
        (74, 83, 91),
        -1,
    )
    for shelf in (0.39, 0.49, 0.59):
        y = int(height * shelf)
        cv2.line(
            frame,
            (int(width * 0.84), y),
            (int(width * 0.96), y),
            (145, 157, 166),
            3,
        )
    return frame


def _draw_camera_zones(frame: Any) -> None:
    if cv2 is None:
        return
    height, width = frame.shape[:2]
    overlay = frame.copy()
    restricted = (int(width * 0.078), int(height * 0.278), int(width * 0.391), int(height * 0.833))
    lane = (int(width * 0.469), int(height * 0.208), int(width * 0.859), int(height * 0.972))
    cv2.rectangle(overlay, restricted[:2], restricted[2:], (46, 65, 128), -1)
    cv2.rectangle(overlay, lane[:2], lane[2:], (46, 101, 121), -1)
    cv2.addWeighted(overlay, 0.20, frame, 0.80, 0, frame)
    cv2.rectangle(frame, restricted[:2], restricted[2:], (82, 104, 210), 2)
    cv2.rectangle(frame, lane[:2], lane[2:], (72, 177, 222), 2)
    _put_label(frame, "RESTRICTED LOADING AREA", (restricted[0] + 10, restricted[1] + 25), 0.45)
    _put_label(frame, "FORKLIFT LANE", (lane[0] + 10, lane[1] + 25), 0.45)


def _draw_worker(
    frame: Any,
    bbox: list[int],
    worker: str,
    *,
    has_helmet: bool,
    has_vest: bool,
) -> None:
    if cv2 is None:
        return
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    center_x = (x1 + x2) // 2
    skin = (113, 167, 207)
    uniform = (151, 91, 48) if worker == "A" else (123, 78, 43)
    outline = (29, 36, 42)

    cv2.ellipse(
        frame,
        (center_x, y2 - max(2, height // 55)),
        (max(10, width // 3), max(4, height // 35)),
        0,
        0,
        360,
        (39, 45, 49),
        -1,
    )
    head_center = (center_x, y1 + int(height * 0.145))
    head_radius = max(7, int(width * 0.115))
    cv2.circle(frame, head_center, head_radius, skin, -1, cv2.LINE_AA)
    cv2.circle(frame, head_center, head_radius, outline, 2, cv2.LINE_AA)

    torso = [
        (x1 + int(width * 0.28), y1 + int(height * 0.27)),
        (x2 - int(width * 0.28), y1 + int(height * 0.27)),
        (x2 - int(width * 0.20), y1 + int(height * 0.64)),
        (x1 + int(width * 0.20), y1 + int(height * 0.64)),
    ]
    if np is not None:
        cv2.fillConvexPoly(frame, np.asarray(torso, dtype=np.int32), uniform)
        cv2.polylines(frame, [np.asarray(torso, dtype=np.int32)], True, outline, 2)

    shoulder_y = y1 + int(height * 0.32)
    hand_y = y1 + int(height * 0.61)
    cv2.line(
        frame,
        (x1 + int(width * 0.29), shoulder_y),
        (x1 + int(width * 0.12), hand_y),
        uniform,
        max(7, width // 13),
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        (x2 - int(width * 0.29), shoulder_y),
        (x2 - int(width * 0.12), hand_y),
        uniform,
        max(7, width // 13),
        cv2.LINE_AA,
    )
    cv2.circle(frame, (x1 + int(width * 0.12), hand_y), max(4, width // 25), skin, -1)
    cv2.circle(frame, (x2 - int(width * 0.12), hand_y), max(4, width // 25), skin, -1)

    hip_y = y1 + int(height * 0.63)
    ankle_y = y1 + int(height * 0.94)
    cv2.line(
        frame,
        (center_x - int(width * 0.13), hip_y),
        (center_x - int(width * 0.18), ankle_y),
        (78, 67, 58),
        max(9, width // 10),
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        (center_x + int(width * 0.13), hip_y),
        (center_x + int(width * 0.18), ankle_y),
        (78, 67, 58),
        max(9, width // 10),
        cv2.LINE_AA,
    )
    boot_width = max(14, width // 6)
    cv2.line(
        frame,
        (center_x - int(width * 0.18), ankle_y),
        (center_x - int(width * 0.18) + boot_width, ankle_y),
        (30, 35, 39),
        max(7, width // 13),
        cv2.LINE_AA,
    )
    cv2.line(
        frame,
        (center_x + int(width * 0.18), ankle_y),
        (center_x + int(width * 0.18) + boot_width, ankle_y),
        (30, 35, 39),
        max(7, width // 13),
        cv2.LINE_AA,
    )

    if has_vest:
        vest_x1 = x1 + int(width * 0.24)
        vest_x2 = x2 - int(width * 0.24)
        vest_y1 = y1 + int(height * 0.29)
        vest_y2 = y1 + int(height * 0.60)
        cv2.rectangle(frame, (vest_x1, vest_y1), (vest_x2, vest_y2), (45, 196, 235), -1)
        cv2.rectangle(frame, (vest_x1, vest_y1), (vest_x2, vest_y2), (33, 92, 111), 2)
        cv2.line(
            frame,
            (vest_x1, vest_y1 + (vest_y2 - vest_y1) // 2),
            (vest_x2, vest_y1 + (vest_y2 - vest_y1) // 2),
            (225, 239, 243),
            max(2, height // 110),
        )

    if has_helmet:
        helmet_y = y1 + int(height * 0.09)
        cv2.ellipse(
            frame,
            (center_x, helmet_y),
            (max(10, int(width * 0.24)), max(6, int(height * 0.065))),
            0,
            180,
            360,
            (48, 198, 246),
            -1,
            cv2.LINE_AA,
        )
        cv2.line(
            frame,
            (center_x - int(width * 0.27), helmet_y),
            (center_x + int(width * 0.27), helmet_y),
            (35, 112, 151),
            max(3, height // 100),
            cv2.LINE_AA,
        )

    badge_color = (67, 210, 255) if worker == "A" else (113, 229, 162)
    cv2.rectangle(
        frame,
        (x1 + int(width * 0.36), y1 + int(height * 0.66)),
        (x2 - int(width * 0.36), y1 + int(height * 0.73)),
        badge_color,
        -1,
    )
    _put_label(frame, f"WORKER {worker}", (x1 + 4, y2 - 8), 0.42)


def _draw_forklift(frame: Any, bbox: list[int], frame_index: int) -> None:
    if cv2 is None:
        return
    x1, y1, x2, y2 = bbox
    width = x2 - x1
    height = y2 - y1
    yellow = (42, 184, 236)
    dark = (31, 39, 45)
    body_top = y1 + int(height * 0.43)
    cv2.rectangle(frame, (x1 + int(width * 0.18), body_top), (x2, y2 - 12), yellow, -1)
    cv2.rectangle(
        frame,
        (x1 + int(width * 0.52), y1 + int(height * 0.08)),
        (x2 - int(width * 0.10), body_top),
        yellow,
        max(5, width // 30),
    )
    cv2.rectangle(
        frame,
        (x1 + int(width * 0.57), y1 + int(height * 0.14)),
        (x2 - int(width * 0.15), body_top - 6),
        (123, 163, 184),
        -1,
    )
    mast_x = x1 + int(width * 0.12)
    cv2.line(frame, (mast_x, y1), (mast_x, y2 - 8), dark, max(6, width // 32))
    cv2.line(frame, (mast_x + 12, y1), (mast_x + 12, y2 - 8), dark, max(4, width // 45))
    fork_y = y2 - max(5, height // 20)
    cv2.line(frame, (x1, fork_y), (x1 + int(width * 0.38), fork_y), dark, max(5, width // 40))
    for wheel_x in (x1 + int(width * 0.32), x2 - int(width * 0.19)):
        cv2.circle(frame, (wheel_x, y2 - 5), max(11, height // 8), dark, -1, cv2.LINE_AA)
        cv2.circle(frame, (wheel_x, y2 - 5), max(4, height // 19), (119, 131, 139), -1)
    beacon = (x2 - int(width * 0.18), y1 + int(height * 0.04))
    beacon_color = (47, 85, 255) if frame_index % 8 < 4 else (68, 127, 239)
    cv2.circle(frame, beacon, max(5, height // 22), beacon_color, -1, cv2.LINE_AA)
    _put_label(frame, "FORKLIFT", (x1 + int(width * 0.34), body_top + 28), 0.5, dark)


def _draw_title_panel(frame: Any, frame_index: int) -> None:
    if cv2 is None:
        return
    height, width = frame.shape[:2]
    panel_height = max(78, int(height * 0.125))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (22, 28, 35), -1)
    cv2.addWeighted(overlay, 0.93, frame, 0.07, 0, frame)
    scale = max(0.58, min(1.0, width / 1280))
    text_x = max(128, int(width * 0.20))
    cv2.putText(
        frame,
        "SYNTHETIC INDUSTRIAL SAFETY DEMO",
        (text_x, int(panel_height * 0.43)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (235, 242, 246),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        "Worker A: missing vest  |  Worker B: helmet + vest  |  Forklift enters at 2.0s",
        (text_x, int(panel_height * 0.76)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.36, scale * 0.58),
        (130, 206, 240),
        1,
        cv2.LINE_AA,
    )
    label = f"FRAME {frame_index:02d}  /  NOT REAL CAMERA FOOTAGE"
    text_width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)[0][0]
    cv2.putText(
        frame,
        label,
        (max(12, width - text_width - 24), height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (224, 232, 237),
        1,
        cv2.LINE_AA,
    )


def _put_label(
    frame: Any,
    text: str,
    origin: tuple[int, int],
    scale: float,
    color: tuple[int, int, int] = (225, 236, 242),
) -> None:
    if cv2 is None:
        return
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )
