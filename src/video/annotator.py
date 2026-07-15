from __future__ import annotations

from src.detection.base import Detection
from src.ppe.profile import PPEStatus, WorkerProfile
from src.rules.proximity import VEHICLE_CLASSES
from src.rules.zones import ZoneDefinition
from src.tracking.base import Track, TrackState

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - exercised only without optional dependency
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


STATUS_COLORS = {
    PPEStatus.PRESENT: (58, 184, 118),
    PPEStatus.MISSING: (60, 76, 231),
    PPEStatus.UNKNOWN: (176, 166, 125),
}


def annotate_frame(
    frame,
    *,
    frame_index: int,
    tracks: list[Track],
    profiles: dict[int, WorkerProfile],
    detections: list[Detection],
    zones: list[ZoneDefinition] | None = None,
    processing_fps: float | None = None,
    diagnostics_enabled: bool = False,
    small_person_height_px: int = 64,
):
    if cv2 is None or frame is None:
        return frame

    if zones and np is not None:
        for zone in zones:
            points = np.asarray(zone.polygon, dtype=np.int32).reshape((-1, 1, 2))
            color = (58, 76, 231) if zone.zone_type == "restricted" else (36, 170, 232)
            cv2.polylines(frame, [points], isClosed=True, color=color, thickness=2)
            label_point = tuple(points[0][0])
            cv2.putText(
                frame,
                f"{zone.name} ({zone.zone_type})",
                (int(label_point[0]), max(18, int(label_point[1]) - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

    for detection in detections:
        if detection.class_name == "person":
            if diagnostics_enabled:
                x1, y1, x2, y2 = detection.bbox
                source = str(
                    detection.metadata.get("source_kind")
                    or detection.metadata.get("source")
                    or "unknown"
                )
                small = " SMALL" if y2 - y1 < small_person_height_px else ""
                cv2.rectangle(frame, (x1, y1), (x2, y2), (214, 150, 64), 1)
                cv2.putText(
                    frame,
                    f"person {detection.confidence:.2f} {source}{small}",
                    (x1, min(frame.shape[0] - 6, y2 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (220, 205, 170),
                    1,
                    cv2.LINE_AA,
                )
            continue
        x1, y1, x2, y2 = detection.bbox
        box_color = (47, 154, 247) if detection.class_name in VEHICLE_CLASSES else (72, 187, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        cv2.putText(
            frame,
            f"{detection.class_name} {detection.confidence:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 235, 245),
            1,
            cv2.LINE_AA,
        )

    for track in tracks:
        x1, y1, x2, y2 = track.bbox
        profile = profiles.get(track.track_id)
        is_tentative = track.state is TrackState.TENTATIVE
        is_confirmed = track.state is TrackState.CONFIRMED
        track_color = (
            (56, 171, 245) if is_tentative else (47, 218, 163) if is_confirmed else (150, 150, 150)
        )
        line_width = 2 if is_confirmed else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), track_color, line_width)
        state_label = "Tentative" if is_tentative else "Worker" if is_confirmed else "Expired"
        confidence_label = f" {track.confidence:.2f}" if diagnostics_enabled else ""
        small_label = " SMALL" if diagnostics_enabled and y2 - y1 < small_person_height_px else ""
        cv2.putText(
            frame,
            f"{state_label} #{track.track_id}{confidence_label}{small_label}",
            (x1, max(20, y1 - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            track_color if diagnostics_enabled else (240, 245, 248),
            line_width,
            cv2.LINE_AA,
        )
        if profile is not None:
            if len(profile.path_history) > 1 and np is not None:
                path = np.asarray(profile.path_history[-30:], dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(frame, [path], isClosed=False, color=(47, 218, 163), thickness=2)
            y_cursor = y1 + 22
            for item in ("helmet", "vest", "gloves", "boots", "goggles"):
                state = profile.ppe_profile[item]
                color = STATUS_COLORS[state.status]
                label = f"{item.title()}: {state.status.value.upper()}"
                cv2.putText(
                    frame,
                    label,
                    (x1 + 8, y_cursor),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                y_cursor += 18

    cv2.putText(
        frame,
        f"Frame {frame_index}",
        (18, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (240, 245, 248),
        2,
        cv2.LINE_AA,
    )
    if processing_fps is not None:
        cv2.putText(
            frame,
            f"Processing {processing_fps:.1f} FPS",
            (18, 54),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (215, 226, 235),
            1,
            cv2.LINE_AA,
        )
    return frame
