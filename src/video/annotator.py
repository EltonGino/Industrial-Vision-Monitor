from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from src.detection.base import Detection
from src.operator.config import AnnotationMode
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
_ITEMS = ("helmet", "vest", "gloves", "boots", "goggles")


def annotate_frame(
    frame: Any,
    *,
    frame_index: int,
    tracks: list[Track],
    profiles: dict[int, WorkerProfile],
    detections: list[Detection],
    zones: list[ZoneDefinition] | None = None,
    processing_fps: float | None = None,
    diagnostics_enabled: bool = False,
    small_person_height_px: int = 64,
    annotation_mode: AnnotationMode | str = AnnotationMode.OPERATOR,
    show_current_observation: bool = False,
    show_track_conclusion: bool = True,
    show_unverified_items: bool = False,
    max_label_lines: int = 3,
) -> Any:
    """Draw a bounded operator overlay or an explicit diagnostic overlay.

    Detection diagnostics control what data is collected. ``annotation_mode`` controls
    presentation independently, so enabling a diagnostic artifact never makes the normal
    operator video noisy.
    """

    if cv2 is None or frame is None:
        return frame
    mode = AnnotationMode(annotation_mode)
    max_label_lines = max(1, int(max_label_lines))

    _draw_zones(frame, zones or [])
    _draw_detections(
        frame,
        detections,
        mode=mode,
        diagnostics_enabled=diagnostics_enabled,
        small_person_height_px=small_person_height_px,
    )

    occupied_labels: list[tuple[int, int, int, int]] = []
    for track in tracks:
        if mode is AnnotationMode.OPERATOR and track.state is not TrackState.CONFIRMED:
            continue
        profile = profiles.get(track.track_id)
        lines, color = _track_label(
            track,
            profile,
            mode=mode,
            diagnostics_enabled=diagnostics_enabled,
            small_person_height_px=small_person_height_px,
            show_current_observation=show_current_observation,
            show_track_conclusion=show_track_conclusion,
            show_unverified_items=show_unverified_items,
        )
        lines = lines[:max_label_lines] if mode is AnnotationMode.OPERATOR else lines
        _draw_track_box(frame, track, color)
        if mode is AnnotationMode.DIAGNOSTIC and profile is not None:
            _draw_path(frame, profile)
        _draw_label_panel(frame, track.bbox, lines, color, occupied_labels)

    _draw_frame_status(frame, frame_index, processing_fps)
    return frame


def _draw_zones(frame: Any, zones: Iterable[ZoneDefinition]) -> None:
    if np is None:
        return
    for zone in zones:
        points = np.asarray(zone.polygon, dtype=np.int32).reshape((-1, 1, 2))
        color = (58, 76, 231) if zone.zone_type == "restricted" else (36, 170, 232)
        cv2.polylines(frame, [points], isClosed=True, color=color, thickness=2)
        label_point = tuple(points[0][0])
        _put_clamped_text(
            frame,
            f"{zone.name} ({zone.zone_type})",
            int(label_point[0]),
            max(18, int(label_point[1]) - 8),
            color=color,
            scale=0.48,
        )


def _draw_detections(
    frame: Any,
    detections: Iterable[Detection],
    *,
    mode: AnnotationMode,
    diagnostics_enabled: bool,
    small_person_height_px: int,
) -> None:
    for detection in detections:
        if detection.class_name == "person":
            if mode is AnnotationMode.DIAGNOSTIC and diagnostics_enabled:
                x1, y1, x2, y2 = detection.bbox
                source = str(
                    detection.metadata.get("source_kind")
                    or detection.metadata.get("source")
                    or "unknown"
                )
                small = " SMALL" if y2 - y1 < small_person_height_px else ""
                cv2.rectangle(frame, (x1, y1), (x2, y2), (214, 150, 64), 1)
                _put_clamped_text(
                    frame,
                    f"person {detection.confidence:.2f} {source}{small}",
                    x1,
                    min(frame.shape[0] - 6, y2 + 16),
                    color=(220, 205, 170),
                    scale=0.4,
                )
            continue
        is_vehicle = detection.class_name in VEHICLE_CLASSES
        if mode is AnnotationMode.OPERATOR and not is_vehicle:
            continue
        x1, y1, x2, y2 = detection.bbox
        box_color = (47, 154, 247) if is_vehicle else (72, 187, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)
        label = detection.class_name
        if mode is AnnotationMode.DIAGNOSTIC:
            label += f" {detection.confidence:.2f}"
        _put_clamped_text(
            frame,
            label,
            x1,
            max(18, y1 - 6),
            color=(220, 235, 245),
            scale=0.45,
        )


def _track_label(
    track: Track,
    profile: WorkerProfile | None,
    *,
    mode: AnnotationMode,
    diagnostics_enabled: bool,
    small_person_height_px: int,
    show_current_observation: bool,
    show_track_conclusion: bool,
    show_unverified_items: bool,
) -> tuple[list[str], tuple[int, int, int]]:
    is_tentative = track.state is TrackState.TENTATIVE
    is_confirmed = track.state is TrackState.CONFIRMED
    base_color = (
        (56, 171, 245) if is_tentative else (47, 218, 163) if is_confirmed else (150, 150, 150)
    )
    state_label = "Tentative" if is_tentative else "Worker" if is_confirmed else "Expired"
    if mode is AnnotationMode.DIAGNOSTIC:
        confidence = f" {track.confidence:.2f}" if diagnostics_enabled else ""
        small = " SMALL" if track.bbox[3] - track.bbox[1] < small_person_height_px else ""
        lines = [f"{state_label} #{track.track_id}{confidence}{small}"]
        if profile is None:
            return lines, base_color
        for item in _ITEMS:
            state = profile.ppe_profile[item]
            observation = getattr(state, "current_observation", None)
            conclusion = getattr(state, "track_conclusion", None)
            observed = _status_text(getattr(observation, "status", None))
            concluded = _status_text(
                getattr(conclusion, "status", None) or getattr(state, "status", None)
            )
            evidence = getattr(state, "evidence", None)
            evaluable = getattr(evidence, "evaluable_frames", None)
            missing = getattr(evidence, "missing_frames", None)
            counts = f" {missing}/{evaluable}" if None not in (missing, evaluable) else ""
            lines.append(f"{item}: obs={observed} conclusion={concluded}{counts}")
        return lines, base_color

    lines = [f"Worker #{track.track_id}"]
    if profile is None:
        lines.append("No confirmed violation")
        return lines, base_color
    missing_items = [
        item
        for item in _ITEMS
        if _conclusion_status(profile.ppe_profile[item]) is PPEStatus.MISSING
    ]
    if show_track_conclusion and missing_items:
        lines.append("MISSING " + ", ".join(item.upper() for item in missing_items))
        if show_current_observation and any(
            _observation_is_unknown(profile.ppe_profile[item]) for item in missing_items
        ):
            lines.append("Not currently verified")
        return lines, STATUS_COLORS[PPEStatus.MISSING]
    lines.append("No confirmed violation")
    if show_unverified_items:
        unknown = [
            item
            for item in _ITEMS
            if _conclusion_status(profile.ppe_profile[item]) is PPEStatus.UNKNOWN
        ]
        if unknown:
            lines.append(f"Not verified: {', '.join(unknown)}")
    return lines, base_color


def _conclusion_status(state: Any) -> PPEStatus:
    conclusion = getattr(state, "track_conclusion", None)
    value = getattr(conclusion, "status", None) or getattr(state, "status", PPEStatus.UNKNOWN)
    try:
        return PPEStatus(value)
    except ValueError:
        return PPEStatus.UNKNOWN


def _observation_is_unknown(state: Any) -> bool:
    observation = getattr(state, "current_observation", None)
    if observation is None:
        return False
    return _status_text(getattr(observation, "status", None)) == PPEStatus.UNKNOWN.value


def _status_text(value: Any) -> str:
    if isinstance(value, PPEStatus):
        return value.value
    return str(value or PPEStatus.UNKNOWN.value)


def _draw_track_box(frame: Any, track: Track, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = track.bbox
    thickness = 2 if track.state is TrackState.CONFIRMED else 1
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)


def _draw_path(frame: Any, profile: WorkerProfile) -> None:
    if np is None or len(profile.path_history) <= 1:
        return
    path = np.asarray(profile.path_history[-30:], dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(frame, [path], isClosed=False, color=(47, 218, 163), thickness=2)


def _draw_label_panel(
    frame: Any,
    bbox: list[int],
    lines: list[str],
    color: tuple[int, int, int],
    occupied: list[tuple[int, int, int, int]],
) -> None:
    if not lines:
        return
    height, width = frame.shape[:2]
    scale = 0.48
    thickness = 1
    padding = 5
    line_height = 18
    max_lines = max(1, (height - padding * 2) // line_height)
    lines = lines[:max_lines]
    text_width = max(
        cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] for line in lines
    )
    panel_width = min(width, text_width + padding * 2)
    panel_height = line_height * len(lines) + padding * 2
    x = min(max(0, bbox[0]), max(0, width - panel_width))
    preferred_y = bbox[1] - panel_height - 4
    y = preferred_y if preferred_y >= 0 else min(height - panel_height, bbox[1] + 4)
    y = max(0, y)
    candidate = (x, y, x + panel_width, y + panel_height)
    while any(_rectangles_overlap(candidate, existing) for existing in occupied):
        next_y = candidate[3] + 3
        if next_y + panel_height > height:
            break
        candidate = (x, next_y, x + panel_width, next_y + panel_height)
    x, y, x2, y2 = candidate
    occupied.append(candidate)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x2, y2), (17, 22, 27), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x, y), (x2, y2), color, 1)
    for index, line in enumerate(lines):
        line = _truncate_text_to_width(
            line,
            max_width=max(0, panel_width - padding * 2),
            scale=scale,
            thickness=thickness,
        )
        line_color = color if index == 1 and line.startswith("MISSING") else (242, 245, 248)
        cv2.putText(
            frame,
            line,
            (x + padding, y + padding + 13 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            line_color,
            thickness,
            cv2.LINE_AA,
        )


def _truncate_text_to_width(
    text: str,
    *,
    max_width: int,
    scale: float,
    thickness: int,
) -> str:
    """Fit OpenCV text to a panel without drawing outside the frame."""

    if max_width <= 0:
        return ""
    font = cv2.FONT_HERSHEY_SIMPLEX
    if cv2.getTextSize(text, font, scale, thickness)[0][0] <= max_width:
        return text
    ellipsis = "..."
    if cv2.getTextSize(ellipsis, font, scale, thickness)[0][0] > max_width:
        return ""
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        candidate = text[:middle].rstrip() + ellipsis
        if cv2.getTextSize(candidate, font, scale, thickness)[0][0] <= max_width:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + ellipsis


def _rectangles_overlap(left: tuple[int, int, int, int], right: tuple[int, int, int, int]) -> bool:
    return not (
        left[2] <= right[0] or right[2] <= left[0] or left[3] <= right[1] or right[3] <= left[1]
    )


def _put_clamped_text(
    frame: Any,
    text: str,
    x: int,
    y: int,
    *,
    color: tuple[int, int, int],
    scale: float,
) -> None:
    text_width, text_height = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0]
    x = min(max(0, int(x)), max(0, frame.shape[1] - text_width - 2))
    y = min(max(text_height + 2, int(y)), frame.shape[0] - 2)
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        1,
        cv2.LINE_AA,
    )


def _draw_frame_status(frame: Any, frame_index: int, processing_fps: float | None) -> None:
    _put_clamped_text(
        frame,
        f"Frame {frame_index}",
        18,
        28,
        color=(240, 245, 248),
        scale=0.72,
    )
    if processing_fps is not None:
        _put_clamped_text(
            frame,
            f"Processing {processing_fps:.1f} FPS",
            18,
            54,
            color=(215, 226, 235),
            scale=0.52,
        )
