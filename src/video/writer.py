from __future__ import annotations

from pathlib import Path

try:
    import cv2
except ImportError:  # pragma: no cover - exercised only without optional dependency
    cv2 = None  # type: ignore[assignment]


def create_video_writer(path: Path, fps: float, width: int, height: int):
    if cv2 is None:
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)

    # H.264/AVC is required for MP4 playback in the browser dashboard. Do not
    # silently emit MPEG-4 Part 2: Chromium rejects it while still presenting a
    # black video element, which makes a valid result look empty.
    codec = "avc1" if path.suffix.casefold() == ".mp4" else "mp4v"
    fourcc = cv2.VideoWriter_fourcc(*codec)
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if writer.isOpened():
        return writer
    writer.release()
    path.unlink(missing_ok=True)
    return None
