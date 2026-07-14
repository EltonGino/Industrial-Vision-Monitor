from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

try:
    import cv2
except ImportError:  # pragma: no cover - exercised only without optional dependency
    cv2 = None  # type: ignore[assignment]


def read_video_frames(path: Path) -> Iterator[tuple[int, object]]:
    if cv2 is None:
        raise RuntimeError("OpenCV is required to read video files. Run make setup.")
    if not path.is_file():
        raise FileNotFoundError(f"Video input does not exist: {path}")
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Video input is unreadable or unsupported: {path}")
    frame_index = 0
    try:
        while capture.isOpened():
            ok, frame = capture.read()
            if not ok:
                break
            yield frame_index, frame
            frame_index += 1
    finally:
        capture.release()
