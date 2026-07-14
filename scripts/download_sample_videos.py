from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

from src.video.synthetic_scene import render_synthetic_frame  # noqa: E402
from src.video.writer import create_video_writer  # noqa: E402

SAMPLE_PATH = ROOT / "data/raw/sample.mp4"
SAMPLE_VERSION_PATH = ROOT / "data/raw/.sample_version"
SAMPLE_VERSION = "3-visible-workers-h264"


def main() -> int:
    current_version = (
        SAMPLE_VERSION_PATH.read_text(encoding="utf-8").strip()
        if SAMPLE_VERSION_PATH.is_file()
        else None
    )
    if (
        SAMPLE_PATH.is_file()
        and SAMPLE_PATH.stat().st_size > 0
        and current_version == SAMPLE_VERSION
    ):
        print(f"Sample video already exists: {SAMPLE_PATH.relative_to(ROOT)}")
        return 0

    if cv2 is None:
        print("OpenCV is required to generate the local sample video. Run make setup first.")
        return 1

    SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    width, height, fps, frames = 1280, 720, 12.0, 72
    temporary_path = SAMPLE_PATH.with_name("sample.tmp.mp4")
    writer = create_video_writer(temporary_path, fps, width, height)
    if writer is None:
        print(f"Could not open video writer for {SAMPLE_PATH}")
        return 1

    generation_error: Exception | None = None
    try:
        for frame_index in range(frames):
            frame = render_synthetic_frame(width, height, frame_index)
            writer.write(frame)
    except Exception as exc:
        generation_error = exc
    finally:
        writer.release()

    if generation_error is not None:
        temporary_path.unlink(missing_ok=True)
        print(
            "Could not generate the local sample video: "
            f"{type(generation_error).__name__}: {generation_error}"
        )
        return 1

    if not temporary_path.is_file() or temporary_path.stat().st_size == 0:
        temporary_path.unlink(missing_ok=True)
        print(f"Generated sample video is empty: {temporary_path}")
        return 1
    temporary_path.replace(SAMPLE_PATH)
    SAMPLE_VERSION_PATH.write_text(f"{SAMPLE_VERSION}\n", encoding="utf-8")
    print(f"Generated local sample video: {SAMPLE_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
