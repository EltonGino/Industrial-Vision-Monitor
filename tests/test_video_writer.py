from pathlib import Path

import cv2
import numpy as np

from src.video.writer import create_video_writer


def test_mp4_writer_emits_browser_compatible_h264(tmp_path: Path) -> None:
    output = tmp_path / "browser-compatible.mp4"
    writer = create_video_writer(output, fps=12.0, width=320, height=240)

    assert writer is not None, "The installed OpenCV build must provide an H.264 encoder"
    frame = np.full((240, 320, 3), (40, 120, 220), dtype=np.uint8)
    for _ in range(3):
        writer.write(frame)
    writer.release()

    capture = cv2.VideoCapture(str(output))
    assert capture.isOpened()
    fourcc_value = int(capture.get(cv2.CAP_PROP_FOURCC))
    codec = "".join(chr((fourcc_value >> (8 * index)) & 0xFF) for index in range(4))
    ok, decoded = capture.read()
    capture.release()

    assert codec.casefold() in {"avc1", "avc3", "h264"}
    assert ok and decoded is not None
