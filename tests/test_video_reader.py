from __future__ import annotations

from pathlib import Path

import pytest

from src.video.reader import read_video_frames


def test_video_reader_rejects_missing_input(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="does not exist"):
        next(read_video_frames(tmp_path / "missing.mp4"))


def test_video_reader_rejects_unreadable_input(tmp_path: Path) -> None:
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video", encoding="utf-8")

    with pytest.raises(ValueError, match="unreadable"):
        next(read_video_frames(broken))
