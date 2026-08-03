from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.evaluation.manifest import AnnotationStatus
from src.evaluation.ppe_extraction import extract_ppe_evaluation_frames, sha256_file
from src.evaluation.ppe_manifest import DatasetSplit, PPEEvaluationManifest


class FakeCapture:
    def __init__(self) -> None:
        self.frame_index = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def set(self, _: int, value: int) -> None:
        self.frame_index = int(value)

    def read(self) -> tuple[bool, np.ndarray]:
        return True, np.full((60, 80, 3), self.frame_index, dtype=np.uint8)

    def release(self) -> None:
        self.released = True


class FakeCv2:
    CAP_PROP_POS_FRAMES = 1

    def __init__(self) -> None:
        self.capture = FakeCapture()

    def VideoCapture(self, _: str) -> FakeCapture:  # noqa: N802 - mirrors OpenCV
        return self.capture

    @staticmethod
    def imwrite(path: str, frame: Any) -> bool:
        Path(path).write_bytes(bytes([int(frame[0, 0, 0])]))
        return True


def test_ppe_extractor_creates_hashed_empty_drafts(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "camera.mp4"
    source.parent.mkdir()
    source.write_bytes(b"licensed-video-placeholder")
    manifest_path = tmp_path / "annotations" / "ppe.json"
    images_dir = tmp_path / "evaluation" / "frames"
    fake_cv2 = FakeCv2()

    summary = extract_ppe_evaluation_frames(
        source_video=source,
        frame_indexes=[8, 2, 8],
        split=DatasetSplit.TRAIN,
        group_id="camera-a",
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        cv2_module=fake_cv2,
    )
    manifest = PPEEvaluationManifest.load(manifest_path)

    assert summary.created_drafts == 2
    assert summary.source_sha256 == sha256_file(source)
    assert [frame.frame_index for frame in manifest.frames] == [2, 8]
    assert all(frame.annotation_status is AnnotationStatus.DRAFT for frame in manifest.frames)
    assert all(frame.workers == () and frame.ppe_evidence == () for frame in manifest.frames)
    assert all(frame.split is DatasetSplit.TRAIN for frame in manifest.frames)
    assert all(frame.group_id == "camera-a" for frame in manifest.frames)
    assert all(frame.width == 80 and frame.height == 60 for frame in manifest.frames)
    assert all(
        frame.image_sha256 == sha256_file(tmp_path / frame.image_path) for frame in manifest.frames
    )
    assert fake_cv2.capture.released


def test_duplicate_upload_content_is_not_added_twice_or_allowed_across_splits(
    tmp_path: Path,
) -> None:
    first = tmp_path / "first.mp4"
    duplicate = tmp_path / "duplicate.mp4"
    first.write_bytes(b"identical")
    duplicate.write_bytes(b"identical")
    manifest_path = tmp_path / "ppe.json"
    images_dir = tmp_path / "frames"

    extract_ppe_evaluation_frames(
        source_video=first,
        frame_indexes=[4],
        split=DatasetSplit.VALIDATION,
        group_id="same-camera",
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        cv2_module=FakeCv2(),
    )
    repeated = extract_ppe_evaluation_frames(
        source_video=duplicate,
        frame_indexes=[4],
        split=DatasetSplit.VALIDATION,
        group_id="same-camera",
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        cv2_module=FakeCv2(),
    )

    assert repeated.created_drafts == 0
    assert repeated.existing_entries == 1
    assert len(PPEEvaluationManifest.load(manifest_path).frames) == 1

    with pytest.raises(ValueError, match="already belongs to split"):
        extract_ppe_evaluation_frames(
            source_video=duplicate,
            frame_indexes=[4],
            split=DatasetSplit.TEST,
            group_id="same-camera",
            manifest_path=manifest_path,
            images_dir=images_dir,
            root_dir=tmp_path,
            cv2_module=FakeCv2(),
        )
