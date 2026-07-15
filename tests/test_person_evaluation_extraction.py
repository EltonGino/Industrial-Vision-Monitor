from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.extraction import extract_person_evaluation_frames
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)


class FakeCapture:
    def __init__(self) -> None:
        self.frame_index = 0
        self.released = False

    def isOpened(self) -> bool:
        return True

    def set(self, _: int, value: int) -> None:
        self.frame_index = int(value)

    def read(self) -> tuple[bool, np.ndarray]:
        frame = np.full((60, 80, 3), self.frame_index, dtype=np.uint8)
        return True, frame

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


def test_extractor_creates_empty_drafts_and_never_invents_annotations(tmp_path: Path) -> None:
    source = tmp_path / "raw" / "camera.mp4"
    source.parent.mkdir()
    source.write_bytes(b"placeholder")
    manifest_path = tmp_path / "annotations" / "person.json"
    images_dir = tmp_path / "annotations" / "frames"
    fake_cv2 = FakeCv2()

    summary = extract_person_evaluation_frames(
        source_video=source,
        frame_indexes=[5, 1, 5],
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        cv2_module=fake_cv2,
    )
    manifest = PersonEvaluationManifest.load(manifest_path)

    assert summary.created_drafts == 2
    assert summary.existing_entries == 0
    assert [frame.frame_index for frame in manifest.frames] == [1, 5]
    assert all(frame.annotation_status is AnnotationStatus.DRAFT for frame in manifest.frames)
    assert all(frame.person_boxes == () for frame in manifest.frames)
    assert all(frame.width == 80 and frame.height == 60 for frame in manifest.frames)
    assert all(
        frame.image_path and (tmp_path / frame.image_path).is_file() for frame in manifest.frames
    )
    assert fake_cv2.capture.released

    second = extract_person_evaluation_frames(
        source_video=source,
        frame_indexes=[1, 5],
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        cv2_module=FakeCv2(),
    )
    assert second.created_drafts == 0
    assert second.existing_entries == 2


def test_overwrite_refreshes_image_without_erasing_manual_boxes(tmp_path: Path) -> None:
    source = tmp_path / "camera.mp4"
    source.write_bytes(b"placeholder")
    manifest_path = tmp_path / "person.json"
    images_dir = tmp_path / "frames"
    extract_person_evaluation_frames(
        source_video=source,
        frame_indexes=[3],
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        cv2_module=FakeCv2(),
    )
    draft = PersonEvaluationManifest.load(manifest_path).frames[0]
    complete = PersonEvaluationFrame(
        frame_id=draft.frame_id,
        source_video=draft.source_video,
        frame_index=draft.frame_index,
        annotation_status=AnnotationStatus.COMPLETE,
        person_boxes=(PersonBox(1, 1, 20, 30),),
        image_path=draft.image_path,
        width=draft.width,
        height=draft.height,
    )
    PersonEvaluationManifest(name="manual", frames=(complete,)).save(manifest_path)

    summary = extract_person_evaluation_frames(
        source_video=source,
        frame_indexes=[3],
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=tmp_path,
        overwrite_images=True,
        cv2_module=FakeCv2(),
    )
    refreshed = PersonEvaluationManifest.load(manifest_path).frames[0]

    assert summary.created_drafts == 0
    assert summary.existing_entries == 1
    assert refreshed.annotation_status is AnnotationStatus.COMPLETE
    assert refreshed.person_boxes == (PersonBox(1, 1, 20, 30),)
