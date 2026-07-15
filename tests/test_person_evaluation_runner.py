from __future__ import annotations

import numpy as np
import pytest

from src.detection.base import Detection
from src.evaluation.config import PersonEvaluationConfig
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)
from src.evaluation.runner import (
    LoadedEvaluationFrame,
    load_evaluation_frames,
    run_person_evaluation,
)


class FakePersonDetector:
    def __init__(self) -> None:
        self.config = {"preset": "fake", "confidence_threshold": 0.25}
        self.calls = 0

    def detect(self, _: object, frame_index: int) -> list[Detection]:
        self.calls += 1
        return [
            Detection("person", 0.9, [10, 10, 30, 60], {"frame": frame_index}),
            Detection("helmet", 0.8, [10, 10, 30, 20]),
        ]


class MismatchedFrameLoader:
    @staticmethod
    def load(_: PersonEvaluationFrame) -> np.ndarray:
        return np.zeros((80, 100, 3), dtype=np.uint8)


def _frame(status: AnnotationStatus) -> PersonEvaluationFrame:
    return PersonEvaluationFrame(
        frame_id="frame",
        source_video="video.mp4",
        frame_index=4,
        annotation_status=status,
        person_boxes=(PersonBox(10, 10, 30, 60),) if status is AnnotationStatus.COMPLETE else (),
        width=100,
        height=100,
    )


def test_runner_uses_fake_detector_and_records_effective_config() -> None:
    entry = _frame(AnnotationStatus.COMPLETE)
    manifest = PersonEvaluationManifest(name="runner", frames=(entry,))
    loaded = LoadedEvaluationFrame(entry, np.zeros((100, 100, 3), dtype=np.uint8))
    detector = FakePersonDetector()

    report = run_person_evaluation(
        manifest=manifest,
        loaded_frames=(loaded,),
        detector=detector,
        config=PersonEvaluationConfig(),
    )

    assert detector.calls == 1
    assert report.counts.true_positives == 1
    assert report.counts.false_positives == 0
    assert report.effective_config == {
        "confidence_threshold": 0.25,
        "preset": "fake",
    }


def test_runner_refuses_draft_before_calling_detector() -> None:
    entry = _frame(AnnotationStatus.DRAFT)
    manifest = PersonEvaluationManifest(name="draft", frames=(entry,))
    loaded = LoadedEvaluationFrame(entry, np.zeros((100, 100, 3), dtype=np.uint8))
    detector = FakePersonDetector()

    with pytest.raises(ValueError, match="before running model inference"):
        run_person_evaluation(
            manifest=manifest,
            loaded_frames=(loaded,),
            detector=detector,
            config=PersonEvaluationConfig(),
        )

    assert detector.calls == 0


def test_frame_loader_rejects_dimensions_that_do_not_match_manifest() -> None:
    entry = _frame(AnnotationStatus.COMPLETE)
    manifest = PersonEvaluationManifest(name="dimensions", frames=(entry,))

    with pytest.raises(ValueError, match="do not match manifest dimensions"):
        load_evaluation_frames(manifest, MismatchedFrameLoader())  # type: ignore[arg-type]
