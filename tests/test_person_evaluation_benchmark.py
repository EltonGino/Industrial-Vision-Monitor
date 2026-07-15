from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from src.detection.base import Detection
from src.evaluation.benchmark import person_benchmark_markdown, run_person_benchmark
from src.evaluation.config import PersonEvaluationConfig
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)
from src.evaluation.runner import LoadedEvaluationFrame


@dataclass
class FakeClock:
    value: float = 0.0

    def now(self) -> float:
        return self.value


class FakeDetector:
    def __init__(self, preset: str, clock: FakeClock) -> None:
        self.preset = preset
        self.clock = clock
        self.config = {"preset": preset, "effective": True}

    def detect(self, _: object, frame_index: int) -> list[Detection]:
        durations = {"fast": 0.01, "balanced": 0.02, "accuracy": 0.03, "baseline": 0.04}
        self.clock.value += durations[self.preset]
        if self.preset not in {"accuracy", "baseline"}:
            return []
        return [Detection("person", 0.9, [0, 0, 20, 40], {"frame": frame_index})]


def _loaded_manifest(status: AnnotationStatus) -> tuple[PersonEvaluationManifest, tuple]:
    entry = PersonEvaluationFrame(
        frame_id="frame",
        source_video="video.mp4",
        frame_index=0,
        annotation_status=status,
        person_boxes=(PersonBox(0, 0, 20, 40),) if status is AnnotationStatus.COMPLETE else (),
        width=100,
        height=100,
    )
    manifest = PersonEvaluationManifest(name="benchmark", frames=(entry,))
    loaded = (LoadedEvaluationFrame(entry, np.zeros((100, 100, 3), dtype=np.uint8)),)
    return manifest, loaded


def test_benchmark_recommends_slower_preset_only_for_higher_measured_recall() -> None:
    clock = FakeClock()
    manifest, loaded = _loaded_manifest(AnnotationStatus.COMPLETE)

    report = run_person_benchmark(
        manifest=manifest,
        loaded_frames=loaded,
        detector_factory=lambda preset: FakeDetector(preset, clock),
        presets=("fast", "balanced", "accuracy", "baseline"),
        config=PersonEvaluationConfig(),
        warmup_frames=1,
        repetitions=2,
        timer=clock.now,
    )

    by_preset = {result.preset: result for result in report.presets}
    assert by_preset["fast"].average_inference_ms == pytest.approx(10.0)
    assert by_preset["fast"].false_negatives == 1
    assert by_preset["accuracy"].recall == 1.0
    assert by_preset["accuracy"].false_negatives == 0
    assert report.evaluated_frames == 1
    assert report.accuracy_frames == 1
    assert report.recommended_preset == "accuracy"
    assert "recall improved" in report.recommendation_reason
    markdown = person_benchmark_markdown(report)
    assert "Frames with complete manual annotations: 1" in markdown
    assert '"preset": "accuracy"' in markdown


def test_speed_only_benchmark_keeps_fastest_preset() -> None:
    clock = FakeClock()
    manifest, loaded = _loaded_manifest(AnnotationStatus.DRAFT)

    report = run_person_benchmark(
        manifest=manifest,
        loaded_frames=loaded,
        detector_factory=lambda preset: FakeDetector(preset, clock),
        presets=("fast", "accuracy"),
        config=PersonEvaluationConfig(),
        warmup_frames=0,
        repetitions=1,
        timer=clock.now,
    )

    assert report.recommended_preset == "fast"
    assert report.accuracy_frames == 0
    assert all(result.recall is None for result in report.presets)
    assert all(result.false_negatives is None for result in report.presets)
