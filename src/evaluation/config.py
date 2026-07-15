from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True, slots=True)
class PersonEvaluationConfig:
    manifest_path: str = "data/annotations/person_evaluation.json"
    frames_dir: str = "data/processed/evaluations/person/frames"
    reports_dir: str = "data/processed/evaluations/person"
    iou_threshold: float = 0.5
    small_max_height_ratio: float = 0.15
    medium_max_height_ratio: float = 0.35
    comparison_images: bool = False
    benchmark_presets: tuple[str, ...] = ("baseline", "fast", "balanced", "accuracy")
    benchmark_warmup_frames: int = 1
    benchmark_repetitions: int = 1

    def __post_init__(self) -> None:
        for label, value in {
            "manifest_path": self.manifest_path,
            "frames_dir": self.frames_dir,
            "reports_dir": self.reports_dir,
        }.items():
            if not value.strip():
                raise ValueError(f"{label} must not be empty.")
        if not 0.0 < self.iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be greater than 0 and at most 1.")
        if not 0.0 < self.small_max_height_ratio < self.medium_max_height_ratio <= 1.0:
            raise ValueError("Size thresholds must satisfy 0 < small_max < medium_max <= 1.")
        if not self.benchmark_presets:
            raise ValueError("At least one benchmark preset is required.")
        if any(not value.strip() for value in self.benchmark_presets):
            raise ValueError("Benchmark preset names must not be empty.")
        if len(self.benchmark_presets) != len(set(self.benchmark_presets)):
            raise ValueError("Benchmark preset names must be unique.")
        if self.benchmark_warmup_frames < 0:
            raise ValueError("benchmark_warmup_frames must be non-negative.")
        if self.benchmark_repetitions < 1:
            raise ValueError("benchmark_repetitions must be at least 1.")

    @classmethod
    def from_document(cls, document: object) -> PersonEvaluationConfig:
        if not isinstance(document, dict):
            raise ValueError("Evaluation configuration must be a mapping.")
        evaluation = document.get("evaluation", document)
        if not isinstance(evaluation, dict):
            raise ValueError("The evaluation section must be a mapping.")
        paths = evaluation.get("paths", {})
        size = evaluation.get("person_size", {})
        benchmark = evaluation.get("benchmark", {})
        for name, section in {"paths": paths, "person_size": size, "benchmark": benchmark}.items():
            if not isinstance(section, dict):
                raise ValueError(f"evaluation.{name} must be a mapping.")
        defaults = cls()
        comparison_images = evaluation.get("comparison_images", defaults.comparison_images)
        if not isinstance(comparison_images, bool):
            raise ValueError("evaluation.comparison_images must be true or false.")
        raw_presets = benchmark.get("presets", defaults.benchmark_presets)
        if (
            not isinstance(raw_presets, Sequence)
            or isinstance(raw_presets, str | bytes)
            or any(not isinstance(value, str) for value in raw_presets)
        ):
            raise ValueError("evaluation.benchmark.presets must be a sequence of names.")
        return cls(
            manifest_path=str(paths.get("manifest", defaults.manifest_path)),
            frames_dir=str(paths.get("frames_dir", defaults.frames_dir)),
            reports_dir=str(paths.get("reports_dir", defaults.reports_dir)),
            iou_threshold=float(evaluation.get("iou_threshold", defaults.iou_threshold)),
            small_max_height_ratio=float(
                size.get("small_max_height_ratio", defaults.small_max_height_ratio)
            ),
            medium_max_height_ratio=float(
                size.get("medium_max_height_ratio", defaults.medium_max_height_ratio)
            ),
            comparison_images=comparison_images,
            benchmark_presets=tuple(value.strip() for value in raw_presets),
            benchmark_warmup_frames=int(
                benchmark.get("warmup_frames", defaults.benchmark_warmup_frames)
            ),
            benchmark_repetitions=int(benchmark.get("repetitions", defaults.benchmark_repetitions)),
        )


def load_person_evaluation_config(path: Path) -> PersonEvaluationConfig:
    try:
        document: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Evaluation configuration does not exist: {path}") from exc
    return PersonEvaluationConfig.from_document(document or {})
