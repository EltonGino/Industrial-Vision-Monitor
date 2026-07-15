from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Protocol

from src.evaluation.config import PersonEvaluationConfig
from src.evaluation.manifest import AnnotationStatus, PersonEvaluationManifest
from src.evaluation.metrics import evaluate_person_predictions
from src.evaluation.runner import (
    LoadedEvaluationFrame,
    PersonDetector,
    detections_to_person_predictions,
)
from src.evaluation.serialization import to_jsonable, write_json_report

PERSON_BENCHMARK_REPORT_VERSION = "1.0"


class PersonDetectorFactory(Protocol):
    def __call__(self, preset: str) -> PersonDetector: ...


@dataclass(frozen=True, slots=True)
class PersonPresetBenchmark:
    preset: str
    evaluated_frames: int
    inference_calls: int
    average_inference_seconds: float
    average_inference_ms: float
    inference_fps: float
    precision: float | None
    recall: float | None
    f1: float | None
    false_negatives: int | None
    effective_config: dict[str, Any]


@dataclass(frozen=True, slots=True)
class PersonBenchmarkReport:
    report_version: str
    manifest_name: str
    evaluated_frames: int
    accuracy_frames: int
    warmup_frames: int
    repetitions: int
    presets: tuple[PersonPresetBenchmark, ...]
    recommended_preset: str
    recommendation_reason: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def run_person_benchmark(
    *,
    manifest: PersonEvaluationManifest,
    loaded_frames: Sequence[LoadedEvaluationFrame],
    detector_factory: PersonDetectorFactory,
    presets: Sequence[str],
    config: PersonEvaluationConfig,
    warmup_frames: int,
    repetitions: int,
    timer: Callable[[], float] = time.perf_counter,
) -> PersonBenchmarkReport:
    """Benchmark inference only and attach accuracy when complete annotations exist."""

    if not loaded_frames:
        raise ValueError("At least one evaluation frame is required for benchmarking.")
    if len(loaded_frames) != len(manifest.frames):
        raise ValueError("Loaded frame count does not match the benchmark manifest.")
    if warmup_frames < 0:
        raise ValueError("warmup_frames must be non-negative.")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1.")
    selected_presets = tuple(str(value) for value in presets)
    if not selected_presets or len(selected_presets) != len(set(selected_presets)):
        raise ValueError("Benchmark presets must be a non-empty unique sequence.")

    complete_entries = tuple(
        entry for entry in manifest.frames if entry.annotation_status is AnnotationStatus.COMPLETE
    )
    complete_manifest = PersonEvaluationManifest(
        name=manifest.name,
        frames=complete_entries,
        schema_version=manifest.schema_version,
        metadata=manifest.metadata,
    )
    loaded_by_id = {value.annotation.frame_id: value for value in loaded_frames}
    manifest_ids = {entry.frame_id for entry in manifest.frames}
    if len(loaded_by_id) != len(loaded_frames) or set(loaded_by_id) != manifest_ids:
        raise ValueError("Loaded benchmark frames must uniquely match every manifest frame ID.")
    results: list[PersonPresetBenchmark] = []

    for preset in selected_presets:
        detector = detector_factory(preset)
        for loaded in loaded_frames[: min(warmup_frames, len(loaded_frames))]:
            detector.detect(loaded.image, loaded.annotation.frame_index)

        total_inference_seconds = 0.0
        inference_calls = 0
        first_pass_predictions: dict[str, tuple] = {}
        for repetition in range(repetitions):
            for loaded in loaded_frames:
                started = timer()
                detections = detector.detect(loaded.image, loaded.annotation.frame_index)
                elapsed = timer() - started
                if not isfinite(elapsed) or elapsed < 0:
                    raise ValueError(
                        "Benchmark timer returned a non-finite or negative inference duration."
                    )
                total_inference_seconds += elapsed
                inference_calls += 1
                if repetition == 0:
                    first_pass_predictions[loaded.annotation.frame_id] = (
                        detections_to_person_predictions(detections)
                    )

        average_seconds = total_inference_seconds / inference_calls
        precision: float | None = None
        recall: float | None = None
        f1: float | None = None
        false_negatives: int | None = None
        if complete_entries:
            accuracy_report = evaluate_person_predictions(
                complete_manifest,
                {
                    entry.frame_id: first_pass_predictions.get(entry.frame_id, ())
                    for entry in complete_entries
                },
                config,
                frame_heights={
                    entry.frame_id: loaded_by_id[entry.frame_id].height
                    for entry in complete_entries
                },
            )
            precision = accuracy_report.counts.precision
            recall = accuracy_report.counts.recall
            f1 = accuracy_report.counts.f1
            false_negatives = accuracy_report.counts.false_negatives

        effective = to_jsonable(getattr(detector, "config", {}))
        if not isinstance(effective, dict):
            effective = {"value": effective}
        results.append(
            PersonPresetBenchmark(
                preset=preset,
                evaluated_frames=len(loaded_frames),
                inference_calls=inference_calls,
                average_inference_seconds=average_seconds,
                average_inference_ms=average_seconds * 1000.0,
                inference_fps=(1.0 / average_seconds if average_seconds > 0.0 else 0.0),
                precision=precision,
                recall=recall,
                f1=f1,
                false_negatives=false_negatives,
                effective_config=effective,
            )
        )

    recommended, reason = _recommend_preset(results)
    return PersonBenchmarkReport(
        report_version=PERSON_BENCHMARK_REPORT_VERSION,
        manifest_name=manifest.name,
        evaluated_frames=len(loaded_frames),
        accuracy_frames=len(complete_entries),
        warmup_frames=min(warmup_frames, len(loaded_frames)),
        repetitions=repetitions,
        presets=tuple(results),
        recommended_preset=recommended.preset,
        recommendation_reason=reason,
    )


def write_person_benchmark_reports(
    report: PersonBenchmarkReport,
    *,
    json_path: Path,
    markdown_path: Path,
) -> None:
    write_json_report(json_path, report.as_dict())
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(person_benchmark_markdown(report), encoding="utf-8")


def person_benchmark_markdown(report: PersonBenchmarkReport) -> str:
    lines = [
        "# Person detection preset benchmark",
        "",
        f"- Manifest: `{report.manifest_name}`",
        f"- Timed frames per repetition: {report.evaluated_frames}",
        f"- Frames with complete manual annotations: {report.accuracy_frames}",
        f"- Warmup frames per preset: {report.warmup_frames}",
        f"- Timed repetitions: {report.repetitions}",
        f"- Recommended preset: `{report.recommended_preset}`",
        f"- Reason: {report.recommendation_reason}",
        "",
        "| Preset | Avg inference (ms) | FPS | Precision | Recall | F1 | False negatives |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in report.presets:
        lines.append(
            f"| {result.preset} | {result.average_inference_ms:.3f} | "
            f"{result.inference_fps:.3f} | {_metric(result.precision)} | "
            f"{_metric(result.recall)} | {_metric(result.f1)} | "
            f"{_integer_metric(result.false_negatives)} |"
        )
    lines.extend(
        [
            "",
            "> Selection rule: the fastest measured preset remains preferred unless a slower "
            "preset has strictly higher measured recall on complete manual annotations.",
            "",
            "## Effective configuration",
            "",
        ]
    )
    for result in report.presets:
        lines.extend(
            [
                f"### `{result.preset}`",
                "",
                "```json",
                json.dumps(result.effective_config, indent=2, sort_keys=True),
                "```",
                "",
            ]
        )
    return "\n".join(lines)


def _recommend_preset(
    results: list[PersonPresetBenchmark],
) -> tuple[PersonPresetBenchmark, str]:
    fastest = min(results, key=lambda value: (value.average_inference_seconds, value.preset))
    if fastest.recall is None:
        return fastest, (
            "No complete manual annotations were available; selected the fastest preset."
        )
    recall_improvements = [
        value for value in results if value.recall is not None and value.recall > fastest.recall
    ]
    if not recall_improvements:
        return fastest, "No slower preset produced higher measured recall; selected the fastest."
    best = min(
        recall_improvements,
        key=lambda value: (-float(value.recall), value.average_inference_seconds, value.preset),
    )
    return best, (
        f"Measured recall improved from {fastest.recall:.4f} to {best.recall:.4f}; "
        "the slower preset is recommended only for that observed gain."
    )


def _metric(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _integer_metric(value: int | None) -> str:
    return "n/a" if value is None else str(value)
