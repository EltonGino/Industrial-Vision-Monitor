"""Local, manually annotated person-detection evaluation utilities."""

from src.evaluation.benchmark import (
    PersonBenchmarkReport,
    PersonPresetBenchmark,
    run_person_benchmark,
    write_person_benchmark_reports,
)
from src.evaluation.config import PersonEvaluationConfig, load_person_evaluation_config
from src.evaluation.extraction import FrameExtractionSummary, extract_person_evaluation_frames
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)
from src.evaluation.matching import (
    BoxMatch,
    BoxMatchingResult,
    PersonPrediction,
    box_iou,
    match_person_boxes,
)
from src.evaluation.metrics import PersonEvaluationReport, evaluate_person_predictions
from src.evaluation.runner import (
    LoadedEvaluationFrame,
    load_evaluation_frames,
    run_person_evaluation,
)

__all__ = [
    "AnnotationStatus",
    "BoxMatch",
    "BoxMatchingResult",
    "FrameExtractionSummary",
    "LoadedEvaluationFrame",
    "PersonBenchmarkReport",
    "PersonBox",
    "PersonEvaluationConfig",
    "PersonEvaluationFrame",
    "PersonEvaluationManifest",
    "PersonEvaluationReport",
    "PersonPrediction",
    "PersonPresetBenchmark",
    "box_iou",
    "evaluate_person_predictions",
    "extract_person_evaluation_frames",
    "load_evaluation_frames",
    "load_person_evaluation_config",
    "match_person_boxes",
    "run_person_benchmark",
    "run_person_evaluation",
    "write_person_benchmark_reports",
]
