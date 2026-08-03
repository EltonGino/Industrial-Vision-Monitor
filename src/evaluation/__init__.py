"""Local, manually annotated person and worker-level PPE evaluation utilities."""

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
from src.evaluation.ppe_config import (
    PPEEvaluationConfig,
    PPEEvaluationVariant,
    load_ppe_evaluation_config,
)
from src.evaluation.ppe_extraction import (
    PPEFrameExtractionSummary,
    extract_ppe_evaluation_frames,
)
from src.evaluation.ppe_inference_evaluation import (
    PPEInferenceEvaluationResult,
    run_ppe_inference_evaluation,
)
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEEvidenceBox,
    PPEItemAnnotation,
    PPEVisibility,
    PPEWorkerAnnotation,
    ppe_manifest_sha256,
)
from src.evaluation.ppe_runtime import ppe_effective_config_sha256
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
    "DatasetSplit",
    "PPEEvaluationConfig",
    "PPEEvaluationFrame",
    "PPEEvaluationManifest",
    "PPEEvaluationVariant",
    "PPEEvidenceBox",
    "PPEFrameExtractionSummary",
    "PPEInferenceEvaluationResult",
    "PPEItemAnnotation",
    "PPEVisibility",
    "PPEWorkerAnnotation",
    "box_iou",
    "evaluate_person_predictions",
    "extract_person_evaluation_frames",
    "extract_ppe_evaluation_frames",
    "load_evaluation_frames",
    "load_person_evaluation_config",
    "load_ppe_evaluation_config",
    "match_person_boxes",
    "ppe_effective_config_sha256",
    "ppe_manifest_sha256",
    "run_person_benchmark",
    "run_person_evaluation",
    "run_ppe_inference_evaluation",
    "write_person_benchmark_reports",
]
