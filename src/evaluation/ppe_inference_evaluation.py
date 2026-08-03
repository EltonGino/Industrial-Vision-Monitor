from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

from src.evaluation.frames import OpenCvFrameLoader
from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.ppe_manifest import (
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    ppe_manifest_sha256,
)
from src.evaluation.ppe_metrics import (
    PPEEvaluationReport,
    PPEEvidencePrediction,
    PPEFramePrediction,
    PPEItemPrediction,
    PPEWorkerPrediction,
    evaluate_ppe_predictions,
)
from src.evaluation.ppe_pipeline import PPEPredictionSet
from src.evaluation.ppe_runtime import PPEEvaluationRuntime, ppe_effective_config_sha256
from src.ppe.association import PPEAssociation
from src.ppe.profile import PPE_ITEMS
from src.tracking.base import Track, TrackState


@dataclass(frozen=True, slots=True)
class PPEFrameInferenceDiagnostics:
    frame_id: str
    workers: int
    selected_workers: int
    skipped_workers: int
    detector_calls: int
    raw_detections: int
    fused_detections: int
    fusion_removed: int
    rejected_detections: int
    crop_boundary_detections: int
    frame_clipped_crops: int
    status_conflicts: int


@dataclass(frozen=True, slots=True)
class PPEInferenceEvaluationResult:
    predictions: PPEPredictionSet
    report: PPEEvaluationReport
    variant_hash: str
    manifest_hash: str
    warmup_seconds: float
    inference_seconds: float
    association_seconds: float
    repetitions: int
    frame_diagnostics: tuple[PPEFrameInferenceDiagnostics, ...]


def run_ppe_inference_evaluation(
    *,
    manifest: PPEEvaluationManifest,
    loader: OpenCvFrameLoader,
    runtime: PPEEvaluationRuntime,
    worker_iou_threshold: float = 0.5,
    evidence_iou_threshold: float = 0.25,
    warmup_frames: int = 0,
    repetitions: int = 1,
) -> PPEInferenceEvaluationResult:
    """Evaluate PPE recognition/ownership using reviewed worker boxes as crop inputs."""

    _validate_complete_manifest(manifest)
    if warmup_frames < 0:
        raise ValueError("warmup_frames must be non-negative.")
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1.")

    warmup_seconds = 0.0
    for frame in manifest.frames[:warmup_frames]:
        image = loader.load(frame)
        _validate_frame_dimensions(image, frame)
        tracks = _tracks_from_annotation(frame)
        started = time.perf_counter()
        runtime.pipeline.detect(image, frame.frame_index, tracks)
        warmup_seconds += time.perf_counter() - started

    predictions: list[PPEFramePrediction] = []
    diagnostics: list[PPEFrameInferenceDiagnostics] = []
    total_inference_seconds = 0.0
    total_association_seconds = 0.0
    for repetition in range(repetitions):
        current_predictions: list[PPEFramePrediction] = []
        current_diagnostics: list[PPEFrameInferenceDiagnostics] = []
        for frame in manifest.frames:
            image = loader.load(frame)
            _validate_frame_dimensions(image, frame)
            tracks = _tracks_from_annotation(frame)
            inference_started = time.perf_counter()
            inference = runtime.pipeline.detect(image, frame.frame_index, tracks)
            total_inference_seconds += time.perf_counter() - inference_started

            association_started = time.perf_counter()
            associations = runtime.associator.associate_all(
                tracks,
                list(inference.detections),
                frame_size=(frame.width, frame.height),
            )
            total_association_seconds += time.perf_counter() - association_started
            prediction = _prediction_from_result(
                frame,
                associations=associations,
                detections=inference.detections,
            )
            current_predictions.append(prediction)
            current_diagnostics.append(_frame_diagnostics(frame, inference, associations))
        if repetition == repetitions - 1:
            predictions = current_predictions
            diagnostics = current_diagnostics

    variant_hash = ppe_effective_config_sha256(runtime.effective_config)
    manifest_hash = ppe_manifest_sha256(manifest)
    average_inference_seconds = total_inference_seconds / repetitions
    average_association_seconds = total_association_seconds / repetitions
    performance = {
        "warmup_frames": min(warmup_frames, len(manifest.frames)),
        "warmup_seconds": warmup_seconds,
        "repetitions": repetitions,
        "mean_inference_seconds": average_inference_seconds,
        "mean_association_seconds": average_association_seconds,
        "inference_frames_per_second": (
            len(manifest.frames) / average_inference_seconds
            if average_inference_seconds > 0
            else 0.0
        ),
        "workers_per_second": (
            sum(len(frame.workers) for frame in manifest.frames) / average_inference_seconds
            if average_inference_seconds > 0
            else 0.0
        ),
    }
    prediction_set = PPEPredictionSet(
        manifest_name=manifest.name,
        frames=tuple(predictions),
        metadata={
            "ground_truth_worker_boxes_used": True,
            "temporal_smoothing_used": False,
            "variant_hash": variant_hash,
            "manifest_hash": manifest_hash,
            "effective_config": runtime.effective_config,
            "performance": performance,
            "frame_diagnostics": [asdict(item) for item in diagnostics],
        },
    )
    report = evaluate_ppe_predictions(
        manifest,
        prediction_set.by_frame_id(),
        worker_iou_threshold=worker_iou_threshold,
        evidence_iou_threshold=evidence_iou_threshold,
        effective_config={
            "variant_hash": variant_hash,
            "manifest_hash": manifest_hash,
            "ground_truth_worker_boxes_used": True,
            "temporal_smoothing_used": False,
            "runtime": runtime.effective_config,
            "performance": performance,
        },
    )
    return PPEInferenceEvaluationResult(
        predictions=prediction_set,
        report=report,
        variant_hash=variant_hash,
        manifest_hash=manifest_hash,
        warmup_seconds=warmup_seconds,
        inference_seconds=average_inference_seconds,
        association_seconds=average_association_seconds,
        repetitions=repetitions,
        frame_diagnostics=tuple(diagnostics),
    )


def _tracks_from_annotation(
    frame: PPEEvaluationFrame,
) -> list[Track]:
    tracks: list[Track] = []
    for track_id, worker in enumerate(frame.workers):
        tracks.append(
            Track(
                track_id=track_id,
                bbox=[
                    round(worker.bbox.x1),
                    round(worker.bbox.y1),
                    round(worker.bbox.x2),
                    round(worker.bbox.y2),
                ],
                confidence=1.0,
                first_seen_frame=frame.frame_index,
                last_seen_frame=frame.frame_index,
                state=TrackState.CONFIRMED,
            )
        )
    return tracks


def _prediction_from_result(
    frame: PPEEvaluationFrame,
    *,
    associations: dict[int, dict[str, PPEAssociation]],
    detections: tuple[Any, ...],
) -> PPEFramePrediction:
    workers: list[PPEWorkerPrediction] = []
    association_owners: dict[int, str] = {}
    for track_id, worker in enumerate(frame.workers):
        worker_associations = associations.get(track_id, {})
        item_predictions: dict[str, PPEItemPrediction] = {}
        for item in PPE_ITEMS:
            association = worker_associations.get(item)
            if association is None:
                raise ValueError(
                    f"PPE associator omitted {item} for worker {worker.worker_id} "
                    f"in frame {frame.frame_id}."
                )
            item_predictions[item] = PPEItemPrediction(
                status=association.state.status,
                confidence=float(association.state.confidence),
                conflict=association.evidence == "conflict",
            )
            for detection in association.supporting_detections:
                association_owners[id(detection)] = worker.worker_id
        workers.append(
            PPEWorkerPrediction(
                prediction_id=worker.worker_id,
                bbox=worker.bbox,
                ppe=item_predictions,
            )
        )

    evidence: list[PPEEvidencePrediction] = []
    for index, detection in enumerate(detections):
        owner = association_owners.get(id(detection))
        evidence.append(
            PPEEvidencePrediction(
                evidence_id=f"{frame.frame_id}:prediction:{index}",
                owner_prediction_id=owner,
                class_name=detection.class_name,
                bbox=PersonBox.from_sequence(detection.bbox),
                confidence=float(detection.confidence),
            )
        )
    return PPEFramePrediction(
        frame_id=frame.frame_id,
        workers=tuple(workers),
        ppe_evidence=tuple(evidence),
    )


def _frame_diagnostics(
    frame: PPEEvaluationFrame,
    inference: Any,
    associations: dict[int, dict[str, PPEAssociation]],
) -> PPEFrameInferenceDiagnostics:
    return PPEFrameInferenceDiagnostics(
        frame_id=frame.frame_id,
        workers=len(frame.workers),
        selected_workers=len(inference.selected_track_ids),
        skipped_workers=len(inference.skipped_track_ids),
        detector_calls=int(inference.detector_calls),
        raw_detections=len(inference.raw_detections),
        fused_detections=len(inference.detections),
        fusion_removed=len(inference.fusion_removed),
        rejected_detections=len(inference.rejected),
        crop_boundary_detections=sum(
            bool(detection.metadata.get("crop_boundary_touches"))
            for detection in inference.detections
        ),
        frame_clipped_crops=sum(bool(item.crop_frame_clipped) for item in inference.pass_results),
        status_conflicts=sum(
            association.evidence == "conflict"
            for per_worker in associations.values()
            for association in per_worker.values()
        ),
    )


def _validate_complete_manifest(manifest: PPEEvaluationManifest) -> None:
    if not manifest.frames:
        raise ValueError("At least one complete PPE annotation frame is required.")
    if manifest.annotation_status is not AnnotationStatus.COMPLETE:
        raise ValueError("The selected PPE manifest is draft and cannot be scored.")
    drafts = [
        frame.frame_id
        for frame in manifest.frames
        if frame.annotation_status is not AnnotationStatus.COMPLETE
    ]
    if drafts:
        raise ValueError("Draft PPE frames cannot be scored: " + ", ".join(drafts[:3]))


def _validate_frame_dimensions(image: Any, frame: PPEEvaluationFrame) -> None:
    shape = getattr(image, "shape", None)
    if shape is None or len(shape) < 2:
        raise ValueError(f"PPE evaluation image has no valid dimensions: {frame.frame_id}.")
    actual_height, actual_width = int(shape[0]), int(shape[1])
    if (actual_width, actual_height) != (frame.width, frame.height):
        raise ValueError(
            f"PPE evaluation image dimensions changed for {frame.frame_id}: manifest records "
            f"{frame.width}x{frame.height}, image is {actual_width}x{actual_height}. Re-extract "
            "and re-review the frame instead of scoring stale annotations."
        )
