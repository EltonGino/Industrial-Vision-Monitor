from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.detection.base import Detection
from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.ppe_ablation import summarize_ppe_variant
from src.evaluation.ppe_inference_evaluation import run_ppe_inference_evaluation
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEEvidenceBox,
    PPEItemAnnotation,
    PPEVisibility,
    PPEWorkerAnnotation,
)
from src.ppe.association import PPEAssociator
from src.ppe.inference import PPEInferenceResult, PPEPassResult
from src.ppe.profile import PPE_ITEMS, PPEStatus


class FakeLoader:
    def load(self, _: object) -> np.ndarray:
        return np.zeros((200, 100, 3), dtype=np.uint8)


class FakePipeline:
    def __init__(self, detections: tuple[Detection, ...]) -> None:
        self.detections = detections
        self.calls = 0

    def detect(self, _image: Any, _frame_index: int, _tracks: object) -> PPEInferenceResult:
        self.calls += 1
        return PPEInferenceResult(
            detections=self.detections,
            raw_detections=self.detections,
            fusion_removed=(),
            rejected=(),
            pass_results=(
                PPEPassResult(
                    source_kind="worker_crop",
                    source_id="track_0",
                    source_track_id=0,
                    crop_bbox=(0, 0, 100, 200),
                    crop_frame_clipped=False,
                    accepted=self.detections,
                    rejected=(),
                ),
            ),
            selected_track_ids=(0,),
            skipped_track_ids=(),
            detector_calls=1,
            used_batch_inference=True,
        )


def _complete_manifest() -> PPEEvaluationManifest:
    states = {
        item: PPEItemAnnotation(PPEStatus.UNKNOWN, PPEVisibility.NOT_VISIBLE) for item in PPE_ITEMS
    }
    states["helmet"] = PPEItemAnnotation(PPEStatus.PRESENT, PPEVisibility.VISIBLE)
    states["vest"] = PPEItemAnnotation(PPEStatus.MISSING, PPEVisibility.VISIBLE)
    worker = PPEWorkerAnnotation("worker-a", PersonBox(5, 5, 95, 195), states)
    frame = PPEEvaluationFrame(
        frame_id="frame-a",
        annotation_status=AnnotationStatus.COMPLETE,
        split=DatasetSplit.VALIDATION,
        group_id="camera-a",
        source_video="camera.mp4",
        source_sha256="a" * 64,
        image_sha256="b" * 64,
        frame_index=10,
        image_path="frame-a.jpg",
        width=100,
        height=200,
        workers=(worker,),
        ppe_evidence=(
            PPEEvidenceBox(
                "helmet-a",
                "worker-a",
                "helmet",
                PersonBox(20, 10, 80, 50),
            ),
            PPEEvidenceBox(
                "vest-a",
                "worker-a",
                "no_vest",
                PersonBox(15, 60, 85, 125),
            ),
        ),
    )
    return PPEEvaluationManifest(
        name="ppe-fixture",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame,),
    )


def test_ground_truth_worker_runner_scores_status_evidence_and_runtime(tmp_path: Path) -> None:
    detections = (
        Detection("helmet", 0.9, [20, 10, 80, 50], {"source_track_id": 0}),
        Detection("no_vest", 0.8, [15, 60, 85, 125], {"source_track_id": 0}),
    )
    pipeline = FakePipeline(detections)
    runtime = SimpleNamespace(
        pipeline=pipeline,
        associator=PPEAssociator(
            absence_inference_items=(),
            detection_confidence=0.0,
            overlap_threshold=0.1,
        ),
        effective_config={"variant": {"name": "fixture"}},
    )

    result = run_ppe_inference_evaluation(
        manifest=_complete_manifest(),
        loader=FakeLoader(),  # type: ignore[arg-type]
        runtime=runtime,  # type: ignore[arg-type]
        warmup_frames=1,
        repetitions=2,
    )

    assert pipeline.calls == 3
    assert result.report.status_overall.known_ground_truth == 2
    assert result.report.status_overall.correct_known == 2
    assert result.report.status_overall.unknown_agreements == 3
    assert result.report.evidence.overall.matched == 2
    assert result.report.evidence.overall.ownership_correct == 2
    assert result.frame_diagnostics[0].selected_workers == 1
    assert len(result.variant_hash) == 64

    summary = summarize_ppe_variant(
        "fixture",
        result,
        report_json=tmp_path / "report.json",
    )
    assert summary.macro_status_f1 == 1.0
    assert summary.decision_coverage == 1.0


def test_runner_rejects_draft_before_calling_pipeline() -> None:
    complete = _complete_manifest()
    draft = PPEEvaluationManifest(
        name=complete.name,
        annotation_status=AnnotationStatus.DRAFT,
        frames=(replace(complete.frames[0], annotation_status=AnnotationStatus.DRAFT),),
    )
    pipeline = FakePipeline(())
    runtime = SimpleNamespace(
        pipeline=pipeline,
        associator=PPEAssociator(absence_inference_items=()),
        effective_config={},
    )

    with pytest.raises(ValueError, match="draft"):
        run_ppe_inference_evaluation(
            manifest=draft,
            loader=FakeLoader(),  # type: ignore[arg-type]
            runtime=runtime,  # type: ignore[arg-type]
        )
    assert pipeline.calls == 0


def test_crop_provenance_does_not_claim_ownership_when_association_rejects_box() -> None:
    detection = Detection(
        "boots",
        0.9,
        [15, 5, 85, 45],
        {"source_track_id": 0},
    )
    runtime = SimpleNamespace(
        pipeline=FakePipeline((detection,)),
        associator=PPEAssociator(
            absence_inference_items=(),
            detection_confidence=0.0,
            overlap_threshold=0.1,
        ),
        effective_config={"variant": {"name": "fixture"}},
    )

    result = run_ppe_inference_evaluation(
        manifest=_complete_manifest(),
        loader=FakeLoader(),  # type: ignore[arg-type]
        runtime=runtime,  # type: ignore[arg-type]
    )

    predicted = result.predictions.frames[0].ppe_evidence[0]
    assert predicted.owner_prediction_id is None


def test_runner_rejects_stale_image_dimensions_before_inference() -> None:
    class WrongSizeLoader:
        def load(self, _: object) -> np.ndarray:
            return np.zeros((100, 100, 3), dtype=np.uint8)

    pipeline = FakePipeline(())
    runtime = SimpleNamespace(
        pipeline=pipeline,
        associator=PPEAssociator(absence_inference_items=()),
        effective_config={},
    )

    with pytest.raises(ValueError, match="image dimensions changed"):
        run_ppe_inference_evaluation(
            manifest=_complete_manifest(),
            loader=WrongSizeLoader(),  # type: ignore[arg-type]
            runtime=runtime,  # type: ignore[arg-type]
        )
    assert pipeline.calls == 0
