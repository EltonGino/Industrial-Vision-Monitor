from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEItemAnnotation,
    PPEVisibility,
    PPEWorkerAnnotation,
)
from src.evaluation.ppe_metrics import (
    PPEFramePrediction,
    PPEItemPrediction,
    PPEWorkerPrediction,
)
from src.evaluation.ppe_pipeline import (
    PPEPredictionSet,
    evaluate_ppe_files,
    run_ppe_evaluation,
    select_ppe_manifest_splits,
)
from src.ppe.profile import PPE_ITEMS, PPEStatus


def _annotation_items() -> dict[str, PPEItemAnnotation]:
    return {item: PPEItemAnnotation(PPEStatus.PRESENT, PPEVisibility.VISIBLE) for item in PPE_ITEMS}


def _prediction_items() -> dict[str, PPEItemPrediction]:
    return {item: PPEItemPrediction(PPEStatus.PRESENT, 0.9) for item in PPE_ITEMS}


def _frame(
    frame_id: str,
    split: DatasetSplit,
    *,
    status: AnnotationStatus = AnnotationStatus.COMPLETE,
) -> PPEEvaluationFrame:
    return PPEEvaluationFrame(
        frame_id=frame_id,
        annotation_status=status,
        split=split,
        group_id=f"{frame_id}-group",
        source_video=f"{frame_id}.mp4",
        source_sha256=hashlib.sha256(frame_id.encode()).hexdigest(),
        image_sha256=hashlib.sha256(f"{frame_id}.jpg".encode()).hexdigest(),
        frame_index=0,
        image_path=f"{frame_id}.jpg",
        width=100,
        height=100,
        workers=(
            PPEWorkerAnnotation(
                "worker",
                PersonBox(10, 10, 50, 90),
                _annotation_items() if status is AnnotationStatus.COMPLETE else {},
            ),
        ),
    )


def _prediction(frame_id: str) -> PPEFramePrediction:
    return PPEFramePrediction(
        frame_id,
        (
            PPEWorkerPrediction(
                "prediction",
                PersonBox(10, 10, 50, 90),
                _prediction_items(),
            ),
        ),
    )


def test_split_evaluation_can_score_complete_test_while_train_remains_draft() -> None:
    manifest = PPEEvaluationManifest(
        name="progressive review",
        annotation_status=AnnotationStatus.DRAFT,
        frames=(
            _frame("train-draft", DatasetSplit.TRAIN, status=AnnotationStatus.DRAFT),
            _frame("test-complete", DatasetSplit.TEST),
        ),
    )
    predictions = PPEPredictionSet(
        manifest_name=manifest.name,
        frames=(_prediction("test-complete"),),
    )

    selected = select_ppe_manifest_splits(manifest, [DatasetSplit.TEST])
    report = run_ppe_evaluation(
        manifest=manifest,
        predictions=predictions,
        splits=[DatasetSplit.TEST],
    )

    assert selected.annotation_status is AnnotationStatus.COMPLETE
    assert [frame.frame_id for frame in selected.frames] == ["test-complete"]
    assert report.evaluated_frames == 1
    assert report.frames_by_split == {"train": 0, "validation": 0, "test": 1}
    assert report.worker_matching.recall == 1.0

    with pytest.raises(ValueError, match="draft frame records"):
        select_ppe_manifest_splits(manifest, [DatasetSplit.TRAIN])


def test_prediction_set_and_file_pipeline_write_json_serializable_report(tmp_path: Path) -> None:
    manifest = PPEEvaluationManifest(
        name="file workflow",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(_frame("test", DatasetSplit.TEST),),
    )
    predictions = PPEPredictionSet(
        manifest_name=manifest.name,
        frames=(_prediction("test"),),
        metadata={"model": "baseline"},
    )
    manifest_path = tmp_path / "manifest.json"
    predictions_path = tmp_path / "predictions.json"
    report_path = tmp_path / "report.json"
    manifest.save(manifest_path)
    predictions.save(predictions_path)

    loaded_predictions = PPEPredictionSet.load(predictions_path)
    report = evaluate_ppe_files(
        manifest_path=manifest_path,
        predictions_path=predictions_path,
        report_path=report_path,
        splits=[DatasetSplit.TEST],
    )

    assert loaded_predictions == predictions
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload == report.as_dict()
    assert payload["effective_config"]["prediction_metadata"]["model"] == "baseline"


def test_prediction_set_rejects_duplicate_frames_and_manifest_mismatch() -> None:
    prediction = _prediction("test")
    with pytest.raises(ValueError, match="frame_id values must be unique"):
        PPEPredictionSet("manifest", (prediction, prediction))

    manifest = PPEEvaluationManifest(
        name="actual",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(_frame("test", DatasetSplit.TEST),),
    )
    predictions = PPEPredictionSet("different", (prediction,))
    with pytest.raises(ValueError, match="not 'actual'"):
        run_ppe_evaluation(manifest=manifest, predictions=predictions)


def test_prediction_parser_rejects_incomplete_worker_statuses() -> None:
    payload = {
        "prediction_id": "worker",
        "bbox": [0, 0, 10, 10],
        "ppe": {
            "helmet": {"status": "present", "confidence": 0.9},
        },
    }
    with pytest.raises(ValueError, match="missing required field"):
        PPEWorkerPrediction.from_dict(payload)
