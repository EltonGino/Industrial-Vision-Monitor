from __future__ import annotations

import hashlib
import json

import pytest

from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEEvidenceBox,
    PPEItemAnnotation,
    PPEVisibility,
    PPEWorkerAnnotation,
)
from src.evaluation.ppe_metrics import (
    PPEEvidencePrediction,
    PPEFramePrediction,
    PPEItemPrediction,
    PPEWorkerPrediction,
    evaluate_ppe_predictions,
)
from src.ppe.profile import PPE_ITEMS, PPEStatus


def _annotations(**statuses: PPEStatus) -> dict[str, PPEItemAnnotation]:
    result = {
        item: PPEItemAnnotation(PPEStatus.PRESENT, PPEVisibility.VISIBLE) for item in PPE_ITEMS
    }
    for item, status in statuses.items():
        visibility = (
            PPEVisibility.NOT_VISIBLE if status is PPEStatus.UNKNOWN else PPEVisibility.VISIBLE
        )
        result[item] = PPEItemAnnotation(status, visibility)
    return result


def _predictions(
    *,
    conflicts: set[str] | None = None,
    **statuses: PPEStatus,
) -> dict[str, PPEItemPrediction]:
    conflicts = conflicts or set()
    result = {item: PPEItemPrediction(PPEStatus.PRESENT, 0.9) for item in PPE_ITEMS}
    for item, status in statuses.items():
        result[item] = PPEItemPrediction(status, 0.0 if status is PPEStatus.UNKNOWN else 0.8)
    for item in conflicts:
        result[item] = PPEItemPrediction(PPEStatus.UNKNOWN, 0.0, conflict=True)
    return result


def _complete_manifest() -> PPEEvaluationManifest:
    workers = (
        PPEWorkerAnnotation(
            "worker-a",
            PersonBox(0, 0, 40, 100),
            _annotations(
                vest=PPEStatus.MISSING,
                gloves=PPEStatus.UNKNOWN,
                goggles=PPEStatus.UNKNOWN,
            ),
        ),
        PPEWorkerAnnotation(
            "worker-b",
            PersonBox(60, 0, 100, 100),
            _annotations(gloves=PPEStatus.MISSING),
        ),
    )
    frame = PPEEvaluationFrame(
        frame_id="frame",
        annotation_status=AnnotationStatus.COMPLETE,
        split=DatasetSplit.TEST,
        group_id="camera/session",
        source_video="video.mp4",
        source_sha256=hashlib.sha256(b"video.mp4").hexdigest(),
        image_sha256=hashlib.sha256(b"frame.jpg").hexdigest(),
        frame_index=7,
        image_path="frame.jpg",
        width=120,
        height=120,
        workers=workers,
        ppe_evidence=(
            PPEEvidenceBox("gt-helmet-a", "worker-a", "helmet", PersonBox(10, 0, 30, 20)),
            PPEEvidenceBox("gt-no-vest-a", "worker-a", "no_vest", PersonBox(5, 25, 35, 70)),
            PPEEvidenceBox("gt-helmet-b", "worker-b", "helmet", PersonBox(70, 0, 90, 20)),
            PPEEvidenceBox(
                "gt-no-gloves-b",
                "worker-b",
                "no_gloves",
                PersonBox(70, 50, 90, 70),
            ),
        ),
    )
    return PPEEvaluationManifest(
        name="ppe held-out",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame,),
    )


def _frame_prediction() -> PPEFramePrediction:
    workers = (
        PPEWorkerPrediction(
            "prediction-b",
            PersonBox(60, 0, 100, 100),
            _predictions(gloves=PPEStatus.MISSING),
        ),
        PPEWorkerPrediction(
            "prediction-a",
            PersonBox(0, 0, 40, 100),
            _predictions(
                helmet=PPEStatus.UNKNOWN,
                vest=PPEStatus.PRESENT,
                gloves=PPEStatus.PRESENT,
                conflicts={"goggles"},
            ),
        ),
        PPEWorkerPrediction(
            "unmatched-worker",
            PersonBox(105, 105, 115, 115),
            _predictions(),
        ),
    )
    return PPEFramePrediction(
        frame_id="frame",
        workers=workers,
        ppe_evidence=(
            # Geometrically matches worker A's helmet, but ownership points to worker B.
            PPEEvidencePrediction(
                "pred-helmet-a",
                "prediction-b",
                "helmet",
                PersonBox(10, 0, 30, 20),
                0.9,
            ),
            PPEEvidencePrediction(
                "pred-no-vest-a",
                "prediction-a",
                "no_vest",
                PersonBox(5, 25, 35, 70),
                0.8,
            ),
            # Full-frame/unassigned evidence remains in scoring and has unresolved ownership.
            PPEEvidencePrediction(
                "pred-helmet-b",
                None,
                "helmet",
                PersonBox(70, 0, 90, 20),
                0.7,
            ),
            # Opposite polarity for the same assigned worker creates a measurable conflict.
            PPEEvidencePrediction(
                "pred-no-helmet-conflict",
                "prediction-b",
                "no_helmet",
                PersonBox(10, 0, 30, 20),
                0.6,
            ),
        ),
    )


def test_ppe_metrics_measure_abstention_unknowns_worker_matching_and_ownership() -> None:
    report = evaluate_ppe_predictions(
        _complete_manifest(),
        {"frame": _frame_prediction()},
        worker_iou_threshold=0.5,
        evidence_iou_threshold=0.5,
        effective_config={"model": "fixed-baseline"},
    )

    assert report.worker_matching.annotated_workers == 2
    assert report.worker_matching.predicted_workers == 3
    assert report.worker_matching.matched_workers == 2
    assert report.worker_matching.false_positive_workers == 1
    assert [match.prediction_id for match in report.frames[0].matches] == [
        "prediction-a",
        "prediction-b",
    ]

    helmet = report.status_per_item["helmet"]
    assert helmet.known_ground_truth == 2
    assert helmet.correct_known == 1
    assert helmet.abstentions_on_known == 1
    assert helmet.wrong_polarity == 0
    assert helmet.decision_coverage == 0.5
    assert helmet.known_accuracy_including_abstentions == 0.5
    assert helmet.selective_accuracy == 1.0
    assert helmet.confusion["present"] == {"present": 1, "missing": 0, "unknown": 1}

    vest = report.status_per_item["vest"]
    assert vest.wrong_polarity == 1
    assert vest.present.false_positives == 1
    assert vest.missing.false_negatives == 1

    gloves = report.status_per_item["gloves"]
    assert gloves.unknown_ground_truth == 1
    assert gloves.decisions_on_unknown == 1
    assert gloves.missing.true_positives == 1
    assert gloves.by_visibility["not_visible"].decisions_on_unknown == 1

    goggles = report.status_per_item["goggles"]
    assert goggles.unknown_agreements == 1
    assert report.evidence.reported_status_conflicts == 1
    assert report.evidence.evidence_polarity_conflicts == 1

    helmet_evidence = report.evidence.per_item["helmet"]
    assert helmet_evidence.annotated == 2
    assert helmet_evidence.predicted == 3
    assert helmet_evidence.matched == 2
    assert helmet_evidence.false_positives == 1
    assert helmet_evidence.ownership_errors == 1
    assert helmet_evidence.unresolved_predicted_owners == 1
    assert report.evidence.per_item["vest"].ownership_correct == 1

    payload = report.as_dict()
    assert json.loads(json.dumps(payload))["effective_config"]["model"] == "fixed-baseline"


def test_evidence_on_matched_reviewer_unknown_item_is_reported_but_not_scored() -> None:
    original = _frame_prediction()
    prediction = PPEFramePrediction(
        original.frame_id,
        original.workers,
        original.ppe_evidence
        + (
            PPEEvidencePrediction(
                "ambiguous-glove",
                "prediction-a",
                "gloves",
                PersonBox(5, 60, 20, 80),
                0.7,
            ),
        ),
    )

    report = evaluate_ppe_predictions(_complete_manifest(), {"frame": prediction})

    gloves = report.evidence.per_item["gloves"]
    assert gloves.predicted == 0
    assert gloves.ignored_predictions == 1
    assert gloves.false_positives == 0


def test_unknown_owner_does_not_hide_cross_worker_evidence_error() -> None:
    original = _frame_prediction()
    prediction = PPEFramePrediction(
        original.frame_id,
        original.workers,
        original.ppe_evidence
        + (
            PPEEvidencePrediction(
                "wrongly-owned-no-gloves",
                "prediction-a",
                "no_gloves",
                PersonBox(70, 50, 90, 70),
                0.8,
            ),
        ),
    )

    report = evaluate_ppe_predictions(_complete_manifest(), {"frame": prediction})

    gloves = report.evidence.per_item["gloves"]
    assert gloves.matched == 1
    assert gloves.ignored_predictions == 0
    assert gloves.ownership_errors == 1


def test_matching_is_deterministic_when_worker_boxes_tie() -> None:
    annotations = _annotations()
    frame = PPEEvaluationFrame(
        frame_id="ties",
        annotation_status=AnnotationStatus.COMPLETE,
        split=DatasetSplit.VALIDATION,
        group_id="tie-group",
        source_video="ties.mp4",
        source_sha256=hashlib.sha256(b"ties.mp4").hexdigest(),
        image_sha256=hashlib.sha256(b"ties.jpg").hexdigest(),
        frame_index=0,
        image_path="ties.jpg",
        width=20,
        height=20,
        workers=(
            PPEWorkerAnnotation("first", PersonBox(0, 0, 10, 10), annotations),
            PPEWorkerAnnotation("second", PersonBox(0, 0, 10, 10), annotations),
        ),
    )
    manifest = PPEEvaluationManifest(
        name="ties",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame,),
    )
    prediction = PPEFramePrediction(
        "ties",
        (
            PPEWorkerPrediction("p0", PersonBox(0, 0, 10, 10), _predictions()),
            PPEWorkerPrediction("p1", PersonBox(0, 0, 10, 10), _predictions()),
        ),
    )

    report = evaluate_ppe_predictions(manifest, {"ties": prediction})

    assert [(match.worker_id, match.prediction_id) for match in report.frames[0].matches] == [
        ("first", "p0"),
        ("second", "p1"),
    ]


def test_evidence_matching_maximizes_cardinality_in_crowded_overlap() -> None:
    frame = PPEEvaluationFrame(
        frame_id="crowded-evidence",
        annotation_status=AnnotationStatus.COMPLETE,
        split=DatasetSplit.VALIDATION,
        group_id="crowded-group",
        source_video="crowded.mp4",
        source_sha256=hashlib.sha256(b"crowded.mp4").hexdigest(),
        image_sha256=hashlib.sha256(b"crowded.jpg").hexdigest(),
        frame_index=0,
        image_path="crowded.jpg",
        width=20,
        height=12,
        workers=(PPEWorkerAnnotation("worker", PersonBox(0, 0, 20, 12), _annotations()),),
        ppe_evidence=(
            PPEEvidenceBox("expected-a", "worker", "helmet", PersonBox(2, 0, 12, 10)),
            PPEEvidenceBox("expected-b", "worker", "helmet", PersonBox(6, 0, 16, 10)),
        ),
    )
    manifest = PPEEvaluationManifest(
        name="crowded",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame,),
    )
    prediction = PPEFramePrediction(
        "crowded-evidence",
        (PPEWorkerPrediction("prediction", PersonBox(0, 0, 20, 12), _predictions()),),
        (
            PPEEvidencePrediction(
                "prediction-x",
                "prediction",
                "helmet",
                PersonBox(4, 0, 14, 10),
                0.9,
            ),
            PPEEvidencePrediction(
                "prediction-y",
                "prediction",
                "helmet",
                PersonBox(0, 0, 10, 10),
                0.8,
            ),
        ),
    )

    report = evaluate_ppe_predictions(
        manifest,
        {frame.frame_id: prediction},
        evidence_iou_threshold=0.5,
    )

    assert report.evidence.per_item["helmet"].matched == 2


def test_draft_or_missing_prediction_records_cannot_be_scored() -> None:
    complete = _complete_manifest()
    draft = PPEEvaluationManifest(
        name=complete.name,
        annotation_status=AnnotationStatus.DRAFT,
        frames=complete.frames,
    )
    with pytest.raises(ValueError, match="manifest is draft"):
        evaluate_ppe_predictions(draft, {"frame": _frame_prediction()})

    with pytest.raises(ValueError, match="explicit prediction record"):
        evaluate_ppe_predictions(complete, {})


def test_unassigned_evidence_round_trip_is_allowed_but_unknown_owner_ids_are_not() -> None:
    evidence = PPEEvidencePrediction.from_dict(
        {
            "evidence_id": "unassigned",
            "owner_prediction_id": None,
            "class_name": "helmet",
            "bbox": [1, 1, 3, 3],
            "confidence": 0.5,
        }
    )
    assert evidence.owner_prediction_id is None
    assert evidence.as_dict()["owner_prediction_id"] is None

    with pytest.raises(ValueError, match="unknown prediction worker"):
        PPEFramePrediction(
            "frame",
            (),
            (
                PPEEvidencePrediction(
                    "bad-owner", "not-a-worker", "helmet", PersonBox(1, 1, 3, 3), 0.5
                ),
            ),
        )
