from __future__ import annotations

import pytest

from src.evaluation.config import PersonEvaluationConfig
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)
from src.evaluation.matching import PersonPrediction, match_person_boxes
from src.evaluation.metrics import evaluate_person_predictions


def test_iou_matching_is_one_to_one_and_deterministic_on_ties() -> None:
    box = PersonBox(0, 0, 20, 20)
    predictions = [PersonPrediction(box, 0.9), PersonPrediction(box, 0.8)]

    result = match_person_boxes([box, box], predictions, iou_threshold=0.5)

    assert [(match.ground_truth_index, match.prediction_index) for match in result.matches] == [
        (0, 0),
        (1, 1),
    ]
    assert result.unmatched_ground_truth == ()
    assert result.unmatched_predictions == ()


def test_person_metrics_include_misses_and_frame_relative_size_recall() -> None:
    frame = PersonEvaluationFrame(
        frame_id="frame",
        source_video="video.mp4",
        frame_index=2,
        annotation_status=AnnotationStatus.COMPLETE,
        person_boxes=(
            PersonBox(0, 0, 10, 10),
            PersonBox(20, 0, 40, 20),
            PersonBox(50, 0, 90, 40),
        ),
        width=100,
        height=100,
    )
    manifest = PersonEvaluationManifest(name="sizes", frames=(frame,))
    predictions = {
        "frame": (
            PersonPrediction(PersonBox(0, 0, 10, 10), 0.9),
            PersonPrediction(PersonBox(50, 0, 90, 40), 0.8),
            PersonPrediction(PersonBox(0, 60, 10, 80), 0.7),
        )
    }

    report = evaluate_person_predictions(manifest, predictions, PersonEvaluationConfig())

    assert report.counts.ground_truth_persons == 3
    assert report.counts.detected_persons == 3
    assert report.counts.true_positives == 2
    assert report.counts.false_positives == 1
    assert report.counts.false_negatives == 1
    assert report.counts.precision == pytest.approx(2 / 3)
    assert report.counts.recall == pytest.approx(2 / 3)
    assert report.counts.f1 == pytest.approx(2 / 3)
    assert report.frames[0].missed_detections == 1
    assert report.recall_by_size["small"].recall == 1.0
    assert report.recall_by_size["medium"].recall == 0.0
    assert report.recall_by_size["large"].recall == 1.0


def test_draft_frames_cannot_be_scored_as_empty_ground_truth() -> None:
    manifest = PersonEvaluationManifest(
        name="draft",
        frames=(PersonEvaluationFrame("draft-frame", "video.mp4", 0, width=10, height=10),),
    )

    with pytest.raises(ValueError, match="Complete manual annotations"):
        evaluate_person_predictions(manifest, {}, PersonEvaluationConfig())


def test_empty_manifest_cannot_produce_an_accuracy_report() -> None:
    manifest = PersonEvaluationManifest(name="empty", frames=())

    with pytest.raises(ValueError, match="At least one"):
        evaluate_person_predictions(manifest, {}, PersonEvaluationConfig())
