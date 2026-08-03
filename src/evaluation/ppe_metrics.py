from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any

from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.matching import PersonPrediction, box_iou, match_person_boxes
from src.evaluation.ppe_manifest import (
    PPE_CANONICAL_CLASS_NAMES,
    PPEEvaluationManifest,
    PPEVisibility,
)
from src.evaluation.serialization import to_jsonable
from src.ppe.profile import PPE_ITEMS, PPEStatus

PPE_EVALUATION_REPORT_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class PPEItemPrediction:
    status: PPEStatus
    confidence: float
    conflict: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.status, PPEStatus):
            raise ValueError("PPE prediction status must be a PPEStatus value.")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, int | float):
            raise ValueError("PPE prediction confidence must be numeric.")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("PPE prediction confidence must be between 0 and 1.")
        if not isinstance(self.conflict, bool):
            raise ValueError("PPE prediction conflict must be a boolean.")
        if self.conflict and self.status is not PPEStatus.UNKNOWN:
            raise ValueError("A conflicting PPE prediction must abstain with status 'unknown'.")

    @classmethod
    def from_dict(cls, payload: object) -> PPEItemPrediction:
        values = _strict_mapping(
            payload,
            required={"status", "confidence"},
            optional={"conflict"},
            context="PPE item prediction",
        )
        try:
            status = PPEStatus(_non_empty_string(values["status"], "prediction status"))
        except ValueError as exc:
            raise ValueError(f"Invalid PPE item prediction: {exc}") from exc
        confidence = _number(values["confidence"], "prediction confidence")
        conflict = values.get("conflict", False)
        if not isinstance(conflict, bool):
            raise ValueError("PPE prediction conflict must be a boolean.")
        return cls(status=status, confidence=confidence, conflict=conflict)

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status.value,
            "confidence": self.confidence,
            "conflict": self.conflict,
        }


@dataclass(frozen=True, slots=True)
class PPEWorkerPrediction:
    prediction_id: str
    bbox: PersonBox
    ppe: dict[str, PPEItemPrediction]

    def __post_init__(self) -> None:
        if not isinstance(self.prediction_id, str) or not self.prediction_id.strip():
            raise ValueError("prediction_id must not be empty.")
        if not isinstance(self.bbox, PersonBox):
            raise ValueError("Predicted worker bbox must be a PersonBox.")
        if not isinstance(self.ppe, dict) or not all(
            isinstance(item, str) and isinstance(prediction, PPEItemPrediction)
            for item, prediction in self.ppe.items()
        ):
            raise ValueError("Predicted PPE must map item names to PPEItemPrediction.")
        missing = [item for item in PPE_ITEMS if item not in self.ppe]
        unsupported = sorted(set(self.ppe) - set(PPE_ITEMS))
        if missing or unsupported:
            details: list[str] = []
            if missing:
                details.append(f"missing {', '.join(missing)}")
            if unsupported:
                details.append(f"unsupported {', '.join(unsupported)}")
            raise ValueError(
                "PPE worker predictions require exactly five items: " + "; ".join(details)
            )

    @classmethod
    def from_dict(cls, payload: object) -> PPEWorkerPrediction:
        values = _strict_mapping(
            payload,
            required={"prediction_id", "bbox", "ppe"},
            context="PPE worker prediction",
        )
        raw_ppe = _strict_mapping(values["ppe"], required=set(PPE_ITEMS), context="predicted PPE")
        return cls(
            prediction_id=_identifier(values["prediction_id"], "prediction_id"),
            bbox=PersonBox.from_sequence(values["bbox"]),
            ppe={item: PPEItemPrediction.from_dict(raw_ppe[item]) for item in PPE_ITEMS},
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "prediction_id": self.prediction_id,
            "bbox": self.bbox.as_list(),
            "ppe": {item: self.ppe[item].as_dict() for item in PPE_ITEMS},
        }


@dataclass(frozen=True, slots=True)
class PPEEvidencePrediction:
    evidence_id: str
    owner_prediction_id: str | None
    class_name: str
    bbox: PersonBox
    confidence: float

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not self.evidence_id.strip():
            raise ValueError("Predicted evidence_id must not be empty.")
        if self.owner_prediction_id is not None:
            if (
                not isinstance(self.owner_prediction_id, str)
                or not self.owner_prediction_id.strip()
            ):
                raise ValueError("Predicted evidence owner must be null or a non-empty ID.")
        if self.class_name not in PPE_CANONICAL_CLASS_NAMES:
            raise ValueError(f"Unsupported canonical PPE class_name '{self.class_name}'.")
        if not isinstance(self.bbox, PersonBox):
            raise ValueError("Predicted PPE evidence bbox must be a PersonBox.")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, int | float):
            raise ValueError("PPE evidence confidence must be numeric.")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("PPE evidence confidence must be between 0 and 1.")

    @property
    def item(self) -> str:
        return self.class_name[3:] if self.class_name.startswith("no_") else self.class_name

    @property
    def status(self) -> PPEStatus:
        return PPEStatus.MISSING if self.class_name.startswith("no_") else PPEStatus.PRESENT

    @classmethod
    def from_dict(cls, payload: object) -> PPEEvidencePrediction:
        values = _strict_mapping(
            payload,
            required={
                "evidence_id",
                "owner_prediction_id",
                "class_name",
                "bbox",
                "confidence",
            },
            context="PPE evidence prediction",
        )
        return cls(
            evidence_id=_non_empty_string(values["evidence_id"], "evidence_id"),
            owner_prediction_id=(
                _identifier(values["owner_prediction_id"], "owner_prediction_id")
                if values["owner_prediction_id"] is not None
                else None
            ),
            class_name=_non_empty_string(values["class_name"], "class_name"),
            bbox=PersonBox.from_sequence(values["bbox"]),
            confidence=_number(values["confidence"], "evidence confidence"),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "evidence_id": self.evidence_id,
            "owner_prediction_id": self.owner_prediction_id,
            "class_name": self.class_name,
            "bbox": self.bbox.as_list(),
            "confidence": self.confidence,
        }


@dataclass(frozen=True, slots=True)
class PPEFramePrediction:
    frame_id: str
    workers: tuple[PPEWorkerPrediction, ...]
    ppe_evidence: tuple[PPEEvidencePrediction, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.frame_id, str) or not self.frame_id.strip():
            raise ValueError("Prediction frame_id must not be empty.")
        if not all(isinstance(worker, PPEWorkerPrediction) for worker in self.workers):
            raise ValueError("Prediction workers must contain PPEWorkerPrediction values.")
        if not all(isinstance(evidence, PPEEvidencePrediction) for evidence in self.ppe_evidence):
            raise ValueError("Prediction evidence must contain PPEEvidencePrediction values.")
        prediction_ids = [worker.prediction_id for worker in self.workers]
        if len(prediction_ids) != len(set(prediction_ids)):
            raise ValueError(f"Prediction worker IDs must be unique in frame {self.frame_id}.")
        evidence_ids = [evidence.evidence_id for evidence in self.ppe_evidence]
        if len(evidence_ids) != len(set(evidence_ids)):
            raise ValueError(f"Prediction evidence IDs must be unique in frame {self.frame_id}.")
        known_workers = set(prediction_ids)
        for evidence in self.ppe_evidence:
            if (
                evidence.owner_prediction_id is not None
                and evidence.owner_prediction_id not in known_workers
            ):
                raise ValueError(
                    f"Predicted evidence {evidence.evidence_id} refers to unknown prediction "
                    f"worker {evidence.owner_prediction_id}."
                )

    @classmethod
    def from_dict(cls, payload: object) -> PPEFramePrediction:
        values = _strict_mapping(
            payload,
            required={"frame_id", "workers"},
            optional={"ppe_evidence"},
            context="PPE frame prediction",
        )
        raw_workers = _list(values["workers"], "predicted workers")
        raw_evidence = _list(values.get("ppe_evidence", []), "predicted PPE evidence")
        return cls(
            frame_id=_non_empty_string(values["frame_id"], "frame_id"),
            workers=tuple(PPEWorkerPrediction.from_dict(item) for item in raw_workers),
            ppe_evidence=tuple(PPEEvidencePrediction.from_dict(item) for item in raw_evidence),
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "frame_id": self.frame_id,
            "workers": [worker.as_dict() for worker in self.workers],
            "ppe_evidence": [evidence.as_dict() for evidence in self.ppe_evidence],
        }


@dataclass(frozen=True, slots=True)
class BinaryStatusMetrics:
    true_positives: int
    false_positives: int
    false_negatives: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True, slots=True)
class VisibilityStatusMetrics:
    samples: int
    known_ground_truth: int
    unknown_ground_truth: int
    correct_known: int
    wrong_polarity: int
    abstentions_on_known: int
    decisions_on_unknown: int


@dataclass(frozen=True, slots=True)
class PPEStatusMetrics:
    ground_truth_samples: int
    matched_worker_samples: int
    unmatched_worker_samples: int
    known_ground_truth: int
    unknown_ground_truth: int
    correct_known: int
    wrong_polarity: int
    abstentions_on_known: int
    decisions_on_unknown: int
    unknown_agreements: int
    unknown_predictions: int
    exact_matches: int
    exact_accuracy: float
    decision_coverage: float
    known_accuracy_including_abstentions: float
    selective_accuracy: float
    present: BinaryStatusMetrics
    missing: BinaryStatusMetrics
    confusion: dict[str, dict[str, int]]
    by_visibility: dict[str, VisibilityStatusMetrics]


@dataclass(frozen=True, slots=True)
class WorkerMatchingMetrics:
    annotated_workers: int
    predicted_workers: int
    matched_workers: int
    false_positive_workers: int
    false_negative_workers: int
    precision: float
    recall: float
    f1: float
    mean_iou: float


@dataclass(frozen=True, slots=True)
class PPEWorkerMatch:
    ground_truth_index: int
    prediction_index: int
    worker_id: str
    prediction_id: str
    iou: float


@dataclass(frozen=True, slots=True)
class PPEFrameMetrics:
    frame_id: str
    split: str
    annotated_workers: int
    predicted_workers: int
    matched_workers: int
    false_positive_workers: int
    false_negative_workers: int
    reported_status_conflicts: int
    evidence_polarity_conflicts: int
    matches: tuple[PPEWorkerMatch, ...]


@dataclass(frozen=True, slots=True)
class EvidenceItemMetrics:
    annotated: int
    predicted: int
    ignored_predictions: int
    matched: int
    false_positives: int
    false_negatives: int
    ownership_correct: int
    ownership_errors: int
    unresolved_predicted_owners: int
    ownership_accuracy: float


@dataclass(frozen=True, slots=True)
class PPEEvidenceMetrics:
    overall: EvidenceItemMetrics
    per_item: dict[str, EvidenceItemMetrics]
    reported_status_conflicts: int
    evidence_polarity_conflicts: int


@dataclass(frozen=True, slots=True)
class PPEEvaluationReport:
    report_version: str
    manifest_name: str
    manifest_schema_version: str
    evaluated_frames: int
    frames_by_split: dict[str, int]
    worker_iou_threshold: float
    evidence_iou_threshold: float
    worker_matching: WorkerMatchingMetrics
    status_overall: PPEStatusMetrics
    status_per_item: dict[str, PPEStatusMetrics]
    evidence: PPEEvidenceMetrics
    frames: tuple[PPEFrameMetrics, ...]
    effective_config: dict[str, Any]

    def as_dict(self) -> dict[str, object]:
        payload = to_jsonable(asdict(self))
        if not isinstance(payload, dict):  # pragma: no cover - guarded by dataclass shape
            raise TypeError("PPE report did not serialize to a JSON object.")
        return payload


@dataclass(slots=True)
class _StatusAccumulator:
    matched_samples: int
    known_ground_truth: int
    unknown_ground_truth: int
    correct_known: int
    wrong_polarity: int
    abstentions_on_known: int
    decisions_on_unknown: int
    unknown_agreements: int
    unknown_predictions: int
    exact_matches: int
    confusion: dict[str, dict[str, int]]
    by_visibility: dict[str, dict[str, int]]

    @classmethod
    def empty(cls) -> _StatusAccumulator:
        confusion = {
            expected.value: {predicted.value: 0 for predicted in PPEStatus}
            for expected in PPEStatus
        }
        visibility_template = {
            "samples": 0,
            "known_ground_truth": 0,
            "unknown_ground_truth": 0,
            "correct_known": 0,
            "wrong_polarity": 0,
            "abstentions_on_known": 0,
            "decisions_on_unknown": 0,
        }
        return cls(
            matched_samples=0,
            known_ground_truth=0,
            unknown_ground_truth=0,
            correct_known=0,
            wrong_polarity=0,
            abstentions_on_known=0,
            decisions_on_unknown=0,
            unknown_agreements=0,
            unknown_predictions=0,
            exact_matches=0,
            confusion=confusion,
            by_visibility={
                visibility.value: dict(visibility_template) for visibility in PPEVisibility
            },
        )

    def add(self, expected: PPEStatus, predicted: PPEStatus, visibility: PPEVisibility) -> None:
        self.matched_samples += 1
        self.confusion[expected.value][predicted.value] += 1
        bucket = self.by_visibility[visibility.value]
        bucket["samples"] += 1
        if predicted is PPEStatus.UNKNOWN:
            self.unknown_predictions += 1
        if predicted is expected:
            self.exact_matches += 1

        if expected is PPEStatus.UNKNOWN:
            self.unknown_ground_truth += 1
            bucket["unknown_ground_truth"] += 1
            if predicted is PPEStatus.UNKNOWN:
                self.unknown_agreements += 1
            else:
                self.decisions_on_unknown += 1
                bucket["decisions_on_unknown"] += 1
            return

        self.known_ground_truth += 1
        bucket["known_ground_truth"] += 1
        if predicted is expected:
            self.correct_known += 1
            bucket["correct_known"] += 1
        elif predicted is PPEStatus.UNKNOWN:
            self.abstentions_on_known += 1
            bucket["abstentions_on_known"] += 1
        else:
            self.wrong_polarity += 1
            bucket["wrong_polarity"] += 1


@dataclass(slots=True)
class _EvidenceAccumulator:
    annotated: int = 0
    predicted: int = 0
    ignored_predictions: int = 0
    matched: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    ownership_correct: int = 0
    ownership_errors: int = 0
    unresolved_predicted_owners: int = 0

    def add(self, other: _EvidenceAccumulator) -> None:
        for name in (
            "annotated",
            "predicted",
            "ignored_predictions",
            "matched",
            "false_positives",
            "false_negatives",
            "ownership_correct",
            "ownership_errors",
            "unresolved_predicted_owners",
        ):
            setattr(self, name, getattr(self, name) + getattr(other, name))


def evaluate_ppe_predictions(
    manifest: PPEEvaluationManifest,
    predictions_by_frame: dict[str, PPEFramePrediction],
    *,
    worker_iou_threshold: float = 0.5,
    evidence_iou_threshold: float = 0.25,
    effective_config: dict[str, Any] | None = None,
) -> PPEEvaluationReport:
    """Evaluate explicit PPE states without treating UNKNOWN as a negative label."""

    _validate_iou_threshold(worker_iou_threshold, "worker_iou_threshold")
    _validate_iou_threshold(evidence_iou_threshold, "evidence_iou_threshold")
    if not manifest.frames:
        raise ValueError("At least one complete PPE annotation frame is required.")
    if manifest.annotation_status is not AnnotationStatus.COMPLETE:
        raise ValueError("The PPE manifest is draft. Complete and review it before scoring.")
    draft_frames = [
        frame.frame_id
        for frame in manifest.frames
        if frame.annotation_status is not AnnotationStatus.COMPLETE
    ]
    if draft_frames:
        raise ValueError("Draft PPE frame records cannot be scored: " + ", ".join(draft_frames[:3]))

    expected_frame_ids = {frame.frame_id for frame in manifest.frames}
    received_frame_ids = set(predictions_by_frame)
    missing_predictions = sorted(expected_frame_ids - received_frame_ids)
    extra_predictions = sorted(received_frame_ids - expected_frame_ids)
    if missing_predictions:
        raise ValueError(
            "Every annotated frame requires an explicit prediction record, including empty "
            f"results. Missing: {', '.join(missing_predictions[:3])}."
        )
    if extra_predictions:
        raise ValueError(
            "Prediction records are not present in the PPE manifest: "
            + ", ".join(extra_predictions[:3])
        )

    per_item_accumulators = {item: _StatusAccumulator.empty() for item in PPE_ITEMS}
    overall_status = _StatusAccumulator.empty()
    evidence_by_item = {item: _EvidenceAccumulator() for item in PPE_ITEMS}
    overall_evidence = _EvidenceAccumulator()
    frame_metrics: list[PPEFrameMetrics] = []
    frames_by_split = {"train": 0, "validation": 0, "test": 0}
    total_annotated_workers = 0
    total_predicted_workers = 0
    total_matched_workers = 0
    total_worker_iou = 0.0
    total_reported_conflicts = 0
    total_evidence_conflicts = 0

    for frame in manifest.frames:
        prediction = predictions_by_frame[frame.frame_id]
        if prediction.frame_id != frame.frame_id:
            raise ValueError(
                f"Prediction mapping key {frame.frame_id} contains record for "
                f"{prediction.frame_id}."
            )
        _validate_predictions_inside_frame(prediction, frame.width, frame.height)
        frames_by_split[frame.split.value] += 1
        person_predictions = [PersonPrediction(worker.bbox, 1.0) for worker in prediction.workers]
        matching = match_person_boxes(
            [worker.bbox for worker in frame.workers],
            person_predictions,
            iou_threshold=worker_iou_threshold,
        )
        total_annotated_workers += len(frame.workers)
        total_predicted_workers += len(prediction.workers)
        total_matched_workers += len(matching.matches)
        total_worker_iou += sum(match.iou for match in matching.matches)

        worker_matches: list[PPEWorkerMatch] = []
        predicted_owner_to_ground_truth: dict[str, str] = {}
        for match in matching.matches:
            expected_worker = frame.workers[match.ground_truth_index]
            predicted_worker = prediction.workers[match.prediction_index]
            predicted_owner_to_ground_truth[predicted_worker.prediction_id] = (
                expected_worker.worker_id
            )
            worker_matches.append(
                PPEWorkerMatch(
                    ground_truth_index=match.ground_truth_index,
                    prediction_index=match.prediction_index,
                    worker_id=expected_worker.worker_id,
                    prediction_id=predicted_worker.prediction_id,
                    iou=match.iou,
                )
            )
            for item in PPE_ITEMS:
                annotation = expected_worker.ppe[item]
                item_prediction = predicted_worker.ppe[item]
                per_item_accumulators[item].add(
                    annotation.status,
                    item_prediction.status,
                    annotation.visibility,
                )
                overall_status.add(
                    annotation.status,
                    item_prediction.status,
                    annotation.visibility,
                )

        frame_reported_conflicts = sum(
            item_prediction.conflict
            for worker in prediction.workers
            for item_prediction in worker.ppe.values()
        )
        frame_evidence_conflicts = _count_evidence_polarity_conflicts(prediction)
        total_reported_conflicts += frame_reported_conflicts
        total_evidence_conflicts += frame_evidence_conflicts

        frame_evidence = _evaluate_frame_evidence(
            frame.ppe_evidence,
            prediction.ppe_evidence,
            predicted_owner_to_ground_truth,
            unknown_owner_items={
                (worker.worker_id, item)
                for worker in frame.workers
                for item, annotation in worker.ppe.items()
                if annotation.status is PPEStatus.UNKNOWN
            },
            iou_threshold=evidence_iou_threshold,
        )
        for item in PPE_ITEMS:
            evidence_by_item[item].add(frame_evidence[item])
            overall_evidence.add(frame_evidence[item])

        frame_metrics.append(
            PPEFrameMetrics(
                frame_id=frame.frame_id,
                split=frame.split.value,
                annotated_workers=len(frame.workers),
                predicted_workers=len(prediction.workers),
                matched_workers=len(matching.matches),
                false_positive_workers=len(matching.unmatched_predictions),
                false_negative_workers=len(matching.unmatched_ground_truth),
                reported_status_conflicts=frame_reported_conflicts,
                evidence_polarity_conflicts=frame_evidence_conflicts,
                matches=tuple(worker_matches),
            )
        )

    false_positive_workers = total_predicted_workers - total_matched_workers
    false_negative_workers = total_annotated_workers - total_matched_workers
    worker_precision = _ratio(total_matched_workers, total_predicted_workers)
    worker_recall = _ratio(total_matched_workers, total_annotated_workers)
    worker_matching = WorkerMatchingMetrics(
        annotated_workers=total_annotated_workers,
        predicted_workers=total_predicted_workers,
        matched_workers=total_matched_workers,
        false_positive_workers=false_positive_workers,
        false_negative_workers=false_negative_workers,
        precision=worker_precision,
        recall=worker_recall,
        f1=_f1(worker_precision, worker_recall),
        mean_iou=_ratio(total_worker_iou, total_matched_workers),
    )

    status_per_item = {
        item: _finish_status_metrics(
            accumulator,
            ground_truth_samples=total_annotated_workers,
        )
        for item, accumulator in per_item_accumulators.items()
    }
    evidence_per_item = {
        item: _finish_evidence_metrics(accumulator)
        for item, accumulator in evidence_by_item.items()
    }
    config_payload = to_jsonable(effective_config or {})
    if not isinstance(config_payload, dict):
        raise ValueError("effective_config must serialize to a JSON object.")
    try:
        json.dumps(config_payload, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("effective_config must be standard JSON serializable.") from exc
    return PPEEvaluationReport(
        report_version=PPE_EVALUATION_REPORT_VERSION,
        manifest_name=manifest.name,
        manifest_schema_version=manifest.schema_version,
        evaluated_frames=len(manifest.frames),
        frames_by_split=frames_by_split,
        worker_iou_threshold=worker_iou_threshold,
        evidence_iou_threshold=evidence_iou_threshold,
        worker_matching=worker_matching,
        status_overall=_finish_status_metrics(
            overall_status,
            ground_truth_samples=total_annotated_workers * len(PPE_ITEMS),
        ),
        status_per_item=status_per_item,
        evidence=PPEEvidenceMetrics(
            overall=_finish_evidence_metrics(overall_evidence),
            per_item=evidence_per_item,
            reported_status_conflicts=total_reported_conflicts,
            evidence_polarity_conflicts=total_evidence_conflicts,
        ),
        frames=tuple(frame_metrics),
        effective_config=config_payload,
    )


def _finish_status_metrics(
    accumulator: _StatusAccumulator,
    *,
    ground_truth_samples: int,
) -> PPEStatusMetrics:
    decisions = accumulator.correct_known + accumulator.wrong_polarity
    present = _binary_metrics(accumulator.confusion, PPEStatus.PRESENT)
    missing = _binary_metrics(accumulator.confusion, PPEStatus.MISSING)
    by_visibility = {
        name: VisibilityStatusMetrics(**values)
        for name, values in accumulator.by_visibility.items()
    }
    return PPEStatusMetrics(
        ground_truth_samples=ground_truth_samples,
        matched_worker_samples=accumulator.matched_samples,
        unmatched_worker_samples=ground_truth_samples - accumulator.matched_samples,
        known_ground_truth=accumulator.known_ground_truth,
        unknown_ground_truth=accumulator.unknown_ground_truth,
        correct_known=accumulator.correct_known,
        wrong_polarity=accumulator.wrong_polarity,
        abstentions_on_known=accumulator.abstentions_on_known,
        decisions_on_unknown=accumulator.decisions_on_unknown,
        unknown_agreements=accumulator.unknown_agreements,
        unknown_predictions=accumulator.unknown_predictions,
        exact_matches=accumulator.exact_matches,
        exact_accuracy=_ratio(accumulator.exact_matches, accumulator.matched_samples),
        decision_coverage=_ratio(decisions, accumulator.known_ground_truth),
        known_accuracy_including_abstentions=_ratio(
            accumulator.correct_known,
            accumulator.known_ground_truth,
        ),
        selective_accuracy=_ratio(accumulator.correct_known, decisions),
        present=present,
        missing=missing,
        confusion=accumulator.confusion,
        by_visibility=by_visibility,
    )


def _binary_metrics(
    confusion: dict[str, dict[str, int]],
    target: PPEStatus,
) -> BinaryStatusMetrics:
    opposite = PPEStatus.MISSING if target is PPEStatus.PRESENT else PPEStatus.PRESENT
    true_positives = confusion[target.value][target.value]
    false_positives = confusion[opposite.value][target.value]
    false_negatives = sum(
        count for predicted, count in confusion[target.value].items() if predicted != target.value
    )
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    return BinaryStatusMetrics(
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
    )


def _evaluate_frame_evidence(
    ground_truth: tuple[Any, ...],
    predictions: tuple[PPEEvidencePrediction, ...],
    predicted_owner_to_ground_truth: dict[str, str],
    *,
    unknown_owner_items: set[tuple[str, str]],
    iou_threshold: float,
) -> dict[str, _EvidenceAccumulator]:
    result = {item: _EvidenceAccumulator() for item in PPE_ITEMS}
    for item in PPE_ITEMS:
        expected_indices = [
            index for index, evidence in enumerate(ground_truth) if evidence.item == item
        ]
        accumulator = result[item]
        predicted_indices: list[int] = []
        for index, evidence in enumerate(predictions):
            if evidence.item != item:
                continue
            resolved_owner = (
                predicted_owner_to_ground_truth.get(evidence.owner_prediction_id)
                if evidence.owner_prediction_id is not None
                else None
            )
            overlaps_known_other_owner = any(
                expected.item == item
                and expected.class_name == evidence.class_name
                and expected.owner_worker_id != resolved_owner
                and box_iou(expected.bbox, evidence.bbox) >= iou_threshold
                for expected in ground_truth
            )
            if (
                resolved_owner is not None
                and (resolved_owner, item) in unknown_owner_items
                and not overlaps_known_other_owner
            ):
                accumulator.ignored_predictions += 1
                continue
            predicted_indices.append(index)
        accumulator.annotated = len(expected_indices)
        accumulator.predicted = len(predicted_indices)
        candidates: list[tuple[float, int, int]] = []
        for expected_index in expected_indices:
            expected = ground_truth[expected_index]
            for predicted_index in predicted_indices:
                predicted = predictions[predicted_index]
                if predicted.class_name != expected.class_name:
                    continue
                iou = box_iou(expected.bbox, predicted.bbox)
                if iou >= iou_threshold:
                    candidates.append((iou, expected_index, predicted_index))

        matches = _maximum_cardinality_evidence_matches(candidates, expected_indices)
        used_expected = {expected_index for expected_index, _ in matches}
        for expected_index, predicted_index in matches:
            expected = ground_truth[expected_index]
            predicted = predictions[predicted_index]
            resolved_owner = predicted_owner_to_ground_truth.get(predicted.owner_prediction_id)
            if resolved_owner is None:
                accumulator.unresolved_predicted_owners += 1
            elif resolved_owner == expected.owner_worker_id:
                accumulator.ownership_correct += 1
            else:
                accumulator.ownership_errors += 1

        accumulator.matched = len(used_expected)
        accumulator.false_negatives = accumulator.annotated - accumulator.matched
        accumulator.false_positives = accumulator.predicted - accumulator.matched
    return result


def _maximum_cardinality_evidence_matches(
    candidates: list[tuple[float, int, int]],
    expected_indices: list[int],
) -> tuple[tuple[int, int], ...]:
    """Return deterministic maximum-cardinality matches with IoU-preferred edges."""

    adjacency: dict[int, list[tuple[int, float]]] = {index: [] for index in expected_indices}
    for iou, expected_index, predicted_index in candidates:
        adjacency[expected_index].append((predicted_index, iou))
    for edges in adjacency.values():
        edges.sort(key=lambda edge: (-edge[1], edge[0]))

    predicted_to_expected: dict[int, int] = {}

    def augment(expected_index: int, seen_expected: set[int], seen_predicted: set[int]) -> bool:
        if expected_index in seen_expected:
            return False
        seen_expected.add(expected_index)
        for predicted_index, _ in adjacency[expected_index]:
            if predicted_index in seen_predicted:
                continue
            seen_predicted.add(predicted_index)
            previous = predicted_to_expected.get(predicted_index)
            if previous is None or augment(previous, seen_expected, seen_predicted):
                predicted_to_expected[predicted_index] = expected_index
                return True
        return False

    ordered_expected = sorted(expected_indices, key=lambda index: (len(adjacency[index]), index))
    for expected_index in ordered_expected:
        augment(expected_index, set(), set())
    return tuple(
        sorted(
            (expected_index, predicted_index)
            for predicted_index, expected_index in predicted_to_expected.items()
        )
    )


def _finish_evidence_metrics(accumulator: _EvidenceAccumulator) -> EvidenceItemMetrics:
    resolved = accumulator.ownership_correct + accumulator.ownership_errors
    return EvidenceItemMetrics(
        annotated=accumulator.annotated,
        predicted=accumulator.predicted,
        ignored_predictions=accumulator.ignored_predictions,
        matched=accumulator.matched,
        false_positives=accumulator.false_positives,
        false_negatives=accumulator.false_negatives,
        ownership_correct=accumulator.ownership_correct,
        ownership_errors=accumulator.ownership_errors,
        unresolved_predicted_owners=accumulator.unresolved_predicted_owners,
        ownership_accuracy=_ratio(accumulator.ownership_correct, resolved),
    )


def _count_evidence_polarity_conflicts(prediction: PPEFramePrediction) -> int:
    statuses: dict[tuple[str, str], set[PPEStatus]] = {}
    for evidence in prediction.ppe_evidence:
        if evidence.owner_prediction_id is None:
            continue
        statuses.setdefault((evidence.owner_prediction_id, evidence.item), set()).add(
            evidence.status
        )
    return sum(
        PPEStatus.PRESENT in values and PPEStatus.MISSING in values for values in statuses.values()
    )


def _validate_predictions_inside_frame(
    prediction: PPEFramePrediction,
    width: int,
    height: int,
) -> None:
    for worker in prediction.workers:
        if worker.bbox.x2 > width or worker.bbox.y2 > height:
            raise ValueError(
                f"Predicted worker box exceeds frame dimensions: {prediction.frame_id}."
            )
    for evidence in prediction.ppe_evidence:
        if evidence.bbox.x2 > width or evidence.bbox.y2 > height:
            raise ValueError(
                f"Predicted PPE evidence box exceeds frame dimensions: {prediction.frame_id}."
            )


def _validate_iou_threshold(value: float, name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not isfinite(value)
        or not 0.0 < value <= 1.0
    ):
        raise ValueError(f"{name} must be greater than 0 and at most 1.")


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0


def _strict_mapping(
    value: object,
    *,
    required: set[str],
    context: str,
    optional: set[str] | None = None,
) -> dict[str, Any]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be an object with string keys.")
    allowed = required | (optional or set())
    missing = sorted(required - set(value))
    unknown = sorted(set(value) - allowed)
    if missing:
        raise ValueError(f"{context} is missing required field(s): {', '.join(missing)}.")
    if unknown:
        raise ValueError(f"{context} contains unknown field(s): {', '.join(unknown)}.")
    return value


def _list(value: object, context: str) -> list[Any]:
    if not isinstance(value, list):
        raise ValueError(f"{context} must be an array.")
    return value


def _non_empty_string(value: object, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string.")
    return value


def _identifier(value: object, context: str) -> str:
    if isinstance(value, bool) or not isinstance(value, str | int):
        raise ValueError(f"{context} must be a non-empty string or integer.")
    result = str(value)
    if not result.strip():
        raise ValueError(f"{context} must not be empty.")
    return result


def _number(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{context} must be numeric.")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{context} must be finite.")
    return result
