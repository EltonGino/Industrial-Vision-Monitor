from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

from src.evaluation.ppe_inference_evaluation import PPEInferenceEvaluationResult
from src.evaluation.serialization import write_json_report
from src.ppe.profile import PPE_ITEMS


@dataclass(frozen=True, slots=True)
class PPEVariantSummary:
    name: str
    variant_hash: str
    evaluated_frames: int
    known_status_samples: int
    macro_status_f1: float
    known_accuracy_including_abstentions: float
    selective_accuracy: float
    decision_coverage: float
    unknown_prediction_rate: float
    decisions_on_unknown: int
    evidence_false_positives: int
    evidence_false_negatives: int
    evidence_ignored_predictions: int
    ownership_errors: int
    unresolved_owners: int
    status_conflicts: int
    inference_fps: float
    report_json: str


@dataclass(frozen=True, slots=True)
class PPEAblationReport:
    report_version: str
    manifest_name: str
    manifest_hash: str
    split: str
    variants: tuple[PPEVariantSummary, ...]
    interpretation: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def summarize_ppe_variant(
    name: str,
    result: PPEInferenceEvaluationResult,
    *,
    report_json: Path,
) -> PPEVariantSummary:
    status = result.report.status_overall
    evidence = result.report.evidence.overall
    return PPEVariantSummary(
        name=name,
        variant_hash=result.variant_hash,
        evaluated_frames=result.report.evaluated_frames,
        known_status_samples=status.known_ground_truth,
        macro_status_f1=_supported_macro_f1(result),
        known_accuracy_including_abstentions=status.known_accuracy_including_abstentions,
        selective_accuracy=status.selective_accuracy,
        decision_coverage=status.decision_coverage,
        unknown_prediction_rate=(
            status.unknown_predictions / status.matched_worker_samples
            if status.matched_worker_samples
            else 0.0
        ),
        decisions_on_unknown=status.decisions_on_unknown,
        evidence_false_positives=evidence.false_positives,
        evidence_false_negatives=evidence.false_negatives,
        evidence_ignored_predictions=evidence.ignored_predictions,
        ownership_errors=evidence.ownership_errors,
        unresolved_owners=evidence.unresolved_predicted_owners,
        status_conflicts=result.report.evidence.reported_status_conflicts,
        inference_fps=(
            result.report.evaluated_frames / result.inference_seconds
            if result.inference_seconds > 0
            else 0.0
        ),
        report_json=str(report_json),
    )


def write_ppe_ablation_reports(
    report: PPEAblationReport,
    *,
    json_path: Path,
    markdown_path: Path,
) -> None:
    write_json_report(json_path, report.as_dict())
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(ppe_ablation_markdown(report), encoding="utf-8")


def ppe_ablation_markdown(report: PPEAblationReport) -> str:
    lines = [
        "# PPE controlled ablation",
        "",
        f"- Manifest: `{report.manifest_name}`",
        f"- Manifest content hash: `{report.manifest_hash}`",
        f"- Split: `{report.split}`",
        "- Worker input: manually reviewed ground-truth boxes",
        "",
        "> Compare the error profile and runtime together. The highest aggregate score is not "
        "an automatic deployment recommendation.",
        "",
        "| Variant | Macro status F1 | Known accuracy | Coverage | Unknown rate | "
        "Evidence FP/FN/ignored | Ownership errors | Unresolved owners | Conflicts | FPS |",
        "| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
    ]
    for item in report.variants:
        lines.append(
            f"| {item.name} | {item.macro_status_f1:.4f} | "
            f"{item.known_accuracy_including_abstentions:.4f} | "
            f"{item.decision_coverage:.4f} | {item.unknown_prediction_rate:.4f} | "
            f"{item.evidence_false_positives}/{item.evidence_false_negatives}/"
            f"{item.evidence_ignored_predictions} | "
            f"{item.ownership_errors} | {item.unresolved_owners} | "
            f"{item.status_conflicts} | "
            f"{item.inference_fps:.3f} |"
        )
    lines.extend(["", report.interpretation, ""])
    return "\n".join(lines)


def _supported_macro_f1(result: PPEInferenceEvaluationResult) -> float:
    values: list[float] = []
    for item in PPE_ITEMS:
        metrics = result.report.status_per_item[item]
        if metrics.present.true_positives + metrics.present.false_negatives:
            values.append(metrics.present.f1)
        if metrics.missing.true_positives + metrics.missing.false_negatives:
            values.append(metrics.missing.f1)
    return sum(values) / len(values) if values else 0.0
