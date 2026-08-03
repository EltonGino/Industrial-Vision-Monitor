from __future__ import annotations

from pathlib import Path

from src.evaluation.ppe_inference_evaluation import PPEInferenceEvaluationResult
from src.evaluation.serialization import write_json_report
from src.ppe.profile import PPE_ITEMS


def write_ppe_inference_reports(
    result: PPEInferenceEvaluationResult,
    *,
    predictions_path: Path,
    json_path: Path,
    markdown_path: Path,
) -> None:
    result.predictions.save(predictions_path)
    write_json_report(json_path, result.report.as_dict())
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(ppe_evaluation_markdown(result), encoding="utf-8")


def ppe_evaluation_markdown(result: PPEInferenceEvaluationResult) -> str:
    report = result.report
    overall = report.status_overall
    lines = [
        "# PPE recognition and ownership evaluation",
        "",
        f"- Manifest: `{report.manifest_name}`",
        f"- Manifest content hash: `{result.manifest_hash}`",
        f"- Evaluated frames: {report.evaluated_frames}",
        f"- Variant hash: `{result.variant_hash}`",
        "- Worker input: manually reviewed ground-truth boxes",
        "- Temporal smoothing: disabled for independent sampled frames",
        f"- Known-status decision coverage: {overall.decision_coverage:.4f}",
        f"- Known-status accuracy including abstentions: "
        f"{overall.known_accuracy_including_abstentions:.4f}",
        f"- Selective accuracy when the system made a decision: {overall.selective_accuracy:.4f}",
        f"- Decisions on reviewer-unknown samples: {overall.decisions_on_unknown}",
        f"- Mean inference FPS: {_fps(result):.4f}",
        "",
        "> This report isolates PPE recognition and association. It does not measure person "
        "detection, tracking, temporal alert quality, or deployment safety accuracy.",
        "",
        "## Per-item status metrics",
        "",
        "| Item | Known | Unknown GT | Present P/R/F1 | Missing P/R/F1 | "
        "Abstentions | Wrong polarity |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: |",
    ]
    for item in PPE_ITEMS:
        metrics = report.status_per_item[item]
        lines.append(
            f"| {item} | {metrics.known_ground_truth} | {metrics.unknown_ground_truth} | "
            f"{metrics.present.precision:.3f}/{metrics.present.recall:.3f}/"
            f"{metrics.present.f1:.3f} | "
            f"{metrics.missing.precision:.3f}/{metrics.missing.recall:.3f}/"
            f"{metrics.missing.f1:.3f} | {metrics.abstentions_on_known} | "
            f"{metrics.wrong_polarity} |"
        )
    evidence = report.evidence.overall
    lines.extend(
        [
            "",
            "## Evidence and ownership",
            "",
            f"- Annotated evidence boxes: {evidence.annotated}",
            f"- Total fused evidence predictions: "
            f"{evidence.predicted + evidence.ignored_predictions}",
            f"- Scored fused evidence predictions: {evidence.predicted}",
            f"- Predictions ignored on reviewer-unknown worker/items: "
            f"{evidence.ignored_predictions}",
            f"- Matched evidence boxes: {evidence.matched}",
            f"- Evidence false positives: {evidence.false_positives}",
            f"- Evidence false negatives: {evidence.false_negatives}",
            f"- Correct resolved owners: {evidence.ownership_correct}",
            f"- Cross-worker ownership errors: {evidence.ownership_errors}",
            f"- Unresolved predicted owners: {evidence.unresolved_predicted_owners}",
            f"- Ownership accuracy on resolved matches: {evidence.ownership_accuracy:.4f}",
            f"- Reported worker/item conflicts: {report.evidence.reported_status_conflicts}",
            f"- Opposite-polarity evidence conflicts: "
            f"{report.evidence.evidence_polarity_conflicts}",
            "",
        ]
    )
    return "\n".join(lines)


def _fps(result: PPEInferenceEvaluationResult) -> float:
    return (
        result.report.evaluated_frames / result.inference_seconds
        if result.inference_seconds > 0
        else 0.0
    )
