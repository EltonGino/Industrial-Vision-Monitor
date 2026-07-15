from __future__ import annotations

from pathlib import Path

from src.evaluation.metrics import PersonEvaluationReport
from src.evaluation.serialization import write_json_report


def write_person_evaluation_reports(
    report: PersonEvaluationReport,
    *,
    json_path: Path,
    markdown_path: Path | None = None,
) -> None:
    write_json_report(json_path, report.as_dict())
    if markdown_path is not None:
        markdown_path.parent.mkdir(parents=True, exist_ok=True)
        markdown_path.write_text(person_evaluation_markdown(report), encoding="utf-8")


def person_evaluation_markdown(report: PersonEvaluationReport) -> str:
    counts = report.counts
    lines = [
        "# Person detection evaluation",
        "",
        f"- Manifest: `{report.manifest_name}`",
        f"- Evaluated frames: {report.evaluated_frames}",
        f"- IoU threshold: {report.iou_threshold:.2f}",
        f"- Ground-truth persons: {counts.ground_truth_persons}",
        f"- Detected persons: {counts.detected_persons}",
        f"- True positives: {counts.true_positives}",
        f"- False positives: {counts.false_positives}",
        f"- False negatives: {counts.false_negatives}",
        f"- Precision: {counts.precision:.4f}",
        f"- Recall: {counts.recall:.4f}",
        f"- F1: {counts.f1:.4f}",
        "",
        "## Approximate recall by person height",
        "",
        "| Bucket | Ground truth | Matched | Missed | Recall |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for bucket in ("small", "medium", "large"):
        value = report.recall_by_size[bucket]
        lines.append(
            f"| {bucket} | {value.ground_truth} | {value.matched} | "
            f"{value.missed} | {value.recall:.4f} |"
        )
    lines.extend(
        [
            "",
            f"> {report.size_bucket_definition}",
            "",
            "## Per-frame missed detections",
            "",
            "| Frame | Source index | Missed | False positives |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for frame in report.frames:
        lines.append(
            f"| `{frame.frame_id}` | {frame.frame_index} | "
            f"{frame.missed_detections} | {frame.false_positives} |"
        )
    return "\n".join(lines) + "\n"
