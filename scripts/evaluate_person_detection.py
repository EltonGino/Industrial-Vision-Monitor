from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.config import load_person_evaluation_config  # noqa: E402
from src.evaluation.frames import OpenCvFrameLoader  # noqa: E402
from src.evaluation.manifest import AnnotationStatus, PersonEvaluationManifest  # noqa: E402
from src.evaluation.pipeline import PERSON_PRESET_NAMES, build_person_pipeline  # noqa: E402
from src.evaluation.reporting import write_person_evaluation_reports  # noqa: E402
from src.evaluation.runner import load_evaluation_frames, run_person_evaluation  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate lazy person detection against complete manual xyxy annotations."
    )
    parser.add_argument("--preset", choices=PERSON_PRESET_NAMES, default="balanced")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-markdown", type=Path)
    parser.add_argument("--comparison-dir", type=Path)
    parser.add_argument("--comparison-images", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation.yaml")
    parser.add_argument("--detection-config", type=Path, default=ROOT / "configs/detection.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_person_evaluation_config(_rooted(args.config))
    manifest_path = _rooted(args.manifest or Path(config.manifest_path))
    manifest = PersonEvaluationManifest.load(manifest_path)
    drafts = [
        entry.frame_id
        for entry in manifest.frames
        if entry.annotation_status is not AnnotationStatus.COMPLETE
    ]
    if drafts:
        raise SystemExit(
            f"Refusing evaluation: {len(drafts)} frame(s) are still drafts. "
            "Review person_boxes and mark every reviewed frame complete first."
        )
    if not manifest.frames:
        raise SystemExit("Refusing evaluation: the annotation manifest has no frames.")

    reports_dir = _rooted(Path(config.reports_dir))
    json_path = _rooted(args.output_json or reports_dir / f"person_evaluation_{args.preset}.json")
    markdown_path = _rooted(
        args.output_markdown or reports_dir / f"person_evaluation_{args.preset}.md"
    )
    comparisons_enabled = (
        config.comparison_images if args.comparison_images is None else args.comparison_images
    )
    comparison_dir = None
    if comparisons_enabled:
        comparison_dir = _rooted(args.comparison_dir or reports_dir / "comparisons" / args.preset)

    with OpenCvFrameLoader(ROOT) as loader:
        loaded = load_evaluation_frames(manifest, loader)
    detector = build_person_pipeline(_rooted(args.detection_config), args.preset)
    report = run_person_evaluation(
        manifest=manifest,
        loaded_frames=loaded,
        detector=detector,
        config=config,
        comparison_dir=comparison_dir,
    )
    write_person_evaluation_reports(
        report,
        json_path=json_path,
        markdown_path=markdown_path,
    )
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    if comparison_dir is not None:
        print(f"Comparison images: {comparison_dir}")
    print(
        f"TP={report.counts.true_positives} FP={report.counts.false_positives} "
        f"FN={report.counts.false_negatives} precision={report.counts.precision:.4f} "
        f"recall={report.counts.recall:.4f} F1={report.counts.f1:.4f}"
    )
    return 0


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
