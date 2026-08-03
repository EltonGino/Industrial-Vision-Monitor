from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.ppe_manifest import PPEEvaluationManifest  # noqa: E402
from src.training import (  # noqa: E402
    PPETrainingError,
    export_ppe_training_dataset,
    load_worker_crop_config,
    plan_ppe_training_export,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and optionally export complete manual PPE evidence to an Ultralytics "
            "dataset. The default is a non-mutating dry run."
        )
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("data/annotations/ppe_evaluation.json")
    )
    parser.add_argument("--output", type=Path, default=Path("data/processed/training/ppe_dataset"))
    parser.add_argument(
        "--detection-config",
        type=Path,
        default=Path("configs/detection.yaml"),
        help="Production detection YAML supplying the exact worker-crop geometry.",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Copy reviewed images and write labels. Without this flag, only print a plan.",
    )
    parser.add_argument(
        "--acknowledge-data-authorization",
        action="store_true",
        help=(
            "Confirm consent/authorization, data usage rights, privacy/access controls, and "
            "retention requirements for every source frame."
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        manifest_path = _rooted(args.manifest)
        manifest = PPEEvaluationManifest.load(manifest_path)
        crop_config = load_worker_crop_config(_rooted(args.detection_config))
        plan = plan_ppe_training_export(
            manifest,
            manifest_path=manifest_path,
            output_dir=args.output,
            project_root=ROOT,
            worker_crop_config=crop_config,
        )
        if not args.export:
            print(json.dumps(plan.to_dict(), indent=2))
            print("Dry run only: no workplace images or labels were copied.")
            return 0
        if not args.acknowledge_data_authorization:
            raise PPETrainingError(
                "--export also requires --acknowledge-data-authorization after footage and "
                "privacy review."
            )
        result = export_ppe_training_dataset(
            plan,
            acknowledged_data_authorization=args.acknowledge_data_authorization,
        )
    except (FileNotFoundError, ValueError, PPETrainingError) as exc:
        print(f"PPE dataset export error: {exc}", file=sys.stderr)
        return 2

    print(f"Dataset YAML: {result.dataset_yaml}")
    print(f"Export manifest: {result.export_manifest}")
    print(f"Dataset YAML SHA-256: {result.dataset_yaml_sha256}")
    print(f"Dataset content SHA-256: {result.dataset_content_sha256}")
    print(f"Export manifest SHA-256: {result.export_manifest_sha256}")
    print(
        f"Exported {result.exported_images} images, {result.exported_boxes} manual boxes, "
        f"and {result.reviewed_background_frames} reviewed background frames."
    )
    if result.skipped_worker_frames_without_evidence:
        print(
            "Skipped worker frames without manual PPE evidence: "
            + ", ".join(result.skipped_worker_frames_without_evidence)
        )
    if result.skipped_frames_with_visible_unknowns:
        print(
            "Skipped frames with visible/partially-visible reviewer-unknown PPE: "
            + ", ".join(result.skipped_frames_with_visible_unknowns)
        )
    if result.skipped_worker_crops:
        print("Skipped worker crops: " + ", ".join(result.skipped_worker_crops))
    return 0


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
