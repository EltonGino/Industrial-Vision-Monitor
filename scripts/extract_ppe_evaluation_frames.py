from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.ppe_config import load_ppe_evaluation_config  # noqa: E402
from src.evaluation.ppe_extraction import extract_ppe_evaluation_frames  # noqa: E402
from src.evaluation.ppe_manifest import DatasetSplit  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Extract selected video frames as empty PPE annotation drafts. "
            "No model output is written as ground truth."
        )
    )
    parser.add_argument("--video", required=True, type=Path, help="Source video path.")
    parser.add_argument(
        "--frame-index",
        required=True,
        action="append",
        type=int,
        help="Zero-based frame to extract. Repeat this option for multiple frames.",
    )
    parser.add_argument(
        "--split",
        choices=tuple(split.value for split in DatasetSplit),
        help="Dataset split. Defaults to configs/evaluation.yaml.",
    )
    parser.add_argument(
        "--group-id",
        required=True,
        help="Camera/session group kept wholly inside one dataset split.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs/evaluation.yaml",
        help="Evaluation YAML configuration.",
    )
    parser.add_argument("--manifest", type=Path, help="Override the configured manifest path.")
    parser.add_argument("--images-dir", type=Path, help="Override the extracted-frame directory.")
    parser.add_argument("--name", default="Local PPE evaluation")
    parser.add_argument("--overwrite-images", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_ppe_evaluation_config(_rooted(args.config))
    manifest_path = _rooted(args.manifest or Path(config.manifest_path))
    images_dir = _rooted(args.images_dir or Path(config.frames_dir))
    split = DatasetSplit(args.split or config.default_split)
    summary = extract_ppe_evaluation_frames(
        source_video=args.video,
        frame_indexes=args.frame_index,
        split=split,
        group_id=args.group_id,
        manifest_path=manifest_path,
        images_dir=images_dir,
        root_dir=ROOT,
        manifest_name=args.name,
        overwrite_images=args.overwrite_images,
    )
    print(f"Manifest: {summary.manifest_path}")
    print(f"Images: {summary.images_dir}")
    print(f"Source SHA-256: {summary.source_sha256}")
    print(f"Split/group: {summary.split.value}/{summary.group_id}")
    print(f"Created draft entries: {summary.created_drafts}")
    print(f"Existing entries preserved: {summary.existing_entries}")
    print(f"Total entries: {summary.total_entries}")
    print(
        "No workers, PPE states, or evidence boxes were generated. Review every body region, "
        "add manual annotations, and mark a frame complete only after full-frame review."
    )
    return 0


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
