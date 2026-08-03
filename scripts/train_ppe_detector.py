from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.training import (  # noqa: E402
    PPETrainingConfig,
    PPETrainingError,
    build_ppe_training_plan,
    load_ppe_training_config,
    run_ppe_training,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate and optionally run guarded local PPE transfer learning. The default is a "
            "non-mutating dry run; model training requires two explicit flags."
        )
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ppe_training.yaml")
    parser.add_argument("--dataset-yaml", type=Path)
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--pretrained-weights")
    parser.add_argument("--pretrained-revision")
    parser.add_argument("--pretrained-sha256")
    parser.add_argument(
        "--allow-weight-download",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Allow resolution of pinned remote weights after source/license review.",
    )
    parser.add_argument("--device")
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--freeze", type=int)
    parser.add_argument("--mosaic", type=float)
    parser.add_argument("--close-mosaic", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--train",
        action="store_true",
        help="Execute training. Without this flag the command only validates and prints a plan.",
    )
    parser.add_argument(
        "--acknowledge-training-terms",
        action="store_true",
        help=(
            "Confirm model/dataset license review, authorization to train on the footage, "
            "privacy/retention review, and an independently held-out test split."
        ),
    )
    return parser.parse_args(argv)


def apply_overrides(config: PPETrainingConfig, args: argparse.Namespace) -> PPETrainingConfig:
    source_changed = (
        args.pretrained_weights is not None and args.pretrained_weights != config.pretrained.source
    )
    pretrained = replace(
        config.pretrained,
        source=args.pretrained_weights or config.pretrained.source,
        revision=(
            args.pretrained_revision
            if args.pretrained_revision is not None
            else None
            if source_changed
            else config.pretrained.revision
        ),
        sha256=(
            args.pretrained_sha256
            if args.pretrained_sha256 is not None
            else None
            if source_changed
            else config.pretrained.sha256
        ),
        allow_download=(
            args.allow_weight_download
            if args.allow_weight_download is not None
            else config.pretrained.allow_download
        ),
    )
    overrides = {
        "dataset_yaml": str(args.dataset_yaml) if args.dataset_yaml else config.dataset_yaml,
        "runs_dir": str(args.runs_dir) if args.runs_dir else config.runs_dir,
        "experiment_name": args.name or config.experiment_name,
        "pretrained": pretrained,
    }
    for field_name in (
        "device",
        "batch",
        "imgsz",
        "epochs",
        "patience",
        "freeze",
        "mosaic",
        "close_mosaic",
        "seed",
        "deterministic",
    ):
        value = getattr(args, field_name)
        overrides[field_name] = getattr(config, field_name) if value is None else value
    return replace(config, **overrides)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config_path = args.config if args.config.is_absolute() else ROOT / args.config
        config = apply_overrides(load_ppe_training_config(config_path), args)
        plan = build_ppe_training_plan(config, ROOT)
        if not args.train:
            print(json.dumps(plan.to_dict(), indent=2, default=str))
            print(
                "Dry run only: no weights were downloaded or loaded and no training output "
                "was created."
            )
            return 0
        if not args.acknowledge_training_terms:
            raise PPETrainingError(
                "--train also requires --acknowledge-training-terms after license, footage "
                "authorization, privacy, retention, and held-out-split review."
            )
        result = run_ppe_training(
            plan,
            acknowledged_training_terms=args.acknowledge_training_terms,
        )
    except (PPETrainingError, ValueError) as exc:
        print(f"PPE training error: {exc}", file=sys.stderr)
        return 2

    print(f"Training run: {result.run_dir}")
    print(f"Best weights: {result.best_weights}")
    print(f"Training manifest: {result.manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
