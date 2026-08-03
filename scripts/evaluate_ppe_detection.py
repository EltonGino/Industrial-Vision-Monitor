from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.frames import OpenCvFrameLoader  # noqa: E402
from src.evaluation.ppe_ablation import (  # noqa: E402
    PPEAblationReport,
    summarize_ppe_variant,
    write_ppe_ablation_reports,
)
from src.evaluation.ppe_config import (  # noqa: E402
    PPEEvaluationConfig,
    load_ppe_evaluation_config,
)
from src.evaluation.ppe_inference_evaluation import (  # noqa: E402
    run_ppe_inference_evaluation,
)
from src.evaluation.ppe_manifest import (  # noqa: E402
    DatasetSplit,
    PPEEvaluationManifest,
    ppe_manifest_sha256,
)
from src.evaluation.ppe_pipeline import select_ppe_manifest_splits  # noqa: E402
from src.evaluation.ppe_reporting import write_ppe_inference_reports  # noqa: E402
from src.evaluation.ppe_runtime import (  # noqa: E402
    build_ppe_evaluation_runtime,
    ppe_effective_config_sha256,
)

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate PPE recognition and ownership on complete manual annotations using "
            "ground-truth worker boxes."
        )
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--split",
        choices=tuple(split.value for split in DatasetSplit),
        help="Split to score; defaults to configs/evaluation.yaml.",
    )
    parser.add_argument(
        "--variant",
        action="append",
        help="Named ablation variant. Repeat to compare several; defaults to baseline.",
    )
    parser.add_argument("--all-variants", action="store_true")
    parser.add_argument("--list-variants", action="store_true")
    parser.add_argument("--warmup-frames", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--worker-iou", type=float, default=0.50)
    parser.add_argument("--evidence-iou", type=float, default=0.25)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--show-manifest-hash",
        action="store_true",
        help="Print the canonical selected-split annotation hash without loading a model.",
    )
    parser.add_argument(
        "--expected-variant-hash",
        help="Frozen validation variant hash required for held-out test scoring.",
    )
    parser.add_argument(
        "--expected-manifest-hash",
        help="Pre-recorded selected test-manifest hash required for held-out scoring.",
    )
    parser.add_argument(
        "--allow-test-split",
        action="store_true",
        help="Allow one frozen variant to be scored on the held-out test split.",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation.yaml")
    parser.add_argument("--detection-config", type=Path, default=ROOT / "configs/detection.yaml")
    parser.add_argument("--ppe-rules", type=Path, default=ROOT / "configs/ppe_rules.yaml")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        config = load_ppe_evaluation_config(_rooted(args.config))
        if args.list_variants:
            for variant in config.variants:
                print(variant.name)
            return 0
        split = DatasetSplit(args.split or config.default_split)
        variant_names = _selected_variants(args, config)
        if split is DatasetSplit.TEST and not args.show_manifest_hash:
            if not args.allow_test_split:
                raise ValueError(
                    "Refusing held-out test scoring without --allow-test-split. Freeze the "
                    "variant on validation first."
                )
            if len(variant_names) != 1:
                raise ValueError("The held-out test split accepts exactly one frozen variant.")
            _validated_sha256(args.expected_variant_hash, "--expected-variant-hash")
            _validated_sha256(args.expected_manifest_hash, "--expected-manifest-hash")
        elif split is not DatasetSplit.TEST and (
            args.expected_variant_hash or args.expected_manifest_hash
        ):
            raise ValueError(
                "Expected variant/manifest hashes are test-split locks and cannot be used on "
                "train or validation."
            )

        manifest_path = _rooted(args.manifest or Path(config.manifest_path))
        manifest = PPEEvaluationManifest.load(manifest_path)
        selected_manifest = select_ppe_manifest_splits(manifest, [split])
        manifest_hash = ppe_manifest_sha256(selected_manifest)
        if args.show_manifest_hash:
            print(manifest_hash)
            return 0
        if split is DatasetSplit.TEST and manifest_hash != args.expected_manifest_hash:
            raise ValueError(
                "Held-out PPE manifest hash changed after it was frozen. Expected "
                f"{args.expected_manifest_hash}, found {manifest_hash}. Re-review the test "
                "protocol before scoring."
            )
        warmup_frames = config.warmup_frames if args.warmup_frames is None else args.warmup_frames
        repetitions = config.repetitions if args.repetitions is None else args.repetitions
        output_dir = _rooted(args.output_dir or Path(config.reports_dir) / split.value)
        if split is DatasetSplit.TEST:
            _refuse_existing_test_outputs(output_dir, variant_names[0])
        summaries = []
        with OpenCvFrameLoader(ROOT) as loader:
            for variant_name in variant_names:
                variant = config.variant(variant_name)
                runtime = build_ppe_evaluation_runtime(
                    detection_config_path=_rooted(args.detection_config),
                    ppe_rules_path=_rooted(args.ppe_rules),
                    variant=variant,
                )
                runtime_hash = ppe_effective_config_sha256(runtime.effective_config)
                if split is DatasetSplit.TEST and runtime_hash != args.expected_variant_hash:
                    raise ValueError(
                        "Held-out PPE variant hash does not match the frozen validation "
                        f"configuration. Expected {args.expected_variant_hash}, found "
                        f"{runtime_hash}."
                    )
                result = run_ppe_inference_evaluation(
                    manifest=selected_manifest,
                    loader=loader,
                    runtime=runtime,
                    worker_iou_threshold=args.worker_iou,
                    evidence_iou_threshold=args.evidence_iou,
                    warmup_frames=warmup_frames,
                    repetitions=repetitions,
                )
                safe_name = _safe_name(variant_name)
                predictions_path = output_dir / f"ppe_predictions_{safe_name}.json"
                json_path = output_dir / f"ppe_evaluation_{safe_name}.json"
                markdown_path = output_dir / f"ppe_evaluation_{safe_name}.md"
                write_ppe_inference_reports(
                    result,
                    predictions_path=predictions_path,
                    json_path=json_path,
                    markdown_path=markdown_path,
                )
                summaries.append(
                    summarize_ppe_variant(
                        variant_name,
                        result,
                        report_json=json_path,
                    )
                )
                print(
                    f"{variant_name}: macro_status_f1={summaries[-1].macro_status_f1:.4f} "
                    f"coverage={summaries[-1].decision_coverage:.4f} "
                    f"FPS={summaries[-1].inference_fps:.3f} "
                    f"hash={result.variant_hash[:12]}"
                )

        aggregate = PPEAblationReport(
            report_version="1.0",
            manifest_name=selected_manifest.name,
            manifest_hash=manifest_hash,
            split=split.value,
            variants=tuple(summaries),
            interpretation=_interpretation(split),
        )
        write_ppe_ablation_reports(
            aggregate,
            json_path=output_dir / "ppe_ablation.json",
            markdown_path=output_dir / "ppe_ablation.md",
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"PPE evaluation error: {exc}", file=sys.stderr)
        return 2

    print(f"Reports: {output_dir}")
    return 0


def _selected_variants(
    args: argparse.Namespace,
    config: PPEEvaluationConfig,
) -> tuple[str, ...]:
    configured = tuple(item.name for item in config.variants)
    if args.all_variants and args.variant:
        raise ValueError("Use either --all-variants or one or more --variant flags, not both.")
    selected = configured if args.all_variants else tuple(args.variant or ("baseline",))
    if len(selected) != len(set(selected)):
        raise ValueError("PPE evaluation variants must not be repeated.")
    for name in selected:
        config.variant(name)
    return selected


def _interpretation(split: DatasetSplit) -> str:
    if split is DatasetSplit.TRAIN:
        return (
            "Training/calibration results may guide debugging but must not be used as held-out "
            "accuracy evidence."
        )
    if split is DatasetSplit.VALIDATION:
        return (
            "Use this validation comparison to freeze one variant. Report the locked test result "
            "once; do not continue tuning against test."
        )
    return (
        "This is a held-out test result for one explicitly selected variant. Any later parameter "
        "change requires a new untouched test set or a predeclared evaluation protocol."
    )


def _safe_name(value: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    if not safe:
        raise ValueError("Variant name cannot be converted to a safe report filename.")
    return safe


def _validated_sha256(value: str | None, option: str) -> str:
    if value is None or not _SHA256_PATTERN.fullmatch(value):
        raise ValueError(
            f"Held-out test scoring requires {option} as 64 lowercase hexadecimal characters."
        )
    return value


def _refuse_existing_test_outputs(output_dir: Path, variant_name: str) -> None:
    safe_name = _safe_name(variant_name)
    candidates = (
        output_dir / f"ppe_predictions_{safe_name}.json",
        output_dir / f"ppe_evaluation_{safe_name}.json",
        output_dir / f"ppe_evaluation_{safe_name}.md",
        output_dir / "ppe_ablation.json",
        output_dir / "ppe_ablation.md",
    )
    existing = [str(path) for path in candidates if path.exists()]
    if existing:
        raise ValueError(
            "Refusing to overwrite an existing held-out PPE result: "
            + ", ".join(existing)
            + ". Preserve the locked result and define a new test protocol for later changes."
        )


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
