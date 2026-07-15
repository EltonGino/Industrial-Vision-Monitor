from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.benchmark import (  # noqa: E402
    run_person_benchmark,
    write_person_benchmark_reports,
)
from src.evaluation.config import load_person_evaluation_config  # noqa: E402
from src.evaluation.frames import OpenCvFrameLoader  # noqa: E402
from src.evaluation.manifest import PersonEvaluationManifest  # noqa: E402
from src.evaluation.pipeline import PERSON_PRESET_NAMES, build_person_pipeline  # noqa: E402
from src.evaluation.runner import load_evaluation_frames  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark lazy person-detection presets on local evaluation frames."
    )
    parser.add_argument(
        "--preset",
        action="append",
        choices=PERSON_PRESET_NAMES,
        help="Preset to benchmark. Repeat to select several; defaults come from evaluation YAML.",
    )
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--warmup-frames", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-markdown", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/evaluation.yaml")
    parser.add_argument("--detection-config", type=Path, default=ROOT / "configs/detection.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_person_evaluation_config(_rooted(args.config))
    manifest = PersonEvaluationManifest.load(_rooted(args.manifest or Path(config.manifest_path)))
    if not manifest.frames:
        raise SystemExit("Refusing benchmark: the annotation manifest has no frames.")
    presets = tuple(args.preset or config.benchmark_presets)
    unsupported = sorted(set(presets) - set(PERSON_PRESET_NAMES))
    if unsupported:
        raise SystemExit(f"Unsupported benchmark preset(s): {', '.join(unsupported)}")
    warmup_frames = (
        config.benchmark_warmup_frames if args.warmup_frames is None else args.warmup_frames
    )
    repetitions = config.benchmark_repetitions if args.repetitions is None else args.repetitions
    with OpenCvFrameLoader(ROOT) as loader:
        loaded = load_evaluation_frames(manifest, loader)

    detection_config = _rooted(args.detection_config)
    report = run_person_benchmark(
        manifest=manifest,
        loaded_frames=loaded,
        detector_factory=lambda preset: build_person_pipeline(detection_config, preset),
        presets=presets,
        config=config,
        warmup_frames=warmup_frames,
        repetitions=repetitions,
    )
    reports_dir = _rooted(Path(config.reports_dir))
    json_path = _rooted(args.output_json or reports_dir / "person_benchmark.json")
    markdown_path = _rooted(args.output_markdown or reports_dir / "person_benchmark.md")
    write_person_benchmark_reports(report, json_path=json_path, markdown_path=markdown_path)
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    print(f"Recommended preset: {report.recommended_preset}")
    print(report.recommendation_reason)
    return 0


def _rooted(path: Path) -> Path:
    return path if path.is_absolute() else ROOT / path


if __name__ == "__main__":
    raise SystemExit(main())
