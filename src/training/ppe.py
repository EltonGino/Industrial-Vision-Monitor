from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

CANONICAL_PPE_CLASSES = (
    "helmet",
    "vest",
    "gloves",
    "boots",
    "goggles",
    "no_helmet",
    "no_vest",
    "no_gloves",
    "no_boots",
    "no_goggles",
)

_HF_PREFIX = "hf://"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_EXPERIMENT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_TRAINING_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})


class PPETrainingError(RuntimeError):
    """Raised when a PPE training plan is unsafe, incomplete, or cannot run."""


@dataclass(frozen=True, slots=True)
class PretrainedWeightsConfig:
    source: str
    revision: str | None = None
    sha256: str | None = None
    allow_download: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("pretrained.source must not be empty.")
        if self.revision is not None and (
            not isinstance(self.revision, str) or not self.revision.strip()
        ):
            raise ValueError("pretrained.revision must be null or a non-empty string.")
        if self.sha256 is not None and (
            not isinstance(self.sha256, str) or not _SHA256_PATTERN.fullmatch(self.sha256)
        ):
            raise ValueError("pretrained.sha256 must be 64 lowercase hexadecimal characters.")
        if not isinstance(self.allow_download, bool):
            raise ValueError("pretrained.allow_download must be true or false.")


@dataclass(frozen=True, slots=True)
class PPETrainingConfig:
    dataset_yaml: str
    runs_dir: str
    experiment_name: str
    pretrained: PretrainedWeightsConfig
    device: str | int | None = None
    batch: int = 4
    imgsz: int = 896
    epochs: int = 100
    patience: int = 25
    freeze: int | tuple[int, ...] | None = None
    mosaic: float = 0.5
    close_mosaic: int = 10
    seed: int = 42
    deterministic: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.dataset_yaml, str) or not self.dataset_yaml.strip():
            raise ValueError("dataset_yaml must not be empty.")
        if not isinstance(self.runs_dir, str) or not self.runs_dir.strip():
            raise ValueError("runs_dir must not be empty.")
        if not isinstance(self.experiment_name, str) or not _EXPERIMENT_NAME_PATTERN.fullmatch(
            self.experiment_name
        ):
            raise ValueError(
                "experiment_name must be 1-80 characters using letters, numbers, '.', '_', "
                "or '-', and must start with a letter or number."
            )
        if (
            isinstance(self.batch, bool)
            or not isinstance(self.batch, int)
            or self.batch == 0
            or self.batch < -1
        ):
            raise ValueError("batch must be -1 for automatic sizing or a positive integer.")
        if isinstance(self.imgsz, bool) or not isinstance(self.imgsz, int) or self.imgsz < 32:
            raise ValueError("imgsz must be an integer of at least 32 pixels.")
        if isinstance(self.epochs, bool) or not isinstance(self.epochs, int) or self.epochs < 1:
            raise ValueError("epochs must be a positive integer.")
        if (
            isinstance(self.patience, bool)
            or not isinstance(self.patience, int)
            or self.patience < 0
        ):
            raise ValueError("patience must be a non-negative integer.")
        _validate_freeze(self.freeze)
        if (
            isinstance(self.mosaic, bool)
            or not isinstance(self.mosaic, int | float)
            or not 0.0 <= self.mosaic <= 1.0
        ):
            raise ValueError("mosaic must be between 0.0 and 1.0.")
        if (
            isinstance(self.close_mosaic, bool)
            or not isinstance(self.close_mosaic, int)
            or not 0 <= self.close_mosaic <= self.epochs
        ):
            raise ValueError("close_mosaic must be between 0 and epochs.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if not isinstance(self.deterministic, bool):
            raise ValueError("deterministic must be true or false.")
        if self.device is not None and not (
            isinstance(self.device, str)
            and self.device.strip()
            or isinstance(self.device, int)
            and not isinstance(self.device, bool)
        ):
            raise ValueError("device must be null, an integer, or a non-empty string.")


@dataclass(frozen=True, slots=True)
class ImageLabelPair:
    image_path: Path
    label_path: Path
    width: int
    height: int
    label_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_path": str(self.image_path),
            "label_path": str(self.label_path),
            "width": self.width,
            "height": self.height,
            "label_count": self.label_count,
        }


@dataclass(frozen=True, slots=True)
class DatasetDefinition:
    yaml_path: Path
    root: Path
    splits: Mapping[str, tuple[Path, ...]]
    class_names: tuple[str, ...]
    image_label_pairs: Mapping[str, tuple[ImageLabelPair, ...]]
    dataset_yaml_sha256: str
    dataset_content_sha256: str
    export_manifest_path: Path | None = None
    export_manifest_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "yaml_path": str(self.yaml_path),
            "root": str(self.root),
            "splits": {name: [str(path) for path in paths] for name, paths in self.splits.items()},
            "class_names": list(self.class_names),
            "pair_counts": {name: len(pairs) for name, pairs in self.image_label_pairs.items()},
            "integrity": {
                "dataset_yaml_sha256": self.dataset_yaml_sha256,
                "dataset_content_sha256": self.dataset_content_sha256,
                "export_manifest_path": (
                    str(self.export_manifest_path)
                    if self.export_manifest_path is not None
                    else None
                ),
                "export_manifest_sha256": self.export_manifest_sha256,
            },
        }


@dataclass(frozen=True, slots=True)
class PPETrainingPlan:
    project_root: Path
    dataset: DatasetDefinition
    runs_dir: Path
    run_dir: Path
    config: PPETrainingConfig

    def train_arguments(self, weights_path: Path) -> dict[str, Any]:
        arguments: dict[str, Any] = {
            "data": str(self.dataset.yaml_path),
            "project": str(self.runs_dir),
            "name": self.config.experiment_name,
            "exist_ok": False,
            "batch": self.config.batch,
            "imgsz": self.config.imgsz,
            "epochs": self.config.epochs,
            "patience": self.config.patience,
            "mosaic": self.config.mosaic,
            "close_mosaic": self.config.close_mosaic,
            "seed": self.config.seed,
            "deterministic": self.config.deterministic,
        }
        if self.config.device is not None:
            arguments["device"] = self.config.device
        if self.config.freeze is not None:
            arguments["freeze"] = (
                list(self.config.freeze)
                if isinstance(self.config.freeze, tuple)
                else self.config.freeze
            )
        return {"weights": str(weights_path), "train": arguments}

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "dry_run",
            "training_requires_explicit_flags": [
                "--train",
                "--acknowledge-training-terms",
            ],
            "project_root": str(self.project_root),
            "dataset": self.dataset.to_dict(),
            "runs_dir": str(self.runs_dir),
            "run_dir": str(self.run_dir),
            "pretrained": asdict(self.config.pretrained),
            "parameters": {
                "device": self.config.device,
                "batch": self.config.batch,
                "imgsz": self.config.imgsz,
                "epochs": self.config.epochs,
                "patience": self.config.patience,
                "freeze": self.config.freeze,
                "mosaic": self.config.mosaic,
                "close_mosaic": self.config.close_mosaic,
                "seed": self.config.seed,
                "deterministic": self.config.deterministic,
            },
            "weights_resolution": "deferred_until_explicit_training",
        }


@dataclass(frozen=True, slots=True)
class PPETrainingResult:
    run_dir: Path
    best_weights: Path
    manifest_path: Path


def load_ppe_training_config(path: Path) -> PPETrainingConfig:
    """Load and validate the guarded PPE transfer-learning configuration."""

    try:
        document: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PPETrainingError(f"PPE training configuration does not exist: {path}") from exc
    except yaml.YAMLError as exc:
        raise PPETrainingError(
            f"PPE training configuration is invalid YAML: {path}: {exc}"
        ) from exc
    if not isinstance(document, Mapping):
        raise PPETrainingError("PPE training configuration must be a YAML mapping.")
    section = document.get("ppe_training", document)
    if not isinstance(section, Mapping):
        raise PPETrainingError("ppe_training must be a YAML mapping.")
    pretrained = _mapping_section(section, "pretrained")
    parameters = _mapping_section(section, "parameters")
    try:
        return PPETrainingConfig(
            dataset_yaml=_required_string(section, "dataset_yaml"),
            runs_dir=_required_string(section, "runs_dir"),
            experiment_name=str(section.get("experiment_name", "ppe-transfer-v1")).strip(),
            pretrained=PretrainedWeightsConfig(
                source=_required_string(pretrained, "source", prefix="pretrained."),
                revision=_optional_string(pretrained.get("revision"), "pretrained.revision"),
                sha256=_optional_string(pretrained.get("sha256"), "pretrained.sha256"),
                allow_download=_strict_bool(
                    pretrained.get("allow_download", False), "pretrained.allow_download"
                ),
            ),
            device=_parse_device(parameters.get("device")),
            batch=_strict_int(parameters.get("batch", 4), "parameters.batch"),
            imgsz=_strict_int(parameters.get("imgsz", 896), "parameters.imgsz"),
            epochs=_strict_int(parameters.get("epochs", 100), "parameters.epochs"),
            patience=_strict_int(parameters.get("patience", 25), "parameters.patience"),
            freeze=_parse_freeze(parameters.get("freeze")),
            mosaic=_strict_float(parameters.get("mosaic", 0.5), "parameters.mosaic"),
            close_mosaic=_strict_int(parameters.get("close_mosaic", 10), "parameters.close_mosaic"),
            seed=_strict_int(parameters.get("seed", 42), "parameters.seed"),
            deterministic=_strict_bool(
                parameters.get("deterministic", True), "parameters.deterministic"
            ),
        )
    except (TypeError, ValueError) as exc:
        raise PPETrainingError(f"Invalid PPE training configuration: {exc}") from exc


def validate_ppe_dataset_yaml(path: Path) -> DatasetDefinition:
    """Validate a local Ultralytics data YAML and its exact ten-class PPE taxonomy."""

    yaml_path = path.expanduser().resolve()
    try:
        document: Any = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PPETrainingError(
            f"PPE dataset YAML does not exist: {yaml_path}. Export or create reviewed labels first."
        ) from exc
    except yaml.YAMLError as exc:
        raise PPETrainingError(f"PPE dataset YAML is invalid: {yaml_path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise PPETrainingError(f"PPE dataset YAML must contain a mapping: {yaml_path}")

    class_names = _dataset_class_names(document.get("names"))
    if class_names != CANONICAL_PPE_CLASSES:
        raise PPETrainingError(
            "PPE dataset classes must exactly match this ordered taxonomy: "
            f"{', '.join(CANONICAL_PPE_CLASSES)}. Found: "
            f"{', '.join(class_names) if class_names else '<none>'}. Do not infer or alias "
            "positive/negative PPE labels during training export."
        )

    raw_root = document.get("path")
    if raw_root is None:
        dataset_root = yaml_path.parent
    elif isinstance(raw_root, str) and raw_root.strip():
        dataset_root = _local_dataset_path(raw_root, yaml_path.parent, "path")
    else:
        raise PPETrainingError("PPE dataset 'path' must be a non-empty local path when provided.")

    splits: dict[str, tuple[Path, ...]] = {}
    for split_name in ("train", "val", "test"):
        raw_split = document.get(split_name)
        if raw_split is None:
            if split_name in {"train", "val"}:
                raise PPETrainingError(
                    f"PPE dataset YAML must define a reviewed '{split_name}' split."
                )
            continue
        values = _path_values(raw_split, split_name)
        resolved = tuple(_local_dataset_path(value, dataset_root, split_name) for value in values)
        missing = [str(candidate) for candidate in resolved if not candidate.exists()]
        if missing:
            raise PPETrainingError(
                f"PPE dataset '{split_name}' path(s) do not exist: {', '.join(missing)}. "
                "Finish the reviewed dataset export before training."
            )
        splits[split_name] = resolved

    image_label_pairs: dict[str, tuple[ImageLabelPair, ...]] = {}
    split_by_image: dict[Path, str] = {}
    for split_name, split_paths in splits.items():
        images = tuple(
            sorted(
                {
                    image
                    for split_path in split_paths
                    for image in _images_from_split_path(split_path, dataset_root)
                }
            )
        )
        if split_name in {"train", "val"} and not images:
            raise PPETrainingError(
                f"PPE dataset '{split_name}' split contains no supported images."
            )
        pairs: list[ImageLabelPair] = []
        for image_path in images:
            prior_split = split_by_image.setdefault(image_path, split_name)
            if prior_split != split_name:
                raise PPETrainingError(
                    f"PPE dataset image appears in both '{prior_split}' and '{split_name}': "
                    f"{image_path}"
                )
            label_path = _label_path_for_image(image_path)
            if not label_path.is_file():
                raise PPETrainingError(
                    f"PPE training image has no matching YOLO label file: {image_path} -> "
                    f"{label_path}. Empty labels are allowed only when the reviewed exporter "
                    "created the file for a true background frame."
                )
            width, height = _decode_image_dimensions(image_path)
            label_count = _validate_yolo_label_file(label_path)
            pairs.append(
                ImageLabelPair(
                    image_path=image_path,
                    label_path=label_path,
                    width=width,
                    height=height,
                    label_count=label_count,
                )
            )
        image_label_pairs[split_name] = tuple(pairs)

    dataset_yaml_sha256 = _sha256(yaml_path)
    dataset_content_sha256 = _dataset_content_sha256(image_label_pairs, dataset_root)
    export_manifest_path, export_manifest_sha256 = _validate_export_integrity(
        yaml_path,
        dataset_yaml_sha256=dataset_yaml_sha256,
        dataset_content_sha256=dataset_content_sha256,
    )

    return DatasetDefinition(
        yaml_path=yaml_path,
        root=dataset_root,
        splits=splits,
        class_names=class_names,
        image_label_pairs=image_label_pairs,
        dataset_yaml_sha256=dataset_yaml_sha256,
        dataset_content_sha256=dataset_content_sha256,
        export_manifest_path=export_manifest_path,
        export_manifest_sha256=export_manifest_sha256,
    )


def build_ppe_training_plan(config: PPETrainingConfig, project_root: Path) -> PPETrainingPlan:
    """Resolve and validate all non-mutating parts of a local training plan."""

    root = project_root.expanduser().resolve()
    dataset_path = _rooted(config.dataset_yaml, root)
    dataset = validate_ppe_dataset_yaml(dataset_path)
    runs_dir = _safe_output_path(config.runs_dir, root)
    run_dir = _safe_child(runs_dir, config.experiment_name)
    return PPETrainingPlan(
        project_root=root,
        dataset=dataset,
        runs_dir=runs_dir,
        run_dir=run_dir,
        config=config,
    )


def run_ppe_training(
    plan: PPETrainingPlan,
    *,
    acknowledged_training_terms: bool,
    model_factory: Callable[[str], Any] | None = None,
    weights_resolver: Callable[[PPETrainingPlan], Path] | None = None,
) -> PPETrainingResult:
    """Run explicitly authorized Ultralytics transfer learning and write its manifest."""

    if not acknowledged_training_terms:
        raise PPETrainingError(
            "Training was not authorized. Re-run with --train and "
            "--acknowledge-training-terms only after verifying model/dataset licenses, footage "
            "consent and authorization, privacy/retention rules, and the final held-out split."
        )
    if plan.run_dir.exists():
        raise PPETrainingError(
            f"Refusing to overwrite existing training output: {plan.run_dir}. "
            "Choose a new --name or archive the existing run."
        )

    current_dataset = validate_ppe_dataset_yaml(plan.dataset.yaml_path)
    if (
        current_dataset.dataset_yaml_sha256 != plan.dataset.dataset_yaml_sha256
        or current_dataset.dataset_content_sha256 != plan.dataset.dataset_content_sha256
        or current_dataset.export_manifest_sha256 != plan.dataset.export_manifest_sha256
    ):
        raise PPETrainingError(
            "The reviewed PPE dataset changed after the dry-run plan was built. Re-run the "
            "dry run, review its hashes, and authorize that exact dataset."
        )

    resolved_weights = (weights_resolver or resolve_pretrained_weights)(plan)
    yolo = model_factory or _import_yolo()
    started_at = _utc_now()
    arguments = plan.train_arguments(resolved_weights)["train"]
    try:
        model = yolo(str(resolved_weights))
        training_output = model.train(**arguments)
    except PPETrainingError:
        raise
    except Exception as exc:
        raise PPETrainingError(
            f"PPE training failed: {exc}. Check dataset labels, available memory/device, "
            "Ultralytics compatibility, and the selected parameters."
        ) from exc

    best_weights = _find_best_weights(model, training_output, plan)
    best_sha256 = _sha256(best_weights)
    completed_at = _utc_now()
    manifest_path = plan.run_dir / "training_manifest.json"
    manifest = {
        "schema_version": "1.0",
        "status": "completed",
        "started_at": started_at,
        "completed_at": completed_at,
        "authorization": {
            "training_terms_acknowledged": True,
            "scope": "model/data licenses, footage authorization, privacy, and split review",
        },
        "dataset": current_dataset.to_dict(),
        "pretrained": {
            **asdict(plan.config.pretrained),
            "resolved_path": str(resolved_weights),
            "resolved_sha256": _sha256(resolved_weights),
        },
        "training": {
            **plan.train_arguments(resolved_weights)["train"],
            "run_dir": str(plan.run_dir),
        },
        "artifacts": {
            "best_weights": str(best_weights),
            "best_weights_sha256": best_sha256,
        },
    }
    _write_json_atomic(manifest_path, manifest)
    return PPETrainingResult(
        run_dir=plan.run_dir,
        best_weights=best_weights,
        manifest_path=manifest_path,
    )


def resolve_pretrained_weights(plan: PPETrainingPlan) -> Path:
    """Resolve verified local or pinned Hugging Face weights only during execution."""

    configured = plan.config.pretrained
    if configured.source.startswith(_HF_PREFIX):
        repo_id, filename = _parse_hf_reference(configured.source)
        download = _import_hf_hub_download()
        try:
            resolved = Path(
                download(
                    repo_id=repo_id,
                    filename=filename,
                    revision=configured.revision,
                    local_files_only=not configured.allow_download,
                )
            ).resolve()
        except Exception as exc:
            if configured.allow_download:
                guidance = "Check network access, the pinned revision, and any source terms."
            else:
                guidance = (
                    "The pinned file is not in the local Hugging Face cache. Configure a local "
                    ".pt path, or explicitly enable allow_download after reviewing its terms."
                )
            raise PPETrainingError(
                f"Could not resolve pretrained weights '{configured.source}': {exc}. {guidance}"
            ) from exc
    else:
        resolved = _rooted(configured.source, plan.project_root)

    if resolved.suffix.casefold() != ".pt":
        raise PPETrainingError(f"Pretrained weights must be an Ultralytics .pt file: {resolved}")
    if not resolved.is_file():
        raise PPETrainingError(
            f"Pretrained weights do not exist: {resolved}. Supply reviewed local weights before "
            "training; the dry run never downloads or loads a model."
        )
    if configured.sha256 is not None:
        actual = _sha256(resolved)
        if actual != configured.sha256:
            raise PPETrainingError(
                f"Pretrained weights SHA-256 mismatch for {resolved}. Expected "
                f"{configured.sha256}, found {actual}. Refusing to load the file."
            )
    return resolved


def _find_best_weights(model: Any, training_output: Any, plan: PPETrainingPlan) -> Path:
    candidates: list[Path] = []
    trainer = getattr(model, "trainer", None)
    trainer_best = getattr(trainer, "best", None)
    if trainer_best:
        candidates.append(Path(trainer_best))
    save_dir = getattr(training_output, "save_dir", None)
    if save_dir:
        candidates.append(Path(save_dir) / "weights" / "best.pt")
    candidates.append(plan.run_dir / "weights" / "best.pt")

    for raw_candidate in candidates:
        candidate = raw_candidate.expanduser()
        if not candidate.is_absolute():
            candidate = plan.project_root / candidate
        candidate = candidate.resolve()
        if candidate.is_file():
            _require_within(candidate, plan.runs_dir, "best weights")
            return candidate
    checked = ", ".join(str(path) for path in candidates)
    raise PPETrainingError(
        "Ultralytics returned successfully but no best.pt artifact was found. Checked: "
        f"{checked}. Preserve the run directory and review its logs before retrying."
    )


def _images_from_split_path(split_path: Path, dataset_root: Path) -> tuple[Path, ...]:
    if split_path.is_dir():
        return tuple(
            path.resolve()
            for path in split_path.rglob("*")
            if path.is_file() and path.suffix.casefold() in _TRAINING_IMAGE_SUFFIXES
        )
    if split_path.suffix.casefold() in _TRAINING_IMAGE_SUFFIXES:
        return (split_path.resolve(),)
    if split_path.suffix.casefold() != ".txt":
        raise PPETrainingError(
            f"PPE split path must be an image directory, image, or text list: {split_path}"
        )
    try:
        lines = split_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise PPETrainingError(f"Could not read PPE split list {split_path}: {exc}") from exc
    images: list[Path] = []
    for line_number, raw_line in enumerate(lines, start=1):
        value = raw_line.strip()
        if not value:
            continue
        if "://" in value:
            raise PPETrainingError(
                f"PPE split list must reference local images: {split_path}:{line_number}"
            )
        candidate = _rooted(value, split_path.parent)
        if not candidate.is_file():
            candidate = _rooted(value.removeprefix("./"), dataset_root)
        if not candidate.is_file() or candidate.suffix.casefold() not in _TRAINING_IMAGE_SUFFIXES:
            raise PPETrainingError(
                f"Invalid or missing PPE image in {split_path}:{line_number}: {value}"
            )
        images.append(candidate)
    return tuple(images)


def _label_path_for_image(image_path: Path) -> Path:
    images_root = next((parent for parent in image_path.parents if parent.name == "images"), None)
    if images_root is None:
        raise PPETrainingError(
            f"PPE image path must be under an 'images' directory for YOLO pairing: {image_path}"
        )
    relative = image_path.relative_to(images_root)
    return (images_root.parent / "labels" / relative).with_suffix(".txt").resolve()


def _decode_image_dimensions(path: Path) -> tuple[int, int]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise PPETrainingError(f"Could not read PPE training image {path}: {exc}") from exc
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - project requirements include both
        raise PPETrainingError(
            "OpenCV and NumPy are required to validate PPE training images. Run make setup."
        ) from exc
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or len(image.shape) < 2 or image.shape[0] < 1 or image.shape[1] < 1:
        raise PPETrainingError(f"PPE training image cannot be decoded: {path}")
    height, width = image.shape[:2]
    return int(width), int(height)


def _validate_yolo_label_file(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise PPETrainingError(f"Could not read YOLO label file {path}: {exc}") from exc
    count = 0
    for line_number, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        if len(tokens) != 5:
            raise PPETrainingError(
                f"Invalid YOLO label at {path}:{line_number}; expected 5 fields."
            )
        try:
            class_id = int(tokens[0])
            x_center, y_center, width, height = (float(value) for value in tokens[1:])
        except ValueError as exc:
            raise PPETrainingError(f"Invalid numeric YOLO label at {path}:{line_number}.") from exc
        if not 0 <= class_id < len(CANONICAL_PPE_CLASSES):
            raise PPETrainingError(
                f"YOLO class ID {class_id} at {path}:{line_number} is outside 0-"
                f"{len(CANONICAL_PPE_CLASSES) - 1}."
            )
        values = (x_center, y_center, width, height)
        if not all(math.isfinite(value) for value in values):
            raise PPETrainingError(f"Non-finite YOLO box at {path}:{line_number}.")
        if not 0.0 <= x_center <= 1.0 or not 0.0 <= y_center <= 1.0:
            raise PPETrainingError(f"YOLO box center is outside [0, 1] at {path}:{line_number}.")
        if not 0.0 < width <= 1.0 or not 0.0 < height <= 1.0:
            raise PPETrainingError(
                f"YOLO box width/height is outside (0, 1] at {path}:{line_number}."
            )
        tolerance = 1e-6
        if (
            x_center - width / 2.0 < -tolerance
            or x_center + width / 2.0 > 1.0 + tolerance
            or y_center - height / 2.0 < -tolerance
            or y_center + height / 2.0 > 1.0 + tolerance
        ):
            raise PPETrainingError(
                f"YOLO box extends outside normalized image bounds at {path}:{line_number}."
            )
        count += 1
    return count


def _dataset_content_sha256(
    pairs_by_split: Mapping[str, tuple[ImageLabelPair, ...]],
    dataset_root: Path,
) -> str:
    digest = hashlib.sha256()
    for split_name in sorted(pairs_by_split):
        for pair in sorted(pairs_by_split[split_name], key=lambda item: str(item.image_path)):
            digest.update(f"split:{split_name}\n".encode())
            for kind, path in (("image", pair.image_path), ("label", pair.label_path)):
                try:
                    identity = str(path.relative_to(dataset_root))
                except ValueError:
                    identity = str(path)
                digest.update(f"{kind}:{identity}\n".encode())
                try:
                    digest.update(path.read_bytes())
                except OSError as exc:
                    raise PPETrainingError(
                        f"Could not hash PPE dataset file {path}: {exc}"
                    ) from exc
                digest.update(b"\n")
    return digest.hexdigest()


def _validate_export_integrity(
    dataset_yaml: Path,
    *,
    dataset_yaml_sha256: str,
    dataset_content_sha256: str,
) -> tuple[Path | None, str | None]:
    manifest_path = dataset_yaml.parent / "export_manifest.json"
    hash_path = dataset_yaml.parent / "export_manifest.sha256"
    if not manifest_path.exists():
        if hash_path.exists():
            raise PPETrainingError(
                f"Export-manifest hash exists without export_manifest.json: {hash_path}"
            )
        return None, None
    try:
        payload: Any = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PPETrainingError(f"Invalid PPE export manifest {manifest_path}: {exc}") from exc
    if not isinstance(payload, Mapping) or not isinstance(payload.get("integrity"), Mapping):
        raise PPETrainingError(f"PPE export manifest has no integrity mapping: {manifest_path}")
    integrity = payload["integrity"]
    expected_yaml = integrity.get("dataset_yaml_sha256")
    expected_content = integrity.get("dataset_content_sha256")
    if expected_yaml != dataset_yaml_sha256:
        raise PPETrainingError(
            f"PPE dataset YAML hash does not match export manifest: {dataset_yaml}"
        )
    if expected_content != dataset_content_sha256:
        raise PPETrainingError(
            f"PPE dataset content hash does not match export manifest: {dataset_yaml.parent}"
        )
    if not hash_path.is_file():
        raise PPETrainingError(f"PPE export manifest hash file is missing: {hash_path}")
    try:
        recorded_hash = hash_path.read_text(encoding="utf-8").split()[0]
    except (OSError, IndexError) as exc:
        raise PPETrainingError(f"Invalid export-manifest hash file {hash_path}: {exc}") from exc
    actual_hash = _sha256(manifest_path)
    if recorded_hash != actual_hash or not _SHA256_PATTERN.fullmatch(recorded_hash):
        raise PPETrainingError(
            f"PPE export manifest SHA-256 mismatch: expected {recorded_hash}, found {actual_hash}."
        )
    return manifest_path.resolve(), actual_hash


def _dataset_class_names(raw_names: Any) -> tuple[str, ...]:
    if isinstance(raw_names, Mapping):
        indexed: dict[int, str] = {}
        for raw_index, raw_name in raw_names.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise PPETrainingError(
                    "PPE dataset class-map keys must be integer indexes."
                ) from exc
            if index in indexed:
                raise PPETrainingError(f"PPE dataset repeats class index {index}.")
            if not isinstance(raw_name, str):
                raise PPETrainingError("Every PPE dataset class name must be a string.")
            indexed[index] = raw_name.strip()
        expected_indexes = list(range(len(indexed)))
        if sorted(indexed) != expected_indexes:
            raise PPETrainingError(
                "PPE dataset class-map indexes must be contiguous and start at zero."
            )
        return tuple(indexed[index] for index in expected_indexes)
    if isinstance(raw_names, Sequence) and not isinstance(raw_names, str | bytes):
        if any(not isinstance(name, str) for name in raw_names):
            raise PPETrainingError("Every PPE dataset class name must be a string.")
        return tuple(name.strip() for name in raw_names)
    return ()


def _path_values(raw_value: Any, split_name: str) -> tuple[str, ...]:
    if isinstance(raw_value, str) and raw_value.strip():
        return (raw_value.strip(),)
    if (
        isinstance(raw_value, Sequence)
        and not isinstance(raw_value, str | bytes)
        and raw_value
        and all(isinstance(value, str) and value.strip() for value in raw_value)
    ):
        return tuple(value.strip() for value in raw_value)
    raise PPETrainingError(
        f"PPE dataset '{split_name}' must be a non-empty local path or list of local paths."
    )


def _local_dataset_path(raw_path: str, base: Path, label: str) -> Path:
    if "://" in raw_path:
        raise PPETrainingError(
            f"PPE dataset '{label}' must be local for reproducible, authorized training: {raw_path}"
        )
    return _rooted(raw_path, base)


def _safe_output_path(raw_path: str, project_root: Path) -> Path:
    candidate = _rooted(raw_path, project_root)
    _require_within(candidate, project_root, "training runs directory")
    if candidate == project_root:
        raise PPETrainingError("Training runs directory cannot be the project root.")
    return candidate


def _safe_child(parent: Path, name: str) -> Path:
    candidate = (parent / name).resolve()
    _require_within(candidate, parent, "training run directory")
    return candidate


def _require_within(candidate: Path, parent: Path, label: str) -> None:
    try:
        candidate.relative_to(parent.resolve())
    except ValueError as exc:
        raise PPETrainingError(
            f"Unsafe {label} outside the configured local root: {candidate}"
        ) from exc


def _rooted(raw_path: str | Path, base: Path) -> Path:
    path = Path(raw_path).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _mapping_section(document: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = document.get(name, {})
    if not isinstance(value, Mapping):
        raise PPETrainingError(f"ppe_training.{name} must be a mapping.")
    return value


def _required_string(document: Mapping[str, Any], name: str, *, prefix: str = "") -> str:
    value = document.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{prefix}{name} must be a non-empty string.")
    return value.strip()


def _optional_string(value: Any, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be null or a non-empty string.")
    return value.strip()


def _parse_device(value: Any) -> str | int | None:
    if value is None or isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise ValueError("parameters.device must be null, an integer, or a non-empty string.")


def _parse_freeze(value: Any) -> int | tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if (
        isinstance(value, Sequence)
        and not isinstance(value, str | bytes)
        and all(isinstance(item, int) and not isinstance(item, bool) for item in value)
    ):
        return tuple(value)
    raise ValueError("parameters.freeze must be null, an integer, or a list of integers.")


def _validate_freeze(value: int | tuple[int, ...] | None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int | tuple):
        raise ValueError("freeze must be null, an integer, or a tuple of integers.")
    values = (value,) if isinstance(value, int) else value
    if any(isinstance(item, bool) or not isinstance(item, int) for item in values):
        raise ValueError("freeze layer indexes/count must be integers.")
    if any(item < 0 for item in values):
        raise ValueError("freeze layer indexes/count must be non-negative.")
    if len(values) != len(set(values)):
        raise ValueError("freeze layer indexes must be unique.")


def _strict_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer.")
    return value


def _strict_float(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be numeric.")
    return float(value)


def _strict_bool(value: Any, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be true or false.")
    return value


def _parse_hf_reference(reference: str) -> tuple[str, str]:
    parts = reference.removeprefix(_HF_PREFIX).split("/")
    if (
        len(parts) < 3
        or any(not part or part in {".", ".."} for part in parts)
        or any(character in reference for character in ("\\", "?", "#"))
    ):
        raise PPETrainingError(
            f"Invalid Hugging Face weights reference '{reference}'; expected hf://owner/repo/file."
        )
    return "/".join(parts[:2]), "/".join(parts[2:])


def _import_hf_hub_download() -> Callable[..., str]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - project requirements include it
        raise PPETrainingError(
            "huggingface-hub is required for hf:// weights. Run make setup and retry."
        ) from exc
    return hf_hub_download


def _import_yolo() -> Callable[[str], Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - project requirements include it
        raise PPETrainingError(
            "Ultralytics is required only for explicit training. Run make setup and retry."
        ) from exc
    return YOLO


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PPETrainingError(f"Could not hash file {path}: {exc}") from exc
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise PPETrainingError(f"Could not write training manifest {path}: {exc}") from exc


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()
