from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.ppe.inference import PPE_OUTPUT_CLASSES

_VARIANT_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$")
_VARIANT_KEYS = {
    "image_size",
    "padding_ratio",
    "padding_x_ratio",
    "padding_top_ratio",
    "padding_bottom_ratio",
    "full_frame_enabled",
    "batch_size",
    "association_overlap",
    "class_thresholds",
}


@dataclass(frozen=True, slots=True)
class PPEEvaluationVariant:
    """Named in-memory overrides for one PPE evaluation run."""

    name: str
    image_size: int | None = None
    padding_x_ratio: float | None = None
    padding_top_ratio: float | None = None
    padding_bottom_ratio: float | None = None
    full_frame_enabled: bool | None = None
    batch_size: int | None = None
    association_overlap: float | None = None
    class_thresholds: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _VARIANT_NAME_PATTERN.fullmatch(self.name):
            raise ValueError(
                "PPE evaluation variant names must be 1-80 filename-safe characters and "
                "start with a letter or number."
            )
        if self.image_size is not None and not 320 <= self.image_size <= 4096:
            raise ValueError("PPE evaluation image_size must be between 320 and 4096.")
        if self.batch_size is not None and (
            isinstance(self.batch_size, bool) or self.batch_size < 1
        ):
            raise ValueError("PPE evaluation batch_size must be at least 1.")
        for label, value in {
            "padding_x_ratio": self.padding_x_ratio,
            "padding_top_ratio": self.padding_top_ratio,
            "padding_bottom_ratio": self.padding_bottom_ratio,
        }.items():
            if value is not None and (isinstance(value, bool) or not 0.0 <= value <= 1.0):
                raise ValueError(f"PPE evaluation {label} must be between 0 and 1.")
        if self.association_overlap is not None and (
            isinstance(self.association_overlap, bool) or not 0.0 <= self.association_overlap <= 1.0
        ):
            raise ValueError("PPE evaluation association_overlap must be between 0 and 1.")
        unsupported = sorted(set(self.class_thresholds) - set(PPE_OUTPUT_CLASSES))
        if unsupported:
            raise ValueError("Unsupported PPE threshold classes: " + ", ".join(unsupported))
        for class_name, threshold in self.class_thresholds.items():
            if isinstance(threshold, bool) or not 0.0 <= threshold <= 1.0:
                raise ValueError(
                    f"PPE evaluation threshold for {class_name} must be between 0 and 1."
                )

    @classmethod
    def from_mapping(cls, name: str, payload: object) -> PPEEvaluationVariant:
        if payload is None:
            values: Mapping[str, Any] = {}
        elif isinstance(payload, Mapping):
            values = payload
        else:
            raise ValueError(f"PPE evaluation variant '{name}' must be a mapping.")
        unknown = sorted(set(values) - _VARIANT_KEYS)
        if unknown:
            raise ValueError(
                f"PPE evaluation variant '{name}' contains unknown setting(s): "
                + ", ".join(unknown)
            )
        thresholds = values.get("class_thresholds", {})
        if not isinstance(thresholds, Mapping):
            raise ValueError(f"PPE evaluation variant '{name}'.class_thresholds must be a mapping.")
        padding = values.get("padding_ratio")
        return cls(
            name=name,
            image_size=_optional_int(values.get("image_size")),
            padding_x_ratio=_optional_float(values.get("padding_x_ratio", padding)),
            padding_top_ratio=_optional_float(values.get("padding_top_ratio", padding)),
            padding_bottom_ratio=_optional_float(values.get("padding_bottom_ratio", padding)),
            full_frame_enabled=_optional_bool(values.get("full_frame_enabled")),
            batch_size=_optional_int(values.get("batch_size")),
            association_overlap=_optional_float(values.get("association_overlap")),
            class_thresholds={
                str(key): _required_float(value, f"class_thresholds.{key}")
                for key, value in thresholds.items()
            },
        )

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "image_size": self.image_size,
            "padding_x_ratio": self.padding_x_ratio,
            "padding_top_ratio": self.padding_top_ratio,
            "padding_bottom_ratio": self.padding_bottom_ratio,
            "full_frame_enabled": self.full_frame_enabled,
            "batch_size": self.batch_size,
            "association_overlap": self.association_overlap,
            "class_thresholds": dict(sorted(self.class_thresholds.items())),
        }


@dataclass(frozen=True, slots=True)
class PPEEvaluationConfig:
    manifest_path: str = "data/annotations/ppe_evaluation.json"
    frames_dir: str = "data/processed/evaluations/ppe/frames"
    reports_dir: str = "data/processed/evaluations/ppe"
    default_split: str = "validation"
    warmup_frames: int = 1
    repetitions: int = 1
    variants: tuple[PPEEvaluationVariant, ...] = (PPEEvaluationVariant("baseline"),)

    def __post_init__(self) -> None:
        for label, value in {
            "manifest_path": self.manifest_path,
            "frames_dir": self.frames_dir,
            "reports_dir": self.reports_dir,
        }.items():
            if not value.strip():
                raise ValueError(f"PPE evaluation {label} must not be empty.")
        if self.default_split not in {"train", "validation", "test"}:
            raise ValueError("PPE evaluation default_split must be train, validation, or test.")
        if isinstance(self.warmup_frames, bool) or self.warmup_frames < 0:
            raise ValueError("PPE evaluation warmup_frames must be non-negative.")
        if isinstance(self.repetitions, bool) or self.repetitions < 1:
            raise ValueError("PPE evaluation repetitions must be at least 1.")
        if not self.variants:
            raise ValueError("At least one PPE evaluation variant is required.")
        names = [variant.name for variant in self.variants]
        if len(names) != len(set(names)):
            raise ValueError("PPE evaluation variant names must be unique.")

    @classmethod
    def from_document(cls, document: object) -> PPEEvaluationConfig:
        if not isinstance(document, Mapping):
            raise ValueError("Evaluation configuration must be a mapping.")
        section = document.get("ppe_evaluation", {})
        if not isinstance(section, Mapping):
            raise ValueError("ppe_evaluation must be a mapping.")
        paths = section.get("paths", {})
        benchmark = section.get("benchmark", {})
        if not isinstance(paths, Mapping):
            raise ValueError("ppe_evaluation.paths must be a mapping.")
        if not isinstance(benchmark, Mapping):
            raise ValueError("ppe_evaluation.benchmark must be a mapping.")
        defaults = cls()
        raw_variants = benchmark.get("variants", {"baseline": {}})
        variants = _parse_variants(raw_variants)
        return cls(
            manifest_path=str(paths.get("manifest", defaults.manifest_path)),
            frames_dir=str(paths.get("frames_dir", defaults.frames_dir)),
            reports_dir=str(paths.get("reports_dir", defaults.reports_dir)),
            default_split=str(section.get("default_split", defaults.default_split)),
            warmup_frames=_required_int(
                benchmark.get("warmup_frames", defaults.warmup_frames),
                "benchmark.warmup_frames",
            ),
            repetitions=_required_int(
                benchmark.get("repetitions", defaults.repetitions),
                "benchmark.repetitions",
            ),
            variants=variants,
        )

    def variant(self, name: str) -> PPEEvaluationVariant:
        for variant in self.variants:
            if variant.name == name:
                return variant
        available = ", ".join(item.name for item in self.variants)
        raise ValueError(f"Unknown PPE evaluation variant '{name}'. Expected: {available}.")


def load_ppe_evaluation_config(path: Path) -> PPEEvaluationConfig:
    try:
        document: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Evaluation configuration does not exist: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Evaluation configuration is invalid YAML: {path}: {exc}") from exc
    return PPEEvaluationConfig.from_document(document or {})


def _parse_variants(payload: object) -> tuple[PPEEvaluationVariant, ...]:
    if isinstance(payload, Mapping):
        return tuple(
            PPEEvaluationVariant.from_mapping(str(name), values) for name, values in payload.items()
        )
    if isinstance(payload, Sequence) and not isinstance(payload, str | bytes):
        variants: list[PPEEvaluationVariant] = []
        for entry in payload:
            if not isinstance(entry, Mapping) or not str(entry.get("name", "")).strip():
                raise ValueError(
                    "Each PPE evaluation benchmark variant must be a mapping with a name."
                )
            values = dict(entry)
            name = str(values.pop("name"))
            variants.append(PPEEvaluationVariant.from_mapping(name, values))
        return tuple(variants)
    raise ValueError("ppe_evaluation.benchmark.variants must be a mapping or sequence.")


def _optional_float(value: object) -> float | None:
    return None if value is None else _required_float(value, "numeric override")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _required_int(value, "integer override")


def _optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError("Boolean configuration values must be true or false.")
    return value


def _required_float(value: object, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"PPE evaluation {label} must be numeric, not boolean.")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"PPE evaluation {label} must be numeric.") from exc


def _required_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"PPE evaluation {label} must be an integer, not boolean or decimal.")
    return value
