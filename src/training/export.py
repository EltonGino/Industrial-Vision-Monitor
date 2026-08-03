from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml

from src.evaluation.manifest import AnnotationStatus
from src.evaluation.ppe_manifest import (
    PPE_CANONICAL_CLASS_NAMES,
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEEvidenceBox,
)
from src.ppe.inference import WorkerCropConfig, resolve_worker_crop_region
from src.ppe.profile import PPEStatus
from src.training.ppe import (
    CANONICAL_PPE_CLASSES,
    PPETrainingError,
    validate_ppe_dataset_yaml,
)

_IMAGE_SUFFIXES = frozenset({".bmp", ".jpeg", ".jpg", ".png", ".webp"})
_SPLIT_DIRECTORY = {
    DatasetSplit.TRAIN: "train",
    DatasetSplit.VALIDATION: "val",
    DatasetSplit.TEST: "test",
}


@dataclass(frozen=True, slots=True)
class SourceImage:
    frame_id: str
    path: Path
    sha256: str
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "path": str(self.path),
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
        }


@dataclass(frozen=True, slots=True)
class LocalEvidence:
    evidence_id: str
    owner_worker_id: str
    class_name: str
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class ExportSample:
    frame: PPEEvaluationFrame
    source: SourceImage
    split_name: str
    output_name: str
    crop_bbox: tuple[int, int, int, int] | None
    crop_frame_clipped: bool
    worker_id: str | None
    evidence: tuple[LocalEvidence, ...]

    @property
    def is_reviewed_background(self) -> bool:
        return self.worker_id is None

    @property
    def width(self) -> int:
        if self.crop_bbox is None:
            return self.source.width
        return self.crop_bbox[2] - self.crop_bbox[0]

    @property
    def height(self) -> int:
        if self.crop_bbox is None:
            return self.source.height
        return self.crop_bbox[3] - self.crop_bbox[1]


@dataclass(frozen=True, slots=True)
class PPEExportPlan:
    project_root: Path
    manifest_path: Path
    manifest_name: str
    output_dir: Path
    worker_crop_config: WorkerCropConfig
    source_images: tuple[SourceImage, ...]
    samples: tuple[ExportSample, ...]
    skipped_worker_frames_without_evidence: tuple[str, ...]
    skipped_frames_with_visible_unknowns: tuple[str, ...]
    skipped_worker_crops: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        counts: dict[str, dict[str, int]] = {}
        for split_name in _SPLIT_DIRECTORY.values():
            selected = tuple(sample for sample in self.samples if sample.split_name == split_name)
            counts[split_name] = {
                "images": len(selected),
                "manual_evidence_boxes": sum(len(sample.evidence) for sample in selected),
                "worker_crops": sum(not sample.is_reviewed_background for sample in selected),
                "reviewed_background_frames": sum(
                    sample.is_reviewed_background for sample in selected
                ),
            }
        return {
            "mode": "dry_run",
            "manifest_path": str(self.manifest_path),
            "manifest_name": self.manifest_name,
            "output_dir": str(self.output_dir),
            "taxonomy": list(CANONICAL_PPE_CLASSES),
            "worker_crop_config": asdict(self.worker_crop_config),
            "source_images": [source.to_dict() for source in self.source_images],
            "split_counts": counts,
            "skipped_worker_frames_without_manual_evidence": list(
                self.skipped_worker_frames_without_evidence
            ),
            "skipped_frames_with_visible_or_partial_unknown_items": list(
                self.skipped_frames_with_visible_unknowns
            ),
            "skipped_worker_crops": list(self.skipped_worker_crops),
            "annotation_policy": {
                "exported_boxes": "manual PPE evidence only",
                "worker_samples": "production-equivalent padded manual-worker crops",
                "overlapping_crop_boxes": "all intersecting reviewed manual evidence",
                "empty_label_files": "complete reviewed worker-free frames only",
                "status_to_box_inference": False,
                "negative_box_from_silence": False,
                "visible_unknown_as_background": False,
            },
        }


@dataclass(frozen=True, slots=True)
class PPEExportResult:
    output_dir: Path
    dataset_yaml: Path
    export_manifest: Path
    export_manifest_hash_file: Path
    dataset_yaml_sha256: str
    dataset_content_sha256: str
    export_manifest_sha256: str
    exported_images: int
    exported_boxes: int
    reviewed_background_frames: int
    skipped_worker_frames_without_evidence: tuple[str, ...]
    skipped_frames_with_visible_unknowns: tuple[str, ...]
    skipped_worker_crops: tuple[str, ...]


def load_worker_crop_config(path: Path) -> WorkerCropConfig:
    """Load the production PPE worker-crop section without constructing a model."""

    try:
        document: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise PPETrainingError(f"Detection configuration does not exist: {path}") from exc
    except yaml.YAMLError as exc:
        raise PPETrainingError(f"Detection configuration is invalid YAML: {path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise PPETrainingError("Detection configuration must be a mapping.")
    detection = document.get("detection", document)
    if not isinstance(detection, Mapping):
        raise PPETrainingError("detection must be a mapping.")
    pipeline = detection.get("ppe_pipeline", {})
    if not isinstance(pipeline, Mapping):
        raise PPETrainingError("detection.ppe_pipeline must be a mapping.")
    worker_crops = pipeline.get("worker_crops", {})
    if not isinstance(worker_crops, Mapping):
        raise PPETrainingError("detection.ppe_pipeline.worker_crops must be a mapping.")
    try:
        return WorkerCropConfig.from_mapping(worker_crops)
    except (TypeError, ValueError) as exc:
        raise PPETrainingError(f"Invalid production worker-crop configuration: {exc}") from exc


def plan_ppe_training_export(
    manifest: PPEEvaluationManifest,
    *,
    manifest_path: Path,
    output_dir: Path,
    project_root: Path,
    worker_crop_config: WorkerCropConfig | None = None,
) -> PPEExportPlan:
    """Validate reviewed evidence and build a non-mutating, crop-aligned export plan."""

    root = project_root.expanduser().resolve()
    source_manifest = manifest_path.expanduser().resolve()
    target = _rooted(output_dir, root)
    _require_within(target, root, "PPE training dataset output")
    if target == root:
        raise PPETrainingError("PPE training dataset output cannot be the project root.")
    if manifest.annotation_status is not AnnotationStatus.COMPLETE:
        raise PPETrainingError(
            "Refusing training export: the PPE manifest is still draft. Complete and review "
            "every selected frame first."
        )
    if not manifest.frames:
        raise PPETrainingError("Refusing training export: the PPE manifest has no frames.")
    if tuple(PPE_CANONICAL_CLASS_NAMES) != CANONICAL_PPE_CLASSES:
        raise PPETrainingError(
            "PPE evaluation and training taxonomies disagree; do not export until they match."
        )

    crops = worker_crop_config or WorkerCropConfig()
    _validate_split_isolation(manifest.frames)
    sources: list[SourceImage] = []
    samples: list[ExportSample] = []
    skipped_without_evidence: list[str] = []
    skipped_visible_unknowns: list[str] = []
    skipped_crops: list[str] = []

    for frame in manifest.frames:
        if frame.annotation_status is not AnnotationStatus.COMPLETE:
            raise PPETrainingError(
                f"Refusing training export: frame {frame.frame_id} is still draft."
            )
        if any(evidence.annotation_source != "manual" for evidence in frame.ppe_evidence):
            raise PPETrainingError(
                f"Frame {frame.frame_id} contains non-manual PPE evidence; only manually "
                "authored boxes may become training labels."
            )

        source_path = _rooted(Path(frame.image_path), root)
        source = _inspect_source_image(frame, source_path)
        sources.append(source)

        if not frame.workers:
            if frame.ppe_evidence:
                raise PPETrainingError(
                    f"Reviewed background frame {frame.frame_id} unexpectedly contains PPE "
                    "evidence without a worker owner."
                )
            samples.append(_background_sample(frame, source))
            continue
        if _has_visible_unknown_item(frame):
            skipped_visible_unknowns.append(frame.frame_id)
            continue

        _validate_explicit_status_evidence(frame)
        if not frame.ppe_evidence:
            skipped_without_evidence.append(frame.frame_id)
            continue
        if not crops.enabled or crops.max_crops_per_frame == 0:
            skipped_crops.extend(
                f"{frame.frame_id}:{worker.worker_id}:worker crops disabled"
                for worker in frame.workers
            )
            continue

        seen_regions: set[tuple[int, int, int, int]] = set()
        ordered_workers = sorted(frame.workers, key=lambda worker: worker.worker_id)
        for index, worker in enumerate(ordered_workers):
            crop_id = f"{frame.frame_id}:{worker.worker_id}"
            if index >= crops.max_crops_per_frame:
                skipped_crops.append(f"{crop_id}:crop limit reached")
                continue
            resolved = resolve_worker_crop_region(
                worker.bbox.as_list(),
                (frame.width, frame.height),
                crops,
                name=f"worker_{worker.worker_id}",
            )
            if resolved is None:
                skipped_crops.append(f"{crop_id}:worker below crop minimum or invalid")
                continue
            region, frame_clipped = resolved
            if region.bbox in seen_regions:
                skipped_crops.append(f"{crop_id}:duplicate crop region")
                continue
            seen_regions.add(region.bbox)
            local_evidence = tuple(
                local
                for evidence in frame.ppe_evidence
                if (local := _evidence_in_crop(evidence, region.bbox)) is not None
            )
            if not local_evidence:
                skipped_crops.append(f"{crop_id}:no reviewed evidence intersects crop")
                continue
            samples.append(
                ExportSample(
                    frame=frame,
                    source=source,
                    split_name=_SPLIT_DIRECTORY[frame.split],
                    output_name=_safe_sample_name(frame, worker.worker_id),
                    crop_bbox=region.bbox,
                    crop_frame_clipped=frame_clipped,
                    worker_id=worker.worker_id,
                    evidence=local_evidence,
                )
            )

    selected_splits = {sample.split_name for sample in samples}
    missing_required = [name for name in ("train", "val") if name not in selected_splits]
    if missing_required:
        raise PPETrainingError(
            "Training export requires at least one safe sample in train and val. Missing: "
            f"{', '.join(missing_required)}. Worker frames without complete manual evidence, "
            "visible reviewer-unknown PPE, or a valid production crop cannot become implicit "
            "background labels."
        )
    if not any(sample.evidence for sample in samples):
        raise PPETrainingError("Training export has no manual PPE evidence boxes.")
    return PPEExportPlan(
        project_root=root,
        manifest_path=source_manifest,
        manifest_name=manifest.name,
        output_dir=target,
        worker_crop_config=crops,
        source_images=tuple(sources),
        samples=tuple(samples),
        skipped_worker_frames_without_evidence=tuple(skipped_without_evidence),
        skipped_frames_with_visible_unknowns=tuple(skipped_visible_unknowns),
        skipped_worker_crops=tuple(skipped_crops),
    )


def export_ppe_training_dataset(
    plan: PPEExportPlan,
    *,
    acknowledged_data_authorization: bool,
) -> PPEExportResult:
    """Atomically materialize an Ultralytics dataset after explicit data authorization."""

    if not acknowledged_data_authorization:
        raise PPETrainingError(
            "Dataset export was not authorized. Re-run with --export and "
            "--acknowledge-data-authorization only after verifying footage consent, usage "
            "rights, privacy, access controls, and retention requirements."
        )
    if plan.output_dir.exists():
        raise PPETrainingError(
            f"Refusing to overwrite existing PPE training dataset: {plan.output_dir}. "
            "Choose a new output directory or archive the existing export."
        )

    plan.output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{plan.output_dir.name}-", dir=plan.output_dir.parent)
    )
    try:
        for split_name in _SPLIT_DIRECTORY.values():
            (temporary / "images" / split_name).mkdir(parents=True)
            (temporary / "labels" / split_name).mkdir(parents=True)

        image_cache: dict[Path, tuple[Any, str]] = {}
        for sample in plan.samples:
            image, actual_hash = image_cache.get(sample.source.path, (None, ""))
            if image is None:
                image, actual_hash = _decode_image(sample.source.path)
                image_cache[sample.source.path] = image, actual_hash
            if actual_hash != sample.source.sha256:
                raise PPETrainingError(
                    f"Reviewed image changed after dry-run planning: {sample.source.path}. "
                    "Rebuild and review the export plan."
                )
            height, width = image.shape[:2]
            if (int(width), int(height)) != (sample.source.width, sample.source.height):
                raise PPETrainingError(
                    f"Decoded image dimensions changed for {sample.source.path}."
                )
            output_image = image
            if sample.crop_bbox is not None:
                x1, y1, x2, y2 = sample.crop_bbox
                output_image = image[y1:y2, x1:x2]
            image_destination = temporary / "images" / sample.split_name / sample.output_name
            _write_png(image_destination, output_image)
            label_path = (
                temporary / "labels" / sample.split_name / f"{Path(sample.output_name).stem}.txt"
            )
            lines = tuple(
                _yolo_label(evidence, sample.width, sample.height) for evidence in sample.evidence
            )
            if not lines and not sample.is_reviewed_background:
                raise PPETrainingError(
                    f"Internal export guard refused an empty worker-crop label for "
                    f"{sample.frame.frame_id}:{sample.worker_id}."
                )
            label_path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")

        dataset_document: dict[str, Any] = {
            "train": "images/train",
            "val": "images/val",
            "names": list(CANONICAL_PPE_CLASSES),
        }
        if any(sample.split_name == "test" for sample in plan.samples):
            dataset_document["test"] = "images/test"
        dataset_yaml = temporary / "dataset.yaml"
        dataset_yaml.write_text(yaml.safe_dump(dataset_document, sort_keys=False), encoding="utf-8")

        initial_definition = validate_ppe_dataset_yaml(dataset_yaml)
        export_metadata = {
            "schema_version": "1.0",
            "source_manifest": str(plan.manifest_path),
            "manifest_name": plan.manifest_name,
            "taxonomy": list(CANONICAL_PPE_CLASSES),
            "worker_crop_config": asdict(plan.worker_crop_config),
            "source_images": [source.to_dict() for source in plan.source_images],
            "samples": [_sample_metadata(sample) for sample in plan.samples],
            "split_counts": plan.to_dict()["split_counts"],
            "skipped_worker_frames_without_manual_evidence": list(
                plan.skipped_worker_frames_without_evidence
            ),
            "skipped_frames_with_visible_or_partial_unknown_items": list(
                plan.skipped_frames_with_visible_unknowns
            ),
            "skipped_worker_crops": list(plan.skipped_worker_crops),
            "annotation_policy": plan.to_dict()["annotation_policy"],
            "integrity": {
                "dataset_yaml_sha256": initial_definition.dataset_yaml_sha256,
                "dataset_content_sha256": initial_definition.dataset_content_sha256,
            },
        }
        export_manifest = temporary / "export_manifest.json"
        export_manifest.write_text(json.dumps(export_metadata, indent=2) + "\n", encoding="utf-8")
        export_manifest_sha256 = _sha256(export_manifest)
        hash_file = temporary / "export_manifest.sha256"
        hash_file.write_text(f"{export_manifest_sha256}  export_manifest.json\n", encoding="utf-8")

        verified_definition = validate_ppe_dataset_yaml(dataset_yaml)
        if verified_definition.export_manifest_sha256 != export_manifest_sha256:
            raise PPETrainingError("Export-manifest integrity verification did not round-trip.")
        temporary.replace(plan.output_dir)
    except PPETrainingError:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    except OSError as exc:
        shutil.rmtree(temporary, ignore_errors=True)
        raise PPETrainingError(
            f"Could not write PPE training dataset under {plan.output_dir}: {exc}"
        ) from exc

    return PPEExportResult(
        output_dir=plan.output_dir,
        dataset_yaml=plan.output_dir / "dataset.yaml",
        export_manifest=plan.output_dir / "export_manifest.json",
        export_manifest_hash_file=plan.output_dir / "export_manifest.sha256",
        dataset_yaml_sha256=verified_definition.dataset_yaml_sha256,
        dataset_content_sha256=verified_definition.dataset_content_sha256,
        export_manifest_sha256=export_manifest_sha256,
        exported_images=len(plan.samples),
        exported_boxes=sum(len(sample.evidence) for sample in plan.samples),
        reviewed_background_frames=sum(sample.is_reviewed_background for sample in plan.samples),
        skipped_worker_frames_without_evidence=plan.skipped_worker_frames_without_evidence,
        skipped_frames_with_visible_unknowns=plan.skipped_frames_with_visible_unknowns,
        skipped_worker_crops=plan.skipped_worker_crops,
    )


def _background_sample(frame: PPEEvaluationFrame, source: SourceImage) -> ExportSample:
    return ExportSample(
        frame=frame,
        source=source,
        split_name=_SPLIT_DIRECTORY[frame.split],
        output_name=_safe_sample_name(frame, None),
        crop_bbox=None,
        crop_frame_clipped=False,
        worker_id=None,
        evidence=(),
    )


def _inspect_source_image(frame: PPEEvaluationFrame, path: Path) -> SourceImage:
    if path.suffix.casefold() not in _IMAGE_SUFFIXES:
        raise PPETrainingError(
            f"Frame {frame.frame_id} uses unsupported training image type "
            f"'{path.suffix.casefold()}'. Expected one of: "
            f"{', '.join(sorted(_IMAGE_SUFFIXES))}."
        )
    image, digest = _decode_image(path)
    if frame.image_sha256 is None or digest != frame.image_sha256:
        raise PPETrainingError(
            f"Reviewed image SHA-256 mismatch for frame {frame.frame_id}: manifest declares "
            f"{frame.image_sha256 or '<missing>'}, but {path} contains {digest}. Re-extract and "
            "review the frame instead of exporting changed bytes."
        )
    height, width = image.shape[:2]
    if (int(width), int(height)) != (frame.width, frame.height):
        raise PPETrainingError(
            f"Reviewed image dimensions for frame {frame.frame_id} are "
            f"{int(width)}x{int(height)}, but the manifest declares "
            f"{frame.width}x{frame.height}. Re-extract or correct the reviewed frame."
        )
    return SourceImage(
        frame_id=frame.frame_id,
        path=path,
        sha256=digest,
        width=int(width),
        height=int(height),
    )


def _decode_image(path: Path) -> tuple[Any, str]:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise PPETrainingError(f"Could not read reviewed image {path}: {exc}") from exc
    try:
        import cv2
        import numpy as np
    except ImportError as exc:  # pragma: no cover - project requirements include both
        raise PPETrainingError(
            "OpenCV and NumPy are required to verify/export PPE training images. Run make setup."
        ) from exc
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or len(image.shape) < 2 or image.shape[0] < 1 or image.shape[1] < 1:
        raise PPETrainingError(
            f"Reviewed image cannot be decoded: {path}. Re-extract it before export."
        )
    return image, hashlib.sha256(payload).hexdigest()


def _write_png(path: Path, image: Any) -> None:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - project requirements include it
        raise PPETrainingError(
            "OpenCV is required to export PPE crop images. Run make setup."
        ) from exc
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise PPETrainingError(f"OpenCV could not encode PPE training image: {path}")
    try:
        path.write_bytes(encoded.tobytes())
    except OSError as exc:
        raise PPETrainingError(f"Could not write PPE training image {path}: {exc}") from exc


def _validate_split_isolation(frames: tuple[PPEEvaluationFrame, ...]) -> None:
    for label, key in (
        ("group_id", lambda frame: frame.group_id),
        ("source_video", lambda frame: frame.source_video),
        ("image_path", lambda frame: frame.image_path),
    ):
        seen: dict[str, DatasetSplit] = {}
        for frame in frames:
            value = key(frame)
            prior = seen.setdefault(value, frame.split)
            if prior is not frame.split:
                raise PPETrainingError(
                    f"Refusing export: {label} '{value}' spans '{prior.value}' and "
                    f"'{frame.split.value}'. Split groups must remain isolated."
                )


def _validate_explicit_status_evidence(frame: PPEEvaluationFrame) -> None:
    evidence_keys = {
        (evidence.owner_worker_id, evidence.item, evidence.status)
        for evidence in frame.ppe_evidence
    }
    for worker in frame.workers:
        for item, annotation in worker.ppe.items():
            if annotation.status is PPEStatus.UNKNOWN:
                continue
            if (worker.worker_id, item, annotation.status) not in evidence_keys:
                raise PPETrainingError(
                    f"Frame {frame.frame_id} worker {worker.worker_id} declares explicit "
                    f"{item}={annotation.status.value} without a matching manual evidence box. "
                    "Add the box or change the reviewed status; the exporter will not invent it."
                )


def _has_visible_unknown_item(frame: PPEEvaluationFrame) -> bool:
    return any(
        annotation.status is PPEStatus.UNKNOWN
        and annotation.visibility.value in {"visible", "partially_visible"}
        for worker in frame.workers
        for annotation in worker.ppe.values()
    )


def _evidence_in_crop(
    evidence: PPEEvidenceBox,
    crop_bbox: tuple[int, int, int, int],
) -> LocalEvidence | None:
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_bbox
    left = max(float(evidence.bbox.x1), crop_x1)
    top = max(float(evidence.bbox.y1), crop_y1)
    right = min(float(evidence.bbox.x2), crop_x2)
    bottom = min(float(evidence.bbox.y2), crop_y2)
    if right <= left or bottom <= top:
        return None
    return LocalEvidence(
        evidence_id=evidence.evidence_id,
        owner_worker_id=evidence.owner_worker_id,
        class_name=evidence.class_name,
        bbox=(left - crop_x1, top - crop_y1, right - crop_x1, bottom - crop_y1),
    )


def _yolo_label(evidence: LocalEvidence, width: int, height: int) -> str:
    class_id = CANONICAL_PPE_CLASSES.index(evidence.class_name)
    x1, y1, x2, y2 = evidence.bbox
    center_x = (x1 + x2) / 2.0 / width
    center_y = (y1 + y2) / 2.0 / height
    box_width = (x2 - x1) / width
    box_height = (y2 - y1) / height
    return f"{class_id} {center_x:.8f} {center_y:.8f} {box_width:.8f} {box_height:.8f}"


def _safe_sample_name(frame: PPEEvaluationFrame, worker_id: str | None) -> str:
    raw_name = frame.frame_id if worker_id is None else f"{frame.frame_id}-worker-{worker_id}"
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("._-") or "sample"
    slug = slug[:80]
    token = hashlib.sha256(
        f"{frame.frame_id}\0{frame.source_video}\0{frame.frame_index}\0{worker_id}".encode()
    ).hexdigest()[:12]
    return f"{slug}-{token}.png"


def _sample_metadata(sample: ExportSample) -> dict[str, Any]:
    return {
        "frame_id": sample.frame.frame_id,
        "worker_id": sample.worker_id,
        "split": sample.split_name,
        "output_name": sample.output_name,
        "crop_bbox": list(sample.crop_bbox) if sample.crop_bbox is not None else None,
        "crop_frame_clipped": sample.crop_frame_clipped,
        "reviewed_background": sample.is_reviewed_background,
        "manual_evidence": [
            {
                "evidence_id": evidence.evidence_id,
                "owner_worker_id": evidence.owner_worker_id,
                "class_name": evidence.class_name,
                "local_bbox": list(evidence.bbox),
            }
            for evidence in sample.evidence
        ],
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise PPETrainingError(f"Could not hash {path}: {exc}") from exc
    return digest.hexdigest()


def _rooted(path: Path, root: Path) -> Path:
    expanded = path.expanduser()
    return (expanded if expanded.is_absolute() else root / expanded).resolve()


def _require_within(candidate: Path, root: Path, label: str) -> None:
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PPETrainingError(f"Unsafe {label} outside the project root: {candidate}") from exc
