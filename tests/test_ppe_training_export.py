from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEEvidenceBox,
    PPEItemAnnotation,
    PPEVisibility,
    PPEWorkerAnnotation,
)
from src.ppe.inference import WorkerCropConfig
from src.ppe.profile import PPE_ITEMS, PPEStatus
from src.training import (
    CANONICAL_PPE_CLASSES,
    PPETrainingError,
    export_ppe_training_dataset,
    load_worker_crop_config,
    plan_ppe_training_export,
    validate_ppe_dataset_yaml,
)

ROOT = Path(__file__).resolve().parents[1]


def _ppe(status_item: str, status: PPEStatus) -> dict[str, PPEItemAnnotation]:
    return {
        item: PPEItemAnnotation(
            status=status if item == status_item else PPEStatus.UNKNOWN,
            visibility=(
                PPEVisibility.VISIBLE if item == status_item else PPEVisibility.NOT_VISIBLE
            ),
        )
        for item in PPE_ITEMS
    }


def _worker_frame(
    root: Path,
    *,
    frame_id: str,
    split: DatasetSplit,
    group_id: str,
    class_name: str | None,
) -> PPEEvaluationFrame:
    image = root / f"{frame_id}.jpg"
    assert cv2.imwrite(str(image), np.zeros((200, 100, 3), dtype=np.uint8))
    item = class_name.removeprefix("no_") if class_name else "helmet"
    status = (
        PPEStatus.UNKNOWN
        if class_name is None
        else PPEStatus.MISSING
        if class_name.startswith("no_")
        else PPEStatus.PRESENT
    )
    ppe = (
        _ppe(item, status)
        if class_name is not None
        else {
            name: PPEItemAnnotation(PPEStatus.UNKNOWN, PPEVisibility.NOT_VISIBLE)
            for name in PPE_ITEMS
        }
    )
    worker = PPEWorkerAnnotation(
        worker_id="worker-1",
        bbox=PersonBox(10, 10, 90, 190),
        ppe=ppe,
    )
    evidence = (
        (
            PPEEvidenceBox(
                evidence_id=f"evidence-{frame_id}",
                owner_worker_id="worker-1",
                class_name=class_name,
                bbox=PersonBox(20, 20, 60, 60),
            ),
        )
        if class_name
        else ()
    )
    return PPEEvaluationFrame(
        frame_id=frame_id,
        annotation_status=AnnotationStatus.COMPLETE,
        split=split,
        group_id=group_id,
        source_video=f"{group_id}.mp4",
        source_sha256=hashlib.sha256(group_id.encode()).hexdigest(),
        image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        frame_index=1 if frame_id == "unboxed-worker" else 0,
        image_path=str(image),
        width=100,
        height=200,
        workers=(worker,),
        ppe_evidence=evidence,
    )


def _background_frame(root: Path) -> PPEEvaluationFrame:
    image = root / "background.jpg"
    assert cv2.imwrite(str(image), np.zeros((200, 100, 3), dtype=np.uint8))
    return PPEEvaluationFrame(
        frame_id="background",
        annotation_status=AnnotationStatus.COMPLETE,
        split=DatasetSplit.TEST,
        group_id="camera-test",
        source_video="camera-test.mp4",
        source_sha256=hashlib.sha256(b"camera-test").hexdigest(),
        image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
        frame_index=0,
        image_path=str(image),
        width=100,
        height=200,
    )


def _manifest(root: Path, *, include_unboxed_worker: bool = False) -> PPEEvaluationManifest:
    frames = [
        _worker_frame(
            root,
            frame_id="train-positive",
            split=DatasetSplit.TRAIN,
            group_id="camera-train",
            class_name="helmet",
        ),
        _worker_frame(
            root,
            frame_id="val-negative",
            split=DatasetSplit.VALIDATION,
            group_id="camera-val",
            class_name="no_gloves",
        ),
        _background_frame(root),
    ]
    if include_unboxed_worker:
        frames.append(
            _worker_frame(
                root,
                frame_id="unboxed-worker",
                split=DatasetSplit.TRAIN,
                group_id="camera-train",
                class_name=None,
            )
        )
    return PPEEvaluationManifest(
        name="manual PPE labels",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=tuple(frames),
    )


def test_export_writes_only_manual_boxes_and_reviewed_background_empty_label(
    tmp_path: Path,
) -> None:
    manifest = _manifest(tmp_path, include_unboxed_worker=True)
    plan = plan_ppe_training_export(
        manifest,
        manifest_path=tmp_path / "manifest.json",
        output_dir=Path("processed/ppe"),
        project_root=tmp_path,
    )

    assert plan.skipped_worker_frames_without_evidence == ("unboxed-worker",)
    result = export_ppe_training_dataset(plan, acknowledged_data_authorization=True)

    assert result.exported_images == 3
    assert result.exported_boxes == 2
    assert len(result.dataset_yaml_sha256) == 64
    assert len(result.dataset_content_sha256) == 64
    assert len(result.export_manifest_sha256) == 64
    labels = sorted(result.output_dir.glob("labels/*/*.txt"))
    assert len(labels) == 3
    contents = [label.read_text(encoding="utf-8") for label in labels]
    assert sum(not content for content in contents) == 1
    assert any(content.startswith("0 ") for content in contents)
    assert any(content.startswith("7 ") for content in contents)
    dataset = yaml.safe_load(result.dataset_yaml.read_text(encoding="utf-8"))
    assert dataset["names"] == list(CANONICAL_PPE_CLASSES)
    assert dataset["train"] == "images/train"
    assert dataset["val"] == "images/val"
    assert dataset["test"] == "images/test"
    assert "path" not in dataset
    export_manifest = yaml.safe_load(result.export_manifest.read_text(encoding="utf-8"))
    source_hashes = export_manifest["source_images"]
    assert all(len(source["sha256"]) == 64 for source in source_hashes)
    definition = validate_ppe_dataset_yaml(result.dataset_yaml)
    assert definition.dataset_yaml_sha256 == result.dataset_yaml_sha256
    assert definition.dataset_content_sha256 == result.dataset_content_sha256
    assert definition.export_manifest_sha256 == result.export_manifest_sha256
    assert result.export_manifest_hash_file.read_text(encoding="utf-8").startswith(
        result.export_manifest_sha256
    )

    from ultralytics.data import utils as ultralytics_data_utils

    original_check_font = ultralytics_data_utils.check_font
    ultralytics_data_utils.check_font = lambda *_args, **_kwargs: None
    try:
        checked = ultralytics_data_utils.check_det_dataset(
            str(result.dataset_yaml), autodownload=False
        )
    finally:
        ultralytics_data_utils.check_font = original_check_font
    assert Path(checked["train"]) == result.output_dir / "images/train"
    assert Path(checked["val"]) == result.output_dir / "images/val"


def test_export_requires_explicit_data_authorization(tmp_path: Path) -> None:
    plan = plan_ppe_training_export(
        _manifest(tmp_path),
        manifest_path=tmp_path / "manifest.json",
        output_dir=Path("processed/ppe"),
        project_root=tmp_path,
    )

    with pytest.raises(PPETrainingError, match="not authorized"):
        export_ppe_training_dataset(plan, acknowledged_data_authorization=False)
    assert not plan.output_dir.exists()


def test_export_uses_checked_in_production_worker_crop_config() -> None:
    config = load_worker_crop_config(ROOT / "configs/detection.yaml")

    assert config.padding_x_ratio == 0.20
    assert config.padding_top_ratio == 0.20
    assert config.padding_bottom_ratio == 0.20
    assert config.min_person_width_px == 24
    assert config.min_person_height_px == 80


def test_export_rejects_decoded_manifest_dimension_mismatch(tmp_path: Path) -> None:
    frame = replace(
        _worker_frame(
            tmp_path,
            frame_id="wrong-dimensions",
            split=DatasetSplit.TRAIN,
            group_id="camera-train",
            class_name="helmet",
        ),
        width=101,
    )
    validation = _worker_frame(
        tmp_path,
        frame_id="valid-val-dimensions",
        split=DatasetSplit.VALIDATION,
        group_id="camera-val",
        class_name="helmet",
    )
    manifest = PPEEvaluationManifest(
        name="dimension mismatch",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame, validation),
    )

    with pytest.raises(PPETrainingError, match="manifest declares 101x200"):
        plan_ppe_training_export(
            manifest,
            manifest_path=tmp_path / "manifest.json",
            output_dir=Path("processed/ppe"),
            project_root=tmp_path,
        )


def test_export_rejects_reviewed_image_hash_mismatch(tmp_path: Path) -> None:
    frame = replace(
        _worker_frame(
            tmp_path,
            frame_id="wrong-image-hash",
            split=DatasetSplit.TRAIN,
            group_id="camera-train",
            class_name="helmet",
        ),
        image_sha256="0" * 64,
    )
    validation = _worker_frame(
        tmp_path,
        frame_id="valid-val-hash",
        split=DatasetSplit.VALIDATION,
        group_id="camera-val",
        class_name="helmet",
    )
    manifest = PPEEvaluationManifest(
        name="image hash mismatch",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame, validation),
    )

    with pytest.raises(PPETrainingError, match="Reviewed image SHA-256 mismatch"):
        plan_ppe_training_export(
            manifest,
            manifest_path=tmp_path / "manifest.json",
            output_dir=Path("processed/ppe"),
            project_root=tmp_path,
        )


def test_export_reports_visible_reviewer_unknown_without_using_it(tmp_path: Path) -> None:
    unknown = _worker_frame(
        tmp_path,
        frame_id="visible-unknown",
        split=DatasetSplit.TRAIN,
        group_id="camera-unknown",
        class_name=None,
    )
    unknown_ppe = dict(unknown.workers[0].ppe)
    unknown_ppe["helmet"] = PPEItemAnnotation(PPEStatus.UNKNOWN, PPEVisibility.PARTIALLY_VISIBLE)
    object.__setattr__(
        unknown,
        "workers",
        (replace(unknown.workers[0], ppe=unknown_ppe),),
    )
    base = _manifest(tmp_path)
    manifest = replace(base, frames=(*base.frames, unknown))

    plan = plan_ppe_training_export(
        manifest,
        manifest_path=tmp_path / "manifest.json",
        output_dir=Path("processed/ppe"),
        project_root=tmp_path,
    )

    assert plan.skipped_frames_with_visible_unknowns == ("visible-unknown",)
    assert all(sample.frame.frame_id != "visible-unknown" for sample in plan.samples)


def test_overlapping_worker_crop_remaps_all_intersecting_manual_evidence(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "overlap.png"
    assert cv2.imwrite(str(image_path), np.zeros((300, 300, 3), dtype=np.uint8))
    ppe = _ppe("helmet", PPEStatus.PRESENT)
    workers = (
        PPEWorkerAnnotation("worker-1", PersonBox(40, 50, 140, 250), ppe),
        PPEWorkerAnnotation("worker-2", PersonBox(130, 50, 230, 250), ppe),
    )
    evidence = (
        PPEEvidenceBox("helmet-1", "worker-1", "helmet", PersonBox(70, 60, 100, 90)),
        PPEEvidenceBox("helmet-2", "worker-2", "helmet", PersonBox(145, 60, 155, 90)),
    )
    train = PPEEvaluationFrame(
        frame_id="overlap",
        annotation_status=AnnotationStatus.COMPLETE,
        split=DatasetSplit.TRAIN,
        group_id="overlap-camera",
        source_video="overlap.mp4",
        source_sha256=hashlib.sha256(b"overlap-camera").hexdigest(),
        image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
        frame_index=0,
        image_path=str(image_path),
        width=300,
        height=300,
        workers=workers,
        ppe_evidence=evidence,
    )
    validation = _worker_frame(
        tmp_path,
        frame_id="overlap-val",
        split=DatasetSplit.VALIDATION,
        group_id="overlap-val-camera",
        class_name="helmet",
    )
    manifest = PPEEvaluationManifest(
        name="overlapping crops",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(train, validation),
    )
    plan = plan_ppe_training_export(
        manifest,
        manifest_path=tmp_path / "manifest.json",
        output_dir=Path("processed/overlap"),
        project_root=tmp_path,
        worker_crop_config=WorkerCropConfig(),
    )

    train_samples = [sample for sample in plan.samples if sample.split_name == "train"]
    assert [len(sample.evidence) for sample in train_samples] == [2, 1]
    assert train_samples[0].crop_bbox == (20, 10, 160, 290)
    result = export_ppe_training_dataset(plan, acknowledged_data_authorization=True)
    label_counts = sorted(
        len(path.read_text(encoding="utf-8").splitlines())
        for path in (result.output_dir / "labels/train").glob("*.txt")
    )
    assert label_counts == [1, 2]
    exported_shapes = sorted(
        cv2.imread(str(path)).shape[:2]
        for path in (result.output_dir / "images/train").glob("*.png")
    )
    assert exported_shapes == [(280, 140), (280, 140)]


def test_export_integrity_detects_label_tampering(tmp_path: Path) -> None:
    plan = plan_ppe_training_export(
        _manifest(tmp_path),
        manifest_path=tmp_path / "manifest.json",
        output_dir=Path("processed/ppe"),
        project_root=tmp_path,
    )
    result = export_ppe_training_dataset(plan, acknowledged_data_authorization=True)
    label = next((result.output_dir / "labels/train").glob("*.txt"))
    label.write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    with pytest.raises(PPETrainingError, match="content hash does not match"):
        validate_ppe_dataset_yaml(result.dataset_yaml)


def test_export_never_infers_box_from_explicit_status(tmp_path: Path) -> None:
    frame = _worker_frame(
        tmp_path,
        frame_id="missing-manual-box",
        split=DatasetSplit.TRAIN,
        group_id="camera-train",
        class_name=None,
    )
    worker = PPEWorkerAnnotation(
        worker_id=frame.workers[0].worker_id,
        bbox=frame.workers[0].bbox,
        ppe=_ppe("helmet", PPEStatus.MISSING),
    )
    object.__setattr__(frame, "workers", (worker,))
    validation = _worker_frame(
        tmp_path,
        frame_id="valid-val",
        split=DatasetSplit.VALIDATION,
        group_id="camera-val",
        class_name="helmet",
    )
    manifest = PPEEvaluationManifest(
        name="status without box",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(frame, validation),
    )

    with pytest.raises(PPETrainingError, match="without a matching manual evidence box"):
        plan_ppe_training_export(
            manifest,
            manifest_path=tmp_path / "manifest.json",
            output_dir=Path("processed/ppe"),
            project_root=tmp_path,
        )


def test_export_rechecks_group_split_leakage(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    leaking = object.__new__(PPEEvaluationManifest)
    object.__setattr__(leaking, "name", manifest.name)
    object.__setattr__(leaking, "annotation_status", AnnotationStatus.COMPLETE)
    object.__setattr__(leaking, "schema_version", manifest.schema_version)
    object.__setattr__(leaking, "metadata", {})
    validation = manifest.frames[1]
    object.__setattr__(
        validation,
        "group_id",
        manifest.frames[0].group_id,
    )
    object.__setattr__(leaking, "frames", manifest.frames)

    with pytest.raises(PPETrainingError, match="spans 'train' and 'validation'"):
        plan_ppe_training_export(
            leaking,
            manifest_path=tmp_path / "manifest.json",
            output_dir=Path("processed/ppe"),
            project_root=tmp_path,
        )
