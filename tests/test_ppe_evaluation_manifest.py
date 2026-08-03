from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from src.evaluation.manifest import AnnotationStatus, PersonBox
from src.evaluation.ppe_manifest import (
    DatasetSplit,
    PPEEvaluationFrame,
    PPEEvaluationManifest,
    PPEEvidenceBox,
    PPEItemAnnotation,
    PPEVisibility,
    PPEWorkerAnnotation,
    ppe_manifest_sha256,
)
from src.ppe.profile import PPE_ITEMS, PPEStatus


def _ppe_items(**overrides: PPEItemAnnotation) -> dict[str, PPEItemAnnotation]:
    result = {
        item: PPEItemAnnotation(PPEStatus.UNKNOWN, PPEVisibility.VISIBLE) for item in PPE_ITEMS
    }
    result.update(overrides)
    return result


def _complete_frame(
    *,
    frame_id: str = "frame-1",
    split: DatasetSplit = DatasetSplit.TEST,
    group_id: str = "camera-a/session-1",
    source_video: str = "data/raw/camera-a.mp4",
    source_sha256: str | None = "a" * 64,
    image_sha256: str | None = "b" * 64,
    frame_index: int = 12,
) -> PPEEvaluationFrame:
    worker = PPEWorkerAnnotation(
        worker_id="worker-1",
        bbox=PersonBox(10, 5, 80, 95),
        ppe=_ppe_items(
            helmet=PPEItemAnnotation(PPEStatus.PRESENT, PPEVisibility.VISIBLE),
            vest=PPEItemAnnotation(PPEStatus.MISSING, PPEVisibility.VISIBLE),
            gloves=PPEItemAnnotation(PPEStatus.UNKNOWN, PPEVisibility.NOT_VISIBLE),
        ),
    )
    return PPEEvaluationFrame(
        frame_id=frame_id,
        annotation_status=AnnotationStatus.COMPLETE,
        split=split,
        group_id=group_id,
        source_video=source_video,
        source_sha256=source_sha256,
        image_sha256=image_sha256,
        frame_index=frame_index,
        timestamp_seconds=0.4,
        image_path=f"data/annotations/ppe/{frame_id}.jpg",
        width=160,
        height=100,
        workers=(worker,),
        ppe_evidence=(
            PPEEvidenceBox(
                evidence_id=f"{frame_id}-helmet",
                owner_worker_id="worker-1",
                class_name="helmet",
                bbox=PersonBox(25, 5, 55, 25),
            ),
            PPEEvidenceBox(
                evidence_id=f"{frame_id}-no-vest",
                owner_worker_id="worker-1",
                class_name="no_vest",
                bbox=PersonBox(20, 30, 70, 70),
            ),
        ),
    )


def test_versioned_ppe_manifest_round_trip_preserves_provenance_and_manual_evidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ppe-evaluation.json"
    manifest = PPEEvaluationManifest(
        name="camera held-out PPE",
        annotation_status=AnnotationStatus.COMPLETE,
        frames=(_complete_frame(),),
        metadata={"reviewer": "human-review-required"},
    )

    manifest.save(path)
    loaded = PPEEvaluationManifest.load(path)

    assert loaded == manifest
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["annotation_status"] == "complete"
    assert payload["frames"][0]["split"] == "test"
    assert payload["frames"][0]["group_id"] == "camera-a/session-1"
    assert payload["frames"][0]["source_sha256"] == "a" * 64
    assert payload["frames"][0]["workers"][0]["ppe"]["gloves"] == {
        "status": "unknown",
        "visibility": "not_visible",
    }
    assert payload["frames"][0]["ppe_evidence"][0]["annotation_source"] == "manual"
    assert ppe_manifest_sha256(loaded) == ppe_manifest_sha256(manifest)
    assert ppe_manifest_sha256(replace(loaded, name="changed")) != ppe_manifest_sha256(loaded)


def test_complete_frame_requires_explicit_five_item_status_and_visibility() -> None:
    worker = PPEWorkerAnnotation(
        worker_id="worker",
        bbox=PersonBox(0, 0, 10, 10),
        ppe={"helmet": PPEItemAnnotation(PPEStatus.PRESENT, PPEVisibility.VISIBLE)},
    )

    with pytest.raises(ValueError, match="missing explicit PPE annotation"):
        PPEEvaluationFrame(
            frame_id="incomplete",
            annotation_status=AnnotationStatus.COMPLETE,
            split=DatasetSplit.VALIDATION,
            group_id="session",
            source_video="video.mp4",
            source_sha256="d" * 64,
            image_sha256="e" * 64,
            frame_index=0,
            image_path="frame.jpg",
            width=20,
            height=20,
            workers=(worker,),
        )

    with pytest.raises(ValueError, match="non-visible.*unknown"):
        PPEItemAnnotation(PPEStatus.MISSING, PPEVisibility.NOT_VISIBLE)

    with pytest.raises(ValueError, match="Complete PPE frames require source_sha256"):
        _complete_frame(source_sha256=None)

    with pytest.raises(ValueError, match="image_sha256"):
        _complete_frame(image_sha256=None)


def test_manual_evidence_must_be_canonical_owned_and_consistent() -> None:
    with pytest.raises(ValueError, match="canonical PPE class_name"):
        PPEEvidenceBox("evidence", "worker", "hardhat", PersonBox(0, 0, 5, 5))

    with pytest.raises(ValueError, match="annotation_source 'manual'"):
        PPEEvidenceBox(
            "evidence",
            "worker",
            "helmet",
            PersonBox(0, 0, 5, 5),
            annotation_source="model",
        )

    frame = _complete_frame()
    unknown_evidence = PPEEvidenceBox(
        "unknown-gloves",
        "worker-1",
        "gloves",
        PersonBox(20, 40, 30, 50),
    )
    with pytest.raises(ValueError, match="explicit UNKNOWN"):
        PPEEvaluationFrame(
            frame_id="bad-evidence",
            annotation_status=AnnotationStatus.COMPLETE,
            split=frame.split,
            group_id=frame.group_id,
            source_video=frame.source_video,
            source_sha256=frame.source_sha256,
            image_sha256=frame.image_sha256,
            frame_index=13,
            image_path="bad-evidence.jpg",
            width=frame.width,
            height=frame.height,
            workers=frame.workers,
            ppe_evidence=(unknown_evidence,),
        )

    unrelated = PPEEvidenceBox(
        "far-helmet",
        "worker-1",
        "helmet",
        PersonBox(120, 5, 150, 25),
    )
    with pytest.raises(ValueError, match="spatially unrelated"):
        PPEEvaluationFrame(
            frame_id="far-evidence",
            annotation_status=AnnotationStatus.COMPLETE,
            split=frame.split,
            group_id=frame.group_id,
            source_video=frame.source_video,
            source_sha256=frame.source_sha256,
            image_sha256=frame.image_sha256,
            frame_index=14,
            image_path="far-evidence.jpg",
            width=frame.width,
            height=frame.height,
            workers=frame.workers,
            ppe_evidence=(unrelated,),
        )


def test_source_groups_paths_and_hashes_cannot_cross_splits() -> None:
    train = _complete_frame(
        frame_id="train",
        split=DatasetSplit.TRAIN,
        group_id="same-camera",
        source_video="train-path.mp4",
        source_sha256="a" * 64,
    )
    test_same_group = _complete_frame(
        frame_id="test",
        split=DatasetSplit.TEST,
        group_id="same-camera",
        source_video="test-path.mp4",
        source_sha256="b" * 64,
    )
    with pytest.raises(ValueError, match="group_id.*spans dataset splits"):
        PPEEvaluationManifest(
            name="leaked group",
            annotation_status=AnnotationStatus.COMPLETE,
            frames=(train, test_same_group),
        )

    test_same_hash = _complete_frame(
        frame_id="test-hash",
        split=DatasetSplit.TEST,
        group_id="different-camera",
        source_video="duplicate-upload.mp4",
        source_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="source_sha256.*spans dataset splits"):
        PPEEvaluationManifest(
            name="leaked hash",
            annotation_status=AnnotationStatus.COMPLETE,
            frames=(train, test_same_hash),
        )

    test_same_path = _complete_frame(
        frame_id="test-path",
        split=DatasetSplit.TEST,
        group_id="different-camera",
        source_video="train-path.mp4",
        source_sha256="c" * 64,
        frame_index=13,
    )
    with pytest.raises(ValueError, match="source_video.*spans dataset splits"):
        PPEEvaluationManifest(
            name="leaked path",
            annotation_status=AnnotationStatus.COMPLETE,
            frames=(train, test_same_path),
        )


def test_manifest_parser_rejects_unknown_fields_and_noncanonical_hash() -> None:
    payload = {
        "schema_version": "1.0",
        "name": "draft",
        "annotation_status": "draft",
        "frames": [],
        "invented": True,
    }
    with pytest.raises(ValueError, match="unknown field"):
        PPEEvaluationManifest.from_dict(payload)

    with pytest.raises(ValueError, match="lowercase 64-character"):
        _complete_frame(source_sha256="A" * 64)

    frame_payload = _complete_frame().as_dict()
    frame_payload.pop("ppe_evidence")
    with pytest.raises(ValueError, match="missing required field.*ppe_evidence"):
        PPEEvaluationFrame.from_dict(frame_payload)
