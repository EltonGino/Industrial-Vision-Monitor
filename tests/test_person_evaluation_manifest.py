from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.evaluation.config import PersonEvaluationConfig, load_person_evaluation_config
from src.evaluation.manifest import (
    AnnotationStatus,
    PersonBox,
    PersonEvaluationFrame,
    PersonEvaluationManifest,
)


def test_versioned_manifest_round_trip_preserves_manual_boxes(tmp_path: Path) -> None:
    path = tmp_path / "person-evaluation.json"
    manifest = PersonEvaluationManifest(
        name="camera subset",
        frames=(
            PersonEvaluationFrame(
                frame_id="camera_frame_0001",
                source_video="data/raw/camera.mp4",
                frame_index=1,
                annotation_status=AnnotationStatus.COMPLETE,
                person_boxes=(PersonBox(10, 20, 40, 90),),
                image_path="data/annotations/frames/camera_frame_0001.jpg",
                width=160,
                height=100,
            ),
        ),
    )

    manifest.save(path)
    loaded = PersonEvaluationManifest.load(path)

    assert loaded == manifest
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["frames"][0]["person_boxes"] == [[10, 20, 40, 90]]


def test_complete_empty_frame_is_distinct_from_unannotated_draft() -> None:
    draft = PersonEvaluationFrame("draft", "video.mp4", 0)
    negative = PersonEvaluationFrame(
        "negative",
        "video.mp4",
        1,
        annotation_status=AnnotationStatus.COMPLETE,
    )

    assert draft.person_boxes == negative.person_boxes == ()
    assert draft.annotation_status is AnnotationStatus.DRAFT
    assert negative.annotation_status is AnnotationStatus.COMPLETE


def test_manifest_rejects_duplicate_source_frames() -> None:
    with pytest.raises(ValueError, match="source video/frame index"):
        PersonEvaluationManifest(
            name="duplicates",
            frames=(
                PersonEvaluationFrame("one", "video.mp4", 3),
                PersonEvaluationFrame("two", "video.mp4", 3),
            ),
        )


def test_manifest_rejects_non_finite_box_coordinates() -> None:
    with pytest.raises(ValueError, match="finite"):
        PersonBox(0, 0, float("nan"), 10)


def test_evaluation_config_documents_relative_height_buckets(tmp_path: Path) -> None:
    path = tmp_path / "evaluation.yaml"
    path.write_text(
        """
evaluation:
  iou_threshold: 0.6
  person_size:
    small_max_height_ratio: 0.1
    medium_max_height_ratio: 0.4
  benchmark:
    presets: [fast, accuracy]
    warmup_frames: 0
    repetitions: 2
""".strip(),
        encoding="utf-8",
    )

    config = load_person_evaluation_config(path)

    assert config.iou_threshold == 0.6
    assert config.small_max_height_ratio == 0.1
    assert config.medium_max_height_ratio == 0.4
    assert config.benchmark_presets == ("fast", "accuracy")
    assert config.benchmark_repetitions == 2

    with pytest.raises(ValueError, match="small_max"):
        PersonEvaluationConfig(
            small_max_height_ratio=0.5,
            medium_max_height_ratio=0.4,
        )

    with pytest.raises(ValueError, match="sequence of names"):
        PersonEvaluationConfig.from_document({"evaluation": {"benchmark": {"presets": "fast"}}})
