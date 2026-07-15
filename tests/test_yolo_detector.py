from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.detection.factory import detector_from_config
from src.detection.yolo_detector import (
    UnsupportedModelClassesError,
    YoloDependencyError,
    YoloDetector,
    YoloWeightsError,
)


class FakeBoxes:
    def __init__(
        self, xyxy: list[list[float]], confidence: list[float], class_ids: list[int]
    ) -> None:
        self.xyxy = xyxy
        self.conf = confidence
        self.cls = class_ids


class FakeResult:
    def __init__(self, names: dict[int, str], boxes: FakeBoxes) -> None:
        self.names = names
        self.boxes = boxes


class FakeModel:
    def __init__(
        self,
        names: dict[int, str],
        boxes: FakeBoxes | None = None,
        *,
        supports_prompts: bool = True,
    ) -> None:
        self.names = names
        self.boxes = boxes or FakeBoxes([], [], [])
        self.predict_calls: list[dict[str, Any]] = []
        self.prompt_calls: list[list[str]] = []
        if not supports_prompts:
            self.set_classes = None  # type: ignore[assignment]

    def set_classes(self, prompts: list[str]) -> None:
        self.prompt_calls.append(prompts)
        self.names = dict(enumerate(prompts))

    def predict(self, **options: Any) -> list[FakeResult]:
        self.predict_calls.append(options)
        return [FakeResult(self.names, self.boxes)]


def _weight_file(tmp_path: Path) -> Path:
    weights = tmp_path / "ppe.pt"
    weights.touch()
    return weights


def test_yolo_is_lazy_and_converts_aliases_with_class_thresholds(tmp_path: Path) -> None:
    model = FakeModel(
        {0: "Worker", 1: "Hard-Hat", 2: "Safety Vest", 3: "dog", 4: "truck"},
        FakeBoxes(
            [[1.2, 2.4, 20.7, 42.1], [2, 3, 8, 9], [3, 10, 15, 30], [0, 0, 2, 2], [9, 9, 30, 30]],
            [0.91, 0.79, 0.59, 0.99, 0.77],
            [0, 1, 2, 3, 4],
        ),
    )
    loads: list[str] = []

    def load_model(path: str) -> FakeModel:
        loads.append(path)
        return model

    detector = YoloDetector(
        _weight_file(tmp_path),
        confidence_threshold=0.5,
        class_thresholds={"helmet": 0.8, "vest": 0.55},
        required_classes=("person", "helmet", "vest", "vehicle"),
        model_factory=load_model,
    )

    assert loads == []
    detections = detector.detect(frame=object(), frame_index=7)

    assert loads == [str(tmp_path / "ppe.pt")]
    assert [detection.class_name for detection in detections] == ["person", "vest", "vehicle"]
    assert detections[0].bbox == [1, 2, 21, 42]
    assert detections[0].metadata["raw_class_name"] == "Worker"
    assert detections[0].metadata["frame_index"] == 7
    assert model.predict_calls[0]["conf"] == 0.5
    assert model.predict_calls[0]["verbose"] is False


def test_yolo_world_applies_prompts_before_validating_classes(tmp_path: Path) -> None:
    prompts = ["person", "hard hat", "safety vest", "forklift", "truck"]
    model = FakeModel({}, FakeBoxes([[1, 2, 3, 4]], [0.9], [1]))
    detector = YoloDetector(
        _weight_file(tmp_path),
        prompts=prompts,
        required_classes=("person", "helmet", "vest", "forklift", "vehicle"),
        model_factory=lambda _: model,
    )

    detections = detector.detect(frame=object(), frame_index=0)

    assert model.prompt_calls == [prompts]
    assert [detection.class_name for detection in detections] == ["helmet"]


def test_yolo_supports_custom_aliases(tmp_path: Path) -> None:
    model = FakeModel(
        {0: "crew member", 1: "cranial shell"},
        FakeBoxes([[0, 0, 20, 40], [2, 2, 8, 8]], [0.9, 0.8], [0, 1]),
    )
    detector = YoloDetector(
        _weight_file(tmp_path),
        class_aliases={"crew member": "person", "cranial shell": "helmet"},
        required_classes=("person", "helmet"),
        model_factory=lambda _: model,
    )

    assert [item.class_name for item in detector.detect(object(), 0)] == ["person", "helmet"]


def test_yolo_preserves_explicit_negative_ppe_evidence(tmp_path: Path) -> None:
    model = FakeModel(
        {0: "person", 1: "NO-Hardhat", 2: "no safety vest", 3: "no-goggles"},
        FakeBoxes(
            [[0, 0, 20, 80], [2, 1, 17, 18], [2, 20, 18, 55], [4, 5, 16, 14]],
            [0.95, 0.88, 0.91, 0.84],
            [0, 1, 2, 3],
        ),
    )
    detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person", "no_helmet", "no_vest", "no_goggles"),
        model_factory=lambda _: model,
    )

    assert [item.class_name for item in detector.detect(object(), 0)] == [
        "person",
        "no_helmet",
        "no_vest",
        "no_goggles",
    ]


def test_yolo_reports_missing_weights_without_loading_a_model(tmp_path: Path) -> None:
    called = False

    def unexpected_load(_: str) -> FakeModel:
        nonlocal called
        called = True
        return FakeModel({})

    detector = YoloDetector(tmp_path / "missing.pt", model_factory=unexpected_load)

    with pytest.raises(YoloWeightsError, match="weights were not found"):
        detector.detect(object(), 0)
    assert called is False


def test_yolo_reports_missing_dependency_actionably(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing_dependency() -> Any:
        raise YoloDependencyError("Install ultralytics to enable real detection.")

    monkeypatch.setattr("src.detection.yolo_detector._import_yolo", missing_dependency)
    detector = YoloDetector(_weight_file(tmp_path))

    with pytest.raises(YoloDependencyError, match="Install ultralytics"):
        detector.detect(object(), 0)


def test_yolo_rejects_model_without_required_ppe_classes(tmp_path: Path) -> None:
    model = FakeModel({0: "person"})
    detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person", "helmet", "vest"),
        model_factory=lambda _: model,
    )

    with pytest.raises(UnsupportedModelClassesError, match="PPE-trained weights"):
        detector.detect(object(), 0)
    assert model.predict_calls == []


def test_yolo_rejects_prompts_for_a_closed_vocabulary_model(tmp_path: Path) -> None:
    model = FakeModel({0: "person"}, supports_prompts=False)
    detector = YoloDetector(
        _weight_file(tmp_path), prompts=("person", "hard hat"), model_factory=lambda _: model
    )

    with pytest.raises(UnsupportedModelClassesError, match="YOLO-World"):
        detector.detect(object(), 0)


def test_detector_factory_requires_an_enabled_explicit_profile() -> None:
    detector = detector_from_config(
        {"detection": {"active_detector": "mock", "mock": {"enabled": True}}}
    )
    assert detector.name == "mock-detector"

    with pytest.raises(ValueError, match="disabled"):
        detector_from_config(
            {
                "detection": {
                    "active_detector": "yolo_custom",
                    "yolo_custom": {"type": "yolo", "enabled": False},
                }
            }
        )


def test_yolo_detailed_overrides_allowlist_clipping_and_rejection_reasons(
    tmp_path: Path,
) -> None:
    model = FakeModel(
        {0: "person", 1: "truck", 2: "dog"},
        FakeBoxes(
            [
                [-10.2, 5.4, 80.2, 110.8],
                [10, 10, 40, 40],
                [20, 20, 30, 30],
                [50, 10, 90, 90],
                [250, 10, 300, 40],
            ],
            [0.75, 0.9, 0.95, 0.55, 0.8],
            [0, 1, 2, 0, 0],
        ),
    )
    detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person",),
        model_factory=lambda _: model,
    )
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    result = detector.detect_detailed(
        frame,
        4,
        confidence_threshold=0.6,
        image_size=(800, 600),
        output_classes=("person",),
        collect_confidence_rejections=True,
    )

    assert [item.bbox for item in result.accepted] == [[0, 5, 81, 100]]
    assert result.accepted[0].metadata["bbox_clipped"] is True
    assert {item.reason for item in result.rejected} == {
        "output_not_allowed",
        "unknown_class",
        "confidence_below_threshold",
        "outside_frame_or_empty",
    }
    assert model.predict_calls[0]["conf"] == 0.05
    assert model.predict_calls[0]["imgsz"] == (600, 800)
    assert result.request.confidence_threshold == 0.6
    assert result.request.candidate_confidence_floor == 0.05
    assert result.request.output_classes == frozenset({"person"})


def test_yolo_normal_detailed_path_keeps_model_floor_at_acceptance_threshold(
    tmp_path: Path,
) -> None:
    model = FakeModel({0: "person"})
    detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person",),
        output_classes=("person",),
        model_factory=lambda _: model,
    )

    detector.detect_detailed(object(), 0, confidence_threshold=0.27, image_size=640)

    assert model.predict_calls[0]["conf"] == 0.27
    assert model.predict_calls[0]["imgsz"] == 640


def test_yolo_detailed_seed_compatibility_checks_frame_model_scale_and_threshold(
    tmp_path: Path,
) -> None:
    model = FakeModel({0: "person"})
    detector = YoloDetector(
        _weight_file(tmp_path), required_classes=("person",), model_factory=lambda _: model
    )
    frame = np.zeros((50, 80, 3), dtype=np.uint8)
    seed = detector.detect_detailed(
        frame,
        0,
        confidence_threshold=0.1,
        image_size=640,
        output_classes=("person",),
    )

    compatible = detector.build_request(
        frame,
        0,
        confidence_threshold=0.2,
        image_size=640,
        output_classes=("person",),
    )
    missing_candidates = detector.build_request(
        frame,
        0,
        confidence_threshold=0.05,
        image_size=640,
        output_classes=("person",),
    )
    wrong_scale = detector.build_request(
        frame,
        0,
        confidence_threshold=0.2,
        image_size=960,
        output_classes=("person",),
    )

    assert seed.request.can_seed(compatible)
    assert not seed.request.can_seed(missing_candidates)
    assert not seed.request.can_seed(wrong_scale)


def test_detector_config_validates_and_merges_thresholds_even_when_mock_is_active() -> None:
    with pytest.raises(ValueError, match="helmet.*between 0 and 1"):
        detector_from_config(
            {
                "detection": {
                    "active_detector": "mock",
                    "class_thresholds": {"helmet": 1.5},
                    "mock": {"type": "mock", "enabled": True},
                }
            }
        )

    detector = detector_from_config(
        {
            "detection": {
                "active_detector": "person",
                "class_thresholds": {"person": 0.4, "helmet": 0.3},
                "person": {
                    "type": "yolo",
                    "model_path": "unused.pt",
                    "allow_model_download": True,
                    "class_thresholds": {"person": 0.2},
                },
            }
        }
    )

    assert isinstance(detector, YoloDetector)
    assert detector.class_thresholds == {"person": 0.2, "helmet": 0.3}
