from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from src.detection import DetectionView
from src.detection.factory import detector_from_config
from src.detection.yolo_detector import (
    UnsupportedModelClassesError,
    YoloDependencyError,
    YoloDetector,
    YoloDetectorError,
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


class FakeBatchModel(FakeModel):
    def __init__(
        self,
        names: dict[int, str],
        results_by_call: list[list[FakeResult]],
    ) -> None:
        super().__init__(names)
        self.results_by_call = results_by_call

    def predict(self, **options: Any) -> list[FakeResult]:
        self.predict_calls.append(options)
        call_index = len(self.predict_calls) - 1
        return self.results_by_call[call_index]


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


def test_yolo_resolves_pinned_hugging_face_weights_lazily_and_verifies_checksum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "downloaded-best.pt"
    weights.write_bytes(b"verified PPE model bytes")
    sha256 = hashlib.sha256(weights.read_bytes()).hexdigest()
    model = FakeModel(
        {
            0: "Gloves",
            1: "Goggles",
            2: "Hardhat",
            3: "NO-Gloves",
            4: "NO-Goggles",
            5: "NO-Hardhat",
            6: "NO-Safety Vest",
            7: "Safety Vest",
        }
    )
    download_calls: list[dict[str, Any]] = []
    load_calls: list[str] = []

    def download(**options: Any) -> str:
        download_calls.append(options)
        return str(weights)

    def load_model(path: str) -> FakeModel:
        load_calls.append(path)
        return model

    monkeypatch.setattr("src.detection.yolo_detector._import_hf_hub_download", lambda: download)
    detector = YoloDetector(
        "hf://owner/ppe-model/nested/best.pt",
        model_revision="pinned-revision",
        model_sha256=sha256.upper(),
        allow_model_download=True,
        required_classes=(
            "helmet",
            "vest",
            "gloves",
            "goggles",
            "no_helmet",
            "no_vest",
            "no_gloves",
            "no_goggles",
        ),
        model_factory=load_model,
    )

    assert download_calls == []
    assert load_calls == []
    detector.detect(object(), 0)

    assert download_calls == [
        {
            "repo_id": "owner/ppe-model",
            "filename": "nested/best.pt",
            "revision": "pinned-revision",
        }
    ]
    assert load_calls == [str(weights)]
    compatibility = json.loads(detector.compatibility_key)
    assert compatibility["model_revision"] == "pinned-revision"
    assert compatibility["model_sha256"] == sha256


def test_yolo_refuses_hugging_face_download_when_not_explicitly_allowed() -> None:
    detector = YoloDetector(
        "hf://owner/ppe-model/best.pt",
        allow_model_download=False,
        model_factory=lambda _: FakeModel({0: "person"}),
    )

    with pytest.raises(YoloWeightsError, match="allow_model_download: true"):
        detector.detect(object(), 0)


def test_yolo_stops_before_loading_when_downloaded_checksum_does_not_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    weights = tmp_path / "tampered.pt"
    weights.write_bytes(b"not the pinned model")
    loaded = False

    def load_model(_: str) -> FakeModel:
        nonlocal loaded
        loaded = True
        return FakeModel({0: "person"})

    monkeypatch.setattr(
        "src.detection.yolo_detector._import_hf_hub_download",
        lambda: (lambda **_: str(weights)),
    )
    detector = YoloDetector(
        "hf://owner/ppe-model/best.pt",
        model_sha256="0" * 64,
        allow_model_download=True,
        model_factory=load_model,
    )

    with pytest.raises(YoloWeightsError, match="SHA-256 mismatch"):
        detector.detect(object(), 0)
    assert loaded is False


def test_yolo_validates_hugging_face_reference_checksum_and_absence_items(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="64 hexadecimal"):
        YoloDetector(_weight_file(tmp_path), model_sha256="not-a-sha")

    malformed = YoloDetector(
        "hf://owner/only-repository",
        allow_model_download=True,
        model_factory=lambda _: FakeModel({0: "person"}),
    )
    with pytest.raises(YoloWeightsError, match="hf://owner/repo/file"):
        malformed.detect(object(), 0)

    detector = YoloDetector(
        _weight_file(tmp_path),
        absence_inference_items=("hard hat", "safety vest"),
        model_factory=lambda _: FakeModel({0: "person"}),
    )
    assert detector.absence_inference_items == frozenset({"helmet", "vest"})
    assert json.loads(detector.compatibility_key)["absence_inference_items"] == [
        "helmet",
        "vest",
    ]

    with pytest.raises(ValueError, match="only positive PPE classes"):
        YoloDetector(_weight_file(tmp_path), absence_inference_items=("person",))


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


def test_yolo_batch_detailed_chunks_deterministically_and_preserves_view_requests(
    tmp_path: Path,
) -> None:
    names = {0: "person"}
    confidences = (0.9, 0.25, 0.8, 0.7, 0.6)
    per_view_results = [
        FakeResult(names, FakeBoxes([[index, 1, index + 10, 20]], [confidence], [0]))
        for index, confidence in enumerate(confidences)
    ]
    model = FakeBatchModel(
        names,
        [per_view_results[0:2], per_view_results[2:4], per_view_results[4:5]],
    )
    loads: list[str] = []

    def load_model(path: str) -> FakeBatchModel:
        loads.append(path)
        return model

    detector = YoloDetector(
        _weight_file(tmp_path),
        confidence_threshold=0.4,
        class_thresholds={"person": 0.3},
        required_classes=("person",),
        output_classes=("person",),
        device="cpu",
        model_factory=load_model,
    )
    images = [np.zeros((40 + index, 60 + index, 3), dtype=np.uint8) for index in range(5)]
    views = tuple(
        DetectionView(
            image=image,
            frame_index=100 + index,
            source_kind="worker_crop",
            source_id=f"worker-{index}",
        )
        for index, image in enumerate(images)
    )

    results = detector.detect_batch_detailed(
        views,
        image_size=(800, 600),
        batch_size=2,
        collect_confidence_rejections=True,
    )

    assert loads == [str(tmp_path / "ppe.pt")]
    assert len(results) == 5
    assert [result.request.frame_index for result in results] == [100, 101, 102, 103, 104]
    assert [result.request.source_id for result in results] == [
        "worker-0",
        "worker-1",
        "worker-2",
        "worker-3",
        "worker-4",
    ]
    assert [result.request.frame_size for result in results] == [
        (60, 40),
        (61, 41),
        (62, 42),
        (63, 43),
        (64, 44),
    ]
    assert [result.request.frame_token for result in results] == [id(image) for image in images]
    assert [len(result.accepted) for result in results] == [1, 0, 1, 1, 1]
    assert results[1].rejected[0].reason == "confidence_below_threshold"
    assert [call["batch"] for call in model.predict_calls] == [2, 2, 1]
    assert [len(call["source"]) for call in model.predict_calls] == [2, 2, 1]
    assert model.predict_calls[0]["source"][0] is images[0]
    assert model.predict_calls[1]["source"][0] is images[2]
    assert model.predict_calls[2]["source"][0] is images[4]
    assert all(call["conf"] == 0.05 for call in model.predict_calls)
    assert all(call["imgsz"] == (600, 800) for call in model.predict_calls)
    assert all(call["device"] == "cpu" for call in model.predict_calls)


def test_yolo_batch_detailed_validates_result_count_and_wraps_inference_failures(
    tmp_path: Path,
) -> None:
    names = {0: "person"}
    short_model = FakeBatchModel(
        names,
        [[FakeResult(names, FakeBoxes([[0, 0, 10, 20]], [0.9], [0]))]],
    )
    views = (
        DetectionView(object(), 3, source_kind="crop", source_id="a"),
        DetectionView(object(), 4, source_kind="crop", source_id="b"),
    )
    short_detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person",),
        model_factory=lambda _: short_model,
    )

    with pytest.raises(
        YoloDetectorError,
        match=r"returned 1 results for 2 views.*frames 3, 4.*one result per view",
    ):
        short_detector.detect_batch_detailed(views, batch_size=2)

    class FailingModel(FakeModel):
        def predict(self, **options: Any) -> list[FakeResult]:
            self.predict_calls.append(options)
            raise RuntimeError("simulated out of memory")

    failing_model = FailingModel(names)
    failing_detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person",),
        model_factory=lambda _: failing_model,
    )
    with pytest.raises(
        YoloDetectorError,
        match=r"batch inference failed.*frames 3, 4.*batch size fits available memory",
    ):
        failing_detector.detect_batch_detailed(views, batch_size=2)


def test_yolo_batch_detailed_empty_input_is_lazy_and_validates_batch_size(
    tmp_path: Path,
) -> None:
    loaded = False

    def load_model(_: str) -> FakeModel:
        nonlocal loaded
        loaded = True
        return FakeModel({0: "person"})

    detector = YoloDetector(_weight_file(tmp_path), model_factory=load_model)

    assert detector.detect_batch_detailed(()) == ()
    assert loaded is False
    with pytest.raises(ValueError, match="batch_size must be a positive integer"):
        detector.detect_batch_detailed((), batch_size=0)
    assert loaded is False


def test_per_call_output_classes_can_only_narrow_configured_allowlist(tmp_path: Path) -> None:
    model = FakeModel(
        {0: "person", 1: "hard hat"},
        FakeBoxes([[0, 0, 20, 40], [2, 2, 10, 12]], [0.9, 0.8], [0, 1]),
    )
    detector = YoloDetector(
        _weight_file(tmp_path),
        required_classes=("person", "helmet"),
        output_classes=("helmet",),
        model_factory=lambda _: model,
    )

    result = detector.detect_detailed(
        np.zeros((50, 50, 3), dtype=np.uint8),
        0,
        output_classes=("person", "helmet"),
    )

    assert result.request.output_classes == frozenset({"helmet"})
    assert [item.class_name for item in result.accepted] == ["helmet"]
    assert [item.class_name for item in result.rejected] == ["person"]
    assert result.rejected[0].reason == "output_not_allowed"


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


def test_checked_in_ppe_specialist_is_pinned_and_limited_to_supported_classes() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "detection.yaml"
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    section = document["detection"]
    assert section["ppe_detector_profile"] == "ppe_specialist"
    assert "confidence_threshold" not in section["ppe_pipeline"]
    section["active_detector"] = section["ppe_detector_profile"]

    detector = detector_from_config(document)

    supported = frozenset(
        {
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
        }
    )
    assert isinstance(detector, YoloDetector)
    assert detector.model_path == "hf://killuminati1/construction-ppe-yolov8/best.pt"
    assert detector.model_revision == "06ce70134a78f31881e2f9a223719d60a0a9a6a9"
    assert (
        detector.model_sha256 == "31ef3ca04a17cf545f3fcfc64c4af8993a41d52ccc460e82aff01d5354603533"
    )
    assert detector.required_classes == supported
    assert detector.output_classes == supported
    assert detector.absence_inference_items == frozenset()
    assert detector.class_thresholds["vest"] == 0.45
    assert detector.class_thresholds["gloves"] == 0.65
    assert detector.class_thresholds["no_vest"] == 0.65
    assert all(
        detector.class_thresholds[item] == 0.35
        for item in supported - {"vest", "gloves", "no_vest"}
    )


def test_checked_in_local_ppe_promotion_profile_is_disabled_and_exact() -> None:
    config_path = Path(__file__).parents[1] / "configs" / "detection.yaml"
    document = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    section = document["detection"]
    profile = section["ppe_local_finetuned"]

    assert profile["enabled"] is False
    assert profile["allow_model_download"] is False
    assert profile["model_path"] == "models/ppe_detector.pt"
    assert profile["model_sha256"] is None
    assert profile["require_model_sha256"] is True

    profile["enabled"] = True
    section["active_detector"] = "ppe_local_finetuned"
    with pytest.raises(ValueError, match="requires model_sha256"):
        detector_from_config(document)

    profile["model_sha256"] = "a" * 64
    detector = detector_from_config(document)
    expected = frozenset(
        {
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
        }
    )

    assert isinstance(detector, YoloDetector)
    assert detector.required_classes == expected
    assert detector.output_classes == expected
    assert detector.absence_inference_items == frozenset()
    assert set(detector.class_thresholds) >= expected
