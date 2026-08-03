from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from src.detection.base import Detection, Detector
from src.detection.geometry import clip_bbox, frame_size_from_image
from src.detection.results import (
    DetailedDetectionResult,
    DetectionRequest,
    DetectionView,
    ImageSize,
    RejectedDetection,
)

CANONICAL_CLASSES = frozenset(
    {
        "person",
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
        "vehicle",
        "forklift",
    }
)
PPE_CLASSES = frozenset({"helmet", "vest", "gloves", "boots", "goggles"})
_HF_MODEL_PREFIX = "hf://"
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class YoloDetectorError(RuntimeError):
    """Base error for actionable YOLO adapter failures."""


class YoloDependencyError(YoloDetectorError):
    """Raised when Ultralytics is unavailable."""


class YoloWeightsError(YoloDetectorError):
    """Raised when configured weights cannot be found or loaded."""


class UnsupportedModelClassesError(YoloDetectorError):
    """Raised when a model does not expose the classes required by the pipeline."""


_DEFAULT_CLASS_ALIASES: dict[str, str] = {
    # People
    "person": "person",
    "people": "person",
    "pedestrian": "person",
    "worker": "person",
    "human": "person",
    # Head protection
    "helmet": "helmet",
    "hard hat": "helmet",
    "hardhat": "helmet",
    "safety helmet": "helmet",
    "protective helmet": "helmet",
    "no helmet": "no_helmet",
    "without helmet": "no_helmet",
    "missing helmet": "no_helmet",
    "no hard hat": "no_helmet",
    "no hardhat": "no_helmet",
    # Torso protection
    "vest": "vest",
    "safety vest": "vest",
    "reflective vest": "vest",
    "hi vis vest": "vest",
    "high visibility vest": "vest",
    "no vest": "no_vest",
    "no safety vest": "no_vest",
    "without vest": "no_vest",
    "missing vest": "no_vest",
    # Hand protection
    "glove": "gloves",
    "gloves": "gloves",
    "safety glove": "gloves",
    "safety gloves": "gloves",
    "protective glove": "gloves",
    "protective gloves": "gloves",
    "hand gloves": "gloves",
    "no gloves": "no_gloves",
    "no safety gloves": "no_gloves",
    "without gloves": "no_gloves",
    "missing gloves": "no_gloves",
    # Foot protection
    "boot": "boots",
    "boots": "boots",
    "safety boot": "boots",
    "safety boots": "boots",
    "protective boots": "boots",
    "work boots": "boots",
    "safety shoe": "boots",
    "safety shoes": "boots",
    "no boots": "no_boots",
    "no safety boots": "no_boots",
    "without boots": "no_boots",
    "missing boots": "no_boots",
    "no safety shoes": "no_boots",
    # Eye protection
    "goggle": "goggles",
    "goggles": "goggles",
    "safety goggle": "goggles",
    "safety goggles": "goggles",
    "safety glasses": "goggles",
    "protective eyewear": "goggles",
    "eye protection": "goggles",
    "no goggles": "no_goggles",
    "no safety goggles": "no_goggles",
    "no goggle": "no_goggles",
    "without goggles": "no_goggles",
    "missing goggles": "no_goggles",
    "no safety glasses": "no_goggles",
    # Industrial and road vehicles
    "vehicle": "vehicle",
    "car": "vehicle",
    "truck": "vehicle",
    "van": "vehicle",
    "bus": "vehicle",
    "motorcycle": "vehicle",
    "motorbike": "vehicle",
    "forklift": "forklift",
    "fork lift": "forklift",
    "lift truck": "forklift",
}


class YoloDetector(Detector):
    """Lazy Ultralytics adapter for closed- and open-vocabulary YOLO models.

    Model construction is deferred until :meth:`detect`, so importing the application
    remains cheap and mock mode does not require Ultralytics. Only canonical classes used
    by the pipeline are returned; the original model label is retained in metadata.
    """

    name = "yolo-detector"

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        confidence_threshold: float = 0.5,
        class_thresholds: Mapping[str, float] | None = None,
        class_aliases: Mapping[str, str] | None = None,
        required_classes: Iterable[str] = ("person",),
        prompts: Sequence[str] | None = None,
        classes: Sequence[str] | None = None,
        device: str | int | None = None,
        allow_model_download: bool = False,
        model_revision: str | None = None,
        model_sha256: str | None = None,
        image_size: ImageSize = None,
        output_classes: Iterable[str] | None = None,
        absence_inference_items: Iterable[str] = (),
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.model_path = str(model_path).strip() if model_path is not None else ""
        if not self.model_path:
            raise YoloWeightsError(
                "No YOLO weights were configured. Set detection.<profile>.model_path to "
                "an existing .pt file, or enable downloads for an Ultralytics model name."
            )

        self.confidence_threshold = _validate_threshold(
            confidence_threshold, "confidence_threshold"
        )
        self.class_aliases = _build_aliases(class_aliases)
        self.class_thresholds = _canonical_thresholds(class_thresholds, self.class_aliases)
        self.required_classes = frozenset(
            _canonical_required_class(item, self.class_aliases) for item in required_classes
        )

        if prompts is not None and classes is not None and tuple(prompts) != tuple(classes):
            raise ValueError(
                "Configure only one of 'prompts' or 'classes', not conflicting values."
            )
        selected_prompts = prompts if prompts is not None else classes
        self.prompts = tuple(
            str(item).strip() for item in selected_prompts or () if str(item).strip()
        )
        self.device = device
        self.allow_model_download = allow_model_download
        self.model_revision = _optional_string(model_revision)
        self.model_sha256 = _validate_sha256(model_sha256)
        self.image_size = _validate_image_size(image_size)
        self.output_classes = (
            frozenset(
                _canonical_required_class(item, self.class_aliases) for item in output_classes
            )
            if output_classes is not None
            else None
        )
        self.absence_inference_items = frozenset(
            _canonical_required_class(item, self.class_aliases) for item in absence_inference_items
        )
        invalid_absence_items = sorted(self.absence_inference_items - PPE_CLASSES)
        if invalid_absence_items:
            raise ValueError(
                "absence_inference_items may contain only positive PPE classes: "
                f"{', '.join(sorted(PPE_CLASSES))}. Invalid values: "
                f"{', '.join(invalid_absence_items)}."
            )
        self._model_factory = model_factory
        self._model: Any | None = None
        self._validated_model_classes = False

    def detect(self, frame: Any, frame_index: int) -> list[Detection]:
        return list(self.detect_detailed(frame, frame_index).accepted)

    @property
    def compatibility_key(self) -> str:
        payload = {
            "adapter": type(self).__qualname__,
            "model_path": self.model_path,
            "model_revision": self.model_revision,
            "model_sha256": self.model_sha256,
            "prompts": self.prompts,
            "device": self.device,
            "aliases": sorted(self.class_aliases.items()),
            "absence_inference_items": sorted(self.absence_inference_items),
        }
        return json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))

    def build_request(
        self,
        frame: Any,
        frame_index: int,
        *,
        confidence_threshold: float | None = None,
        image_size: ImageSize = None,
        output_classes: Iterable[str] | None = None,
        source_kind: str = "full_frame",
        source_id: str = "full_frame",
        collect_confidence_rejections: bool = False,
    ) -> DetectionRequest:
        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else _validate_threshold(confidence_threshold, "confidence_threshold override")
        )
        effective_image_size = (
            self.image_size if image_size is None else _validate_image_size(image_size)
        )
        effective_output = self._effective_output_classes(output_classes)
        candidate_floor = min(0.05, threshold) if collect_confidence_rejections else threshold
        return DetectionRequest(
            frame_index=frame_index,
            frame_size=frame_size_from_image(frame),
            frame_token=id(frame),
            detector_key=self.compatibility_key,
            confidence_threshold=threshold,
            candidate_confidence_floor=candidate_floor,
            image_size=effective_image_size,
            output_classes=effective_output,
            source_kind=source_kind,
            source_id=source_id,
        )

    def detect_detailed(
        self,
        frame: Any,
        frame_index: int,
        *,
        confidence_threshold: float | None = None,
        image_size: ImageSize = None,
        output_classes: Iterable[str] | None = None,
        source_kind: str = "full_frame",
        source_id: str = "full_frame",
        collect_confidence_rejections: bool = False,
    ) -> DetailedDetectionResult:
        request = self.build_request(
            frame,
            frame_index,
            confidence_threshold=confidence_threshold,
            image_size=image_size,
            output_classes=output_classes,
            source_kind=source_kind,
            source_id=source_id,
            collect_confidence_rejections=collect_confidence_rejections,
        )
        model = self._ensure_model()
        class_thresholds = (
            {}
            if confidence_threshold is not None
            else {
                class_name: threshold
                for class_name, threshold in self.class_thresholds.items()
                if request.output_classes is None or class_name in request.output_classes
            }
        )
        normal_prediction_threshold = min(
            [request.confidence_threshold, *class_thresholds.values()]
        )
        prediction_threshold = (
            min(request.candidate_confidence_floor, normal_prediction_threshold)
            if collect_confidence_rejections
            else normal_prediction_threshold
        )
        predict_options: dict[str, Any] = {
            "source": frame,
            "conf": prediction_threshold,
            "verbose": False,
        }
        if self.device is not None:
            predict_options["device"] = self.device
        if request.image_size is not None:
            predict_options["imgsz"] = _ultralytics_image_size(request.image_size)

        try:
            results = model.predict(**predict_options)
        except Exception as exc:
            raise YoloDetectorError(
                f"YOLO inference failed for frame {frame_index}: {exc}. Check that the weights "
                "match the installed Ultralytics version and that the selected device is available."
            ) from exc

        detections: list[Detection] = []
        rejected: list[RejectedDetection] = []
        for result in results:
            names = _normalise_names(
                getattr(result, "names", None) or getattr(model, "names", None)
            )
            if not self._validated_model_classes:
                self._validate_model_classes(names)
            accepted_result, rejected_result = self._convert_result(
                result,
                names,
                request,
                class_thresholds=class_thresholds,
            )
            detections.extend(accepted_result)
            rejected.extend(rejected_result)
        return DetailedDetectionResult(
            accepted=tuple(detections),
            rejected=tuple(rejected),
            request=request,
        )

    def detect_batch_detailed(
        self,
        views: Sequence[DetectionView],
        *,
        confidence_threshold: float | None = None,
        image_size: ImageSize = None,
        output_classes: Iterable[str] | None = None,
        batch_size: int | None = None,
        collect_confidence_rejections: bool = False,
    ) -> tuple[DetailedDetectionResult, ...]:
        """Run ordered, deterministically chunked inference for independent image views."""

        selected_views = tuple(views)
        if batch_size is not None and (
            isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1
        ):
            raise ValueError("batch_size must be a positive integer or None.")
        if any(not isinstance(view, DetectionView) for view in selected_views):
            raise TypeError("views must contain only DetectionView instances.")
        if not selected_views:
            return ()

        requested_output = tuple(output_classes) if output_classes is not None else None
        requests = tuple(
            self.build_request(
                view.image,
                view.frame_index,
                confidence_threshold=confidence_threshold,
                image_size=image_size,
                output_classes=requested_output,
                source_kind=view.source_kind,
                source_id=view.source_id,
                collect_confidence_rejections=collect_confidence_rejections,
            )
            for view in selected_views
        )
        model = self._ensure_model()
        class_thresholds = (
            {}
            if confidence_threshold is not None
            else {
                class_name: threshold
                for class_name, threshold in self.class_thresholds.items()
                if requests[0].output_classes is None or class_name in requests[0].output_classes
            }
        )
        normal_prediction_threshold = min(
            [requests[0].confidence_threshold, *class_thresholds.values()]
        )
        prediction_threshold = (
            min(requests[0].candidate_confidence_floor, normal_prediction_threshold)
            if collect_confidence_rejections
            else normal_prediction_threshold
        )
        chunk_size = batch_size or len(selected_views)
        detailed_results: list[DetailedDetectionResult] = []

        for chunk_start in range(0, len(selected_views), chunk_size):
            chunk_end = min(len(selected_views), chunk_start + chunk_size)
            chunk_views = selected_views[chunk_start:chunk_end]
            chunk_requests = requests[chunk_start:chunk_end]
            predict_options: dict[str, Any] = {
                "source": [view.image for view in chunk_views],
                "conf": prediction_threshold,
                "verbose": False,
                "batch": len(chunk_views),
            }
            if self.device is not None:
                predict_options["device"] = self.device
            if requests[0].image_size is not None:
                predict_options["imgsz"] = _ultralytics_image_size(requests[0].image_size)

            frame_indexes = ", ".join(str(view.frame_index) for view in chunk_views)
            try:
                chunk_results = tuple(model.predict(**predict_options))
            except Exception as exc:
                raise YoloDetectorError(
                    f"YOLO batch inference failed for views {chunk_start}-{chunk_end - 1} "
                    f"(frames {frame_indexes}): {exc}. Check that the weights match the "
                    "installed Ultralytics version, the batch size fits available memory, "
                    "and the selected device is available."
                ) from exc
            if len(chunk_results) != len(chunk_views):
                raise YoloDetectorError(
                    f"YOLO batch inference returned {len(chunk_results)} results for "
                    f"{len(chunk_views)} views in chunk {chunk_start}-{chunk_end - 1} "
                    f"(frames {frame_indexes}); expected exactly one result per view."
                )

            for result, request in zip(chunk_results, chunk_requests, strict=True):
                names = _normalise_names(
                    getattr(result, "names", None) or getattr(model, "names", None)
                )
                if not self._validated_model_classes:
                    self._validate_model_classes(names)
                accepted, rejected = self._convert_result(
                    result,
                    names,
                    request,
                    class_thresholds=class_thresholds,
                )
                detailed_results.append(
                    DetailedDetectionResult(
                        accepted=tuple(accepted),
                        rejected=tuple(rejected),
                        request=request,
                    )
                )

        return tuple(detailed_results)

    def _effective_output_classes(
        self, output_classes: Iterable[str] | None
    ) -> frozenset[str] | None:
        if output_classes is None:
            return self.output_classes
        requested = frozenset(
            _canonical_required_class(item, self.class_aliases) for item in output_classes
        )
        if self.output_classes is None:
            return requested
        return self.output_classes.intersection(requested)

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        resolved_model_path = self._resolve_model_path()
        factory = self._model_factory or _import_yolo()
        try:
            model = factory(resolved_model_path)
        except Exception as exc:
            raise YoloWeightsError(
                f"Could not load YOLO weights '{self.model_path}': {exc}. Verify the path/model "
                "name and ensure the weights are compatible with Ultralytics."
            ) from exc

        if self.prompts:
            set_classes = getattr(model, "set_classes", None)
            if not callable(set_classes):
                raise UnsupportedModelClassesError(
                    f"Model '{self.model_path}' does not support open-vocabulary prompts. Use a "
                    "YOLO-World model or remove classes/prompts and provide custom PPE weights."
                )
            try:
                set_classes(list(self.prompts))
            except Exception as exc:
                raise UnsupportedModelClassesError(
                    f"Could not configure open-vocabulary classes on '{self.model_path}': {exc}."
                ) from exc

        self._model = model
        names = _normalise_names(getattr(model, "names", None))
        if names:
            self._validate_model_classes(names)
        return model

    def _resolve_model_path(self) -> str:
        if self.model_path.startswith(_HF_MODEL_PREFIX):
            return self._resolve_hugging_face_model()

        path = Path(self.model_path).expanduser()
        if path.is_file():
            self._verify_model_checksum(path)
            return str(path)
        if not self.allow_model_download:
            raise YoloWeightsError(
                f"YOLO weights were not found at '{path}'. Put the licensed weights at that path, "
                "update model_path, or set allow_model_download: true for an Ultralytics model "
                "name."
            )
        if self.model_sha256 is not None:
            raise YoloWeightsError(
                f"Cannot verify model_sha256 for unresolved Ultralytics model name "
                f"'{self.model_path}'. Use a local file path or an hf://owner/repo/file reference "
                "so the weights can be verified before Ultralytics loads them."
            )
        return self.model_path

    def _resolve_hugging_face_model(self) -> str:
        repo_id, filename = _parse_hugging_face_reference(self.model_path)
        if not self.allow_model_download:
            raise YoloWeightsError(
                f"Hugging Face model reference '{self.model_path}' requires "
                "allow_model_download: true. Enable it only after reviewing the model source and "
                "license, or configure a verified local weights path."
            )

        download = _import_hf_hub_download()
        try:
            downloaded_path = download(
                repo_id=repo_id,
                filename=filename,
                revision=self.model_revision,
            )
        except Exception as exc:
            revision_detail = f" at revision '{self.model_revision}'" if self.model_revision else ""
            raise YoloWeightsError(
                f"Could not download Hugging Face weights '{repo_id}/{filename}'"
                f"{revision_detail}: {exc}. Check the repository, filename, pinned revision, "
                "network access, and any required Hugging Face authentication or license "
                "acceptance."
            ) from exc

        path = Path(downloaded_path).expanduser()
        if not path.is_file():
            raise YoloWeightsError(
                f"Hugging Face reported downloaded weights at '{path}', but the file was not "
                "found. Clear the affected cache entry and retry."
            )
        self._verify_model_checksum(path)
        return str(path)

    def _verify_model_checksum(self, path: Path) -> None:
        if self.model_sha256 is None:
            return
        try:
            digest = hashlib.sha256()
            with path.open("rb") as weights_file:
                for chunk in iter(lambda: weights_file.read(1024 * 1024), b""):
                    digest.update(chunk)
            actual_sha256 = digest.hexdigest()
        except OSError as exc:
            raise YoloWeightsError(
                f"Could not read YOLO weights '{path}' for SHA-256 verification: {exc}."
            ) from exc
        if actual_sha256 != self.model_sha256:
            raise YoloWeightsError(
                f"SHA-256 mismatch for YOLO weights '{path}'. Expected {self.model_sha256}, "
                f"but found {actual_sha256}. Do not load this file; remove the cached copy and "
                "download the pinned revision again."
            )

    def _validate_model_classes(self, names: Mapping[int, str]) -> None:
        supported = {
            canonical
            for raw_name in names.values()
            if (canonical := _canonical_name(raw_name, self.class_aliases)) is not None
        }
        missing = sorted(self.required_classes - supported)
        if missing:
            raw_labels = ", ".join(sorted(set(names.values()))) or "<none>"
            ppe_hint = (
                " This model does not provide the required PPE labels; use PPE-trained weights, "
                "a YOLO-World profile with PPE prompts, or configure matching class_aliases."
                if self.required_classes.intersection(PPE_CLASSES)
                else ""
            )
            raise UnsupportedModelClassesError(
                f"Model '{self.model_path}' is missing required canonical classes: "
                f"{', '.join(missing)}. Model labels: {raw_labels}.{ppe_hint}"
            )
        self._validated_model_classes = True

    def _convert_result(
        self,
        result: Any,
        names: Mapping[int, str],
        request: DetectionRequest,
        *,
        class_thresholds: Mapping[str, float],
    ) -> tuple[list[Detection], list[RejectedDetection]]:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return [], []

        xyxy = _as_list(getattr(boxes, "xyxy", None))
        confidences = _as_list(getattr(boxes, "conf", None))
        class_ids = _as_list(getattr(boxes, "cls", None))
        if not (len(xyxy) == len(confidences) == len(class_ids)):
            raise YoloDetectorError(
                "Ultralytics returned inconsistent box, confidence, and class arrays. "
                "Check the installed Ultralytics version."
            )

        detections: list[Detection] = []
        rejected: list[RejectedDetection] = []
        for raw_bbox, raw_confidence, raw_class_id in zip(
            xyxy, confidences, class_ids, strict=True
        ):
            class_id = int(raw_class_id)
            raw_name = names.get(class_id, str(class_id))
            canonical = _canonical_name(raw_name, self.class_aliases)
            confidence = float(raw_confidence)
            candidate_metadata = {
                "detector": self.name,
                "detector_key": self.compatibility_key,
                "frame_index": request.frame_index,
                "raw_class_id": class_id,
                "raw_class_name": raw_name,
                "source_kind": request.source_kind,
                "source_id": request.source_id,
            }
            if canonical is None:
                rejected.append(
                    RejectedDetection(
                        reason="unknown_class",
                        confidence=confidence,
                        bbox=_candidate_bbox(raw_bbox),
                        detail=f"Model class '{raw_name}' has no canonical alias.",
                        metadata=candidate_metadata,
                    )
                )
                continue
            threshold = class_thresholds.get(canonical, request.confidence_threshold)
            if confidence < threshold:
                rejected.append(
                    RejectedDetection(
                        reason="confidence_below_threshold",
                        class_name=canonical,
                        confidence=confidence,
                        bbox=_candidate_bbox(raw_bbox),
                        detail=f"Confidence {confidence:.4f} is below {threshold:.4f}.",
                        metadata={**candidate_metadata, "threshold": threshold},
                    )
                )
                continue
            if request.output_classes is not None and canonical not in request.output_classes:
                rejected.append(
                    RejectedDetection(
                        reason="output_not_allowed",
                        class_name=canonical,
                        confidence=confidence,
                        bbox=_candidate_bbox(raw_bbox),
                        detail=f"Canonical class '{canonical}' is not in the output allowlist.",
                        metadata=candidate_metadata,
                    )
                )
                continue
            if len(raw_bbox) != 4:
                rejected.append(
                    RejectedDetection(
                        reason="invalid_bbox",
                        class_name=canonical,
                        confidence=confidence,
                        detail="Ultralytics returned a non-xyxy bounding box.",
                        metadata=candidate_metadata,
                    )
                )
                continue
            try:
                original_bbox = tuple(float(coordinate) for coordinate in raw_bbox)
            except (TypeError, ValueError):
                rejected.append(
                    RejectedDetection(
                        reason="invalid_bbox",
                        class_name=canonical,
                        confidence=confidence,
                        detail="Bounding box coordinates are not numeric.",
                        metadata=candidate_metadata,
                    )
                )
                continue
            if request.frame_size is not None:
                clipped = clip_bbox(original_bbox, request.frame_size)
            else:
                clipped = _candidate_bbox(original_bbox)
            if clipped is None:
                rejected.append(
                    RejectedDetection(
                        reason="outside_frame_or_empty",
                        class_name=canonical,
                        confidence=confidence,
                        bbox=_candidate_bbox(original_bbox),
                        detail="Bounding box is empty, non-finite, or outside the image.",
                        metadata=candidate_metadata,
                    )
                )
                continue
            bbox = list(clipped)
            if tuple(int(round(value)) for value in original_bbox) != clipped:
                candidate_metadata["bbox_clipped"] = True
                candidate_metadata["unclipped_bbox"] = list(original_bbox)
            detections.append(
                Detection(
                    class_name=canonical,
                    confidence=confidence,
                    bbox=bbox,
                    metadata=candidate_metadata,
                )
            )
        return detections, rejected


def _import_yolo() -> Callable[[str], Any]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on optional runtime package
        raise YoloDependencyError(
            "Ultralytics is required for YOLO detection. Install the project requirements "
            "or run `pip install ultralytics`, then retry."
        ) from exc
    return YOLO


def _import_hf_hub_download() -> Callable[..., str]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - project requirements include the dependency
        raise YoloDependencyError(
            "huggingface-hub is required for hf:// model references. Install the project "
            "requirements or run `pip install huggingface-hub`, then retry."
        ) from exc
    return hf_hub_download


def _parse_hugging_face_reference(reference: str) -> tuple[str, str]:
    path = reference.removeprefix(_HF_MODEL_PREFIX)
    parts = path.split("/")
    if (
        len(parts) < 3
        or any(not part or part in {".", ".."} for part in parts)
        or any(character in path for character in ("\\", "?", "#"))
    ):
        raise YoloWeightsError(
            f"Invalid Hugging Face model reference '{reference}'. Expected "
            "hf://owner/repo/file, with an optional nested file path and no query or fragment."
        )
    return "/".join(parts[:2]), "/".join(parts[2:])


def _normalise_names(names: Any) -> dict[int, str]:
    if isinstance(names, Mapping):
        return {int(class_id): str(name) for class_id, name in names.items()}
    if isinstance(names, Sequence) and not isinstance(names, str | bytes):
        return {class_id: str(name) for class_id, name in enumerate(names)}
    return {}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return list(tolist())
    return list(value)


def _normalise_label(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def _build_aliases(custom_aliases: Mapping[str, str] | None) -> dict[str, str]:
    aliases = dict(_DEFAULT_CLASS_ALIASES)
    for raw_name, canonical_name in (custom_aliases or {}).items():
        normalised_canonical = _normalise_label(str(canonical_name))
        canonical = _DEFAULT_CLASS_ALIASES.get(normalised_canonical, normalised_canonical)
        if canonical not in CANONICAL_CLASSES:
            raise ValueError(
                f"class_aliases target '{canonical_name}' is not canonical. Expected one of: "
                f"{', '.join(sorted(CANONICAL_CLASSES))}."
            )
        aliases[_normalise_label(str(raw_name))] = canonical
    return aliases


def _canonical_name(raw_name: str, aliases: Mapping[str, str]) -> str | None:
    return aliases.get(_normalise_label(raw_name))


def _canonical_required_class(raw_name: str, aliases: Mapping[str, str]) -> str:
    canonical = _canonical_name(str(raw_name), aliases)
    if canonical is None:
        raise ValueError(
            f"Required class '{raw_name}' is not recognised. Use a canonical class name or add "
            "a class_aliases entry."
        )
    return canonical


def _canonical_thresholds(
    thresholds: Mapping[str, float] | None, aliases: Mapping[str, str]
) -> dict[str, float]:
    canonical_thresholds: dict[str, float] = {}
    for raw_name, raw_threshold in (thresholds or {}).items():
        canonical = _canonical_required_class(str(raw_name), aliases)
        canonical_thresholds[canonical] = _validate_threshold(
            raw_threshold, f"class_thresholds.{raw_name}"
        )
    return canonical_thresholds


def _optional_string(value: str | None) -> str | None:
    if value is None:
        return None
    normalised = str(value).strip()
    return normalised or None


def _validate_sha256(value: str | None) -> str | None:
    normalised = _optional_string(value)
    if normalised is None:
        return None
    normalised = normalised.casefold()
    if not _SHA256_PATTERN.fullmatch(normalised):
        raise ValueError("model_sha256 must be exactly 64 hexadecimal characters.")
    return normalised


def _validate_threshold(value: float, name: str) -> float:
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}.")
    return threshold


def _validate_image_size(value: ImageSize) -> ImageSize:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("image_size must be an integer or a (width, height) pair.")
    if isinstance(value, int):
        dimensions = (value, value)
        result: ImageSize = value
    elif isinstance(value, Sequence) and not isinstance(value, str | bytes) and len(value) == 2:
        dimensions = (int(value[0]), int(value[1]))
        result = dimensions
    else:
        raise ValueError("image_size must be an integer or a (width, height) pair.")
    if any(dimension < 320 or dimension > 4096 for dimension in dimensions):
        raise ValueError("image_size dimensions must be between 320 and 4096 pixels.")
    return result


def _ultralytics_image_size(value: int | tuple[int, int]) -> int | tuple[int, int]:
    if isinstance(value, int):
        return value
    width, height = value
    return (height, width)


def _candidate_bbox(value: Any) -> tuple[int, int, int, int] | None:
    try:
        if len(value) != 4:
            return None
        coordinates = tuple(float(item) for item in value)
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(item) for item in coordinates):
        return None
    return tuple(int(round(item)) for item in coordinates)  # type: ignore[return-value]
