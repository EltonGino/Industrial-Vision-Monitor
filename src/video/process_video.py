from __future__ import annotations

import argparse
import copy
import math
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.analytics.metrics import summarize_metrics
from src.detection import (
    Detection,
    Detector,
    PersonConfigOverrides,
    PersonDetectionPipeline,
    PersonPipelineResult,
    RejectedDetection,
    detector_from_config,
    person_pipeline_from_config,
)
from src.diagnostics import DetectionDiagnosticsCollector, DiagnosticsOptions
from src.events.exporter import model_dump, write_events, write_json
from src.events.schemas import Event, EventSeverity
from src.ppe.association import PPEAssociator
from src.ppe.profile import PPEStatus
from src.ppe.smoothing import TemporalSmoother
from src.rules.engine import RuleEngine
from src.rules.proximity import VEHICLE_CLASSES, ProximityRuleEvaluator
from src.rules.zones import ZoneRuleEvaluator
from src.tracking import tracker_from_config
from src.tracking.base import Tracker
from src.tracking.lifecycle import TrackLifecycleManager
from src.utils.config import (
    load_ppe_rules_config,
    load_yaml,
    load_zones_config,
)
from src.utils.paths import ensure_required_directories, project_path
from src.video.annotator import annotate_frame
from src.video.synthetic_scene import render_synthetic_frame
from src.video.writer import create_video_writer

try:
    import cv2
    import numpy as np
except ImportError:  # pragma: no cover - setup verification prevents this in normal use
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]


ProgressCallback = Callable[[int, int | None], None]


def process_video(
    *,
    input_path: Path,
    output_path: Path,
    events_path: Path,
    workers_path: Path,
    metrics_path: Path,
    max_frames: int | None = None,
    video_id: str | None = None,
    screenshots_dir: Path | None = None,
    detector_name: str | None = None,
    tracker_name: str | None = None,
    synthetic: bool = False,
    input_metadata_path: Path | None = None,
    log_path: Path | None = None,
    detection_diagnostics_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    person_preset: str | None = None,
    person_confidence: float | None = None,
    person_image_size: int | None = None,
    enable_tiled_person_detection: bool | None = None,
    tile_size: int | None = None,
    tile_overlap: float | None = None,
    enable_detection_diagnostics: bool = False,
    diagnostic_frame: int | list[int] | tuple[int, ...] | None = None,
    diagnostic_every_n: int | None = None,
    diagnostics_max_records: int = 100,
) -> dict[str, object]:
    """Process one video into isolated, structured safety-analysis artifacts.

    Synthetic mode is explicit. Missing or unreadable real inputs always fail rather than
    producing plausible-looking fallback results.
    """

    if max_frames is not None and max_frames < 1:
        raise ValueError("max_frames must be at least 1 when provided")
    _validate_person_cli_options(
        person_confidence=person_confidence,
        person_image_size=person_image_size,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        diagnostic_frame=diagnostic_frame,
        diagnostic_every_n=diagnostic_every_n,
        diagnostics_max_records=diagnostics_max_records,
    )
    ensure_required_directories()
    input_path = Path(input_path)
    output_path = Path(output_path)
    events_path = Path(events_path)
    workers_path = Path(workers_path)
    metrics_path = Path(metrics_path)
    screenshots_dir = Path(screenshots_dir) if screenshots_dir is not None else None
    detection_diagnostics_path = (
        Path(detection_diagnostics_path) if detection_diagnostics_path is not None else None
    )
    if enable_detection_diagnostics and detection_diagnostics_path is None:
        detection_diagnostics_path = metrics_path.with_name("detection_diagnostics.json")

    frame_source = _FrameSource(input_path, max_frames=max_frames, synthetic=synthetic)
    detection_document = load_yaml(project_path("configs", "detection.yaml"))
    detector = _build_detector(detector_name, document=detection_document)
    person_pipeline = _build_person_pipeline(
        detection_document,
        detector=detector,
        preset=person_preset,
        person_confidence=person_confidence,
        person_image_size=person_image_size,
        enable_tiled=enable_tiled_person_detection,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
    )
    tracker = _build_tracker(
        tracker_name,
        source_fps=frame_source.fps,
        person_confidence_threshold=person_pipeline.config.confidence_threshold,
        document=detection_document,
    )
    track_lifecycle = _build_track_lifecycle(detection_document)
    rules_config = load_ppe_rules_config()
    associator = PPEAssociator(
        required_items=tuple(rules_config.required_items),
        min_person_height_px=rules_config.min_person_height_px,
        overlap_threshold=rules_config.association_overlap,
        detection_confidence=rules_config.detection_confidence,
    )
    smoother = TemporalSmoother(
        min_frames_visible=rules_config.min_frames_visible,
        missing_frames_threshold=rules_config.missing_frames_threshold,
        alert_cooldown_frames=rules_config.alert_cooldown_frames,
    )
    rule_engine = _build_rule_engine()

    resolved_video_id = video_id or input_path.stem or "sample"
    diagnostic_frames = _normalise_diagnostic_frames(diagnostic_frame)
    diagnostics = DetectionDiagnosticsCollector(
        video_id=resolved_video_id,
        options=DiagnosticsOptions(
            enabled=enable_detection_diagnostics,
            selected_frames=frozenset(diagnostic_frames),
            every_n_frames=diagnostic_every_n,
            max_records=diagnostics_max_records,
        ),
        tiled_inference_enabled=person_pipeline.config.tiling.enabled,
        effective_config=person_pipeline.config.as_dict(),
        confidence_rejections_available=enable_detection_diagnostics,
    )
    if detection_diagnostics_path is not None and not enable_detection_diagnostics:
        detection_diagnostics_path.unlink(missing_ok=True)
    writer = create_video_writer(
        output_path,
        frame_source.fps,
        frame_source.width,
        frame_source.height,
    )
    if writer is None:
        frame_source.release()
        raise RuntimeError(
            f"Could not create annotated video writer at {output_path}. "
            "Verify OpenCV codec support and that the output directory is writable."
        )
    if screenshots_dir is not None:
        screenshots_dir.mkdir(parents=True, exist_ok=True)

    _write_input_metadata(
        input_metadata_path,
        video_id=resolved_video_id,
        input_path=input_path,
        frame_source=frame_source,
        detector=detector,
        person_pipeline=person_pipeline,
        tracker=tracker,
        max_frames=max_frames,
        synthetic=synthetic,
        diagnostics=diagnostics.options,
    )

    events: list[Event] = []
    seen_workers: set[int] = set()
    seen_ppe: set[tuple[int, str]] = set()
    seen_vehicle_classes: set[str] = set()
    event_counter = 1
    started_at = time.perf_counter()
    detection_seconds = 0.0
    frame_count = 0
    last_frame_index = 0
    peak_confirmed_tracks = 0

    try:
        for frame_index, frame in frame_source.frames():
            last_frame_index = frame_index
            detection_started = time.perf_counter()
            person_result = person_pipeline.detect_detailed(
                frame,
                frame_index,
                collect_confidence_rejections=enable_detection_diagnostics,
            )
            if _person_result_contains_complete_object_output(
                detector, person_pipeline, person_result
            ):
                detections = list(person_result.detections)
            else:
                object_detections = _detect_objects(detector, frame, frame_index)
                detections = [
                    *person_result.person_detections,
                    *(item for item in object_detections if item.class_name != "person"),
                ]
            detection_seconds += time.perf_counter() - detection_started
            tracker_detections = list(person_result.person_detections)
            backend_tracks = tracker.update(tracker_detections, frame_index)
            lifecycle = track_lifecycle.update(backend_tracks, frame_index)
            tracks = list(lifecycle.confirmed)
            peak_confirmed_tracks = max(peak_confirmed_tracks, len(tracks))
            annotation_tracks = (
                list(lifecycle.all_visible) if enable_detection_diagnostics else tracks
            )

            accepted_before_fusion = tuple(
                detection
                for pass_result in person_result.pass_results
                for detection in pass_result.accepted
            )
            rejected_people = _rejection_detections(person_result.rejected)
            confidence_rejected = _rejection_detections(
                person_result.rejected,
                reasons={"confidence_below_threshold"},
            )
            tile_boundary_rejected = _rejection_detections(
                person_result.rejected,
                reasons={"tile_internal_boundary"},
            )
            fusion_removed = _rejection_detections(person_result.fusion_removed)
            diagnostics.observe(
                frame_index=frame_index,
                raw_detections=(*accepted_before_fusion, *rejected_people),
                accepted_before_fusion=accepted_before_fusion,
                rejected_by_confidence=confidence_rejected,
                rejected_by_internal_tile_boundary=tile_boundary_rejected,
                removed_by_fusion=fusion_removed,
                tracker_detections=tracker_detections,
                tentative_tracks=lifecycle.tentative,
                confirmed_tracks=lifecycle.confirmed,
                expired_tracks=lifecycle.expired,
                tentative_tracks_created=lifecycle.newly_created,
                confirmed_tracks_created=lifecycle.newly_confirmed,
                timings=_person_timing_groups(person_result),
            )
            all_associations = associator.associate_all(
                tracks,
                detections,
                frame_size=(frame_source.width, frame_source.height),
            )
            profile_by_track = {}
            screenshot_events: list[Event] = []

            for track in tracks:
                if track.track_id not in seen_workers:
                    seen_workers.add(track.track_id)
                    events.append(
                        _event(
                            counter=event_counter,
                            video_id=resolved_video_id,
                            frame=frame_index,
                            fps=frame_source.fps,
                            event_type="worker_detected",
                            severity=EventSeverity.INFO,
                            track_id=track.track_id,
                            confidence=track.confidence,
                            person_bbox=track.bbox,
                            metadata={"rule_name": "person_detection"},
                        )
                    )
                    event_counter += 1

                associations = all_associations.get(track.track_id, {})
                profile, alerts = smoother.update(track, associations, frame_index)
                profile_by_track[track.track_id] = profile

                for item, association in associations.items():
                    if association.matched_detection is None or association.evidence != "positive":
                        continue
                    key = (track.track_id, item)
                    if key in seen_ppe:
                        continue
                    seen_ppe.add(key)
                    events.append(
                        _event(
                            counter=event_counter,
                            video_id=resolved_video_id,
                            frame=frame_index,
                            fps=frame_source.fps,
                            event_type="ppe_detected",
                            severity=EventSeverity.INFO,
                            track_id=track.track_id,
                            confidence=association.state.confidence,
                            person_bbox=track.bbox,
                            ppe_item=item,
                            ppe_status=PPEStatus.PRESENT,
                            metadata={
                                "rule_name": "ppe_region_association",
                                "overlap_score": round(association.overlap_score, 4),
                            },
                        )
                    )
                    event_counter += 1

                for alert in alerts:
                    item = alert.event_type.replace("missing_", "")
                    event = _event(
                        counter=event_counter,
                        video_id=resolved_video_id,
                        frame=frame_index,
                        fps=frame_source.fps,
                        event_type=alert.event_type,
                        severity=EventSeverity(alert.severity),
                        track_id=track.track_id,
                        confidence=profile.ppe_profile[item].confidence,
                        person_bbox=track.bbox,
                        ppe_item=item,
                        ppe_status=PPEStatus.MISSING,
                        metadata={
                            "missing_frames": frame_index - alert.start_frame + 1,
                            "rule_name": f"ppe_{alert.event_type}_temporal",
                            "evidence": associations[item].evidence,
                        },
                    )
                    events.append(event)
                    screenshot_events.append(event)
                    event_counter += 1

            for detection in detections:
                if (
                    detection.class_name in VEHICLE_CLASSES
                    and detection.class_name not in seen_vehicle_classes
                ):
                    seen_vehicle_classes.add(detection.class_name)
                    events.append(
                        _event(
                            counter=event_counter,
                            video_id=resolved_video_id,
                            frame=frame_index,
                            fps=frame_source.fps,
                            event_type="vehicle_detected",
                            severity=EventSeverity.INFO,
                            confidence=detection.confidence,
                            metadata={
                                "vehicle_class": detection.class_name,
                                "vehicle_bbox": list(detection.bbox),
                            },
                        )
                    )
                    event_counter += 1

            for rule_result in rule_engine.evaluate(tracks, detections, frame_index):
                rule_event = _event(
                    counter=event_counter,
                    video_id=resolved_video_id,
                    frame=frame_index,
                    fps=frame_source.fps,
                    event_type=str(rule_result["event_type"]),
                    severity=EventSeverity(str(rule_result["severity"])),
                    track_id=_optional_int(rule_result.get("track_id")),
                    confidence=float(rule_result.get("confidence", 0.0)),
                    person_bbox=_optional_bbox(rule_result.get("person_bbox")),
                    metadata=_metadata_dict(rule_result.get("metadata")),
                )
                events.append(rule_event)
                screenshot_events.append(rule_event)
                event_counter += 1

            elapsed = max(time.perf_counter() - started_at, 1e-9)
            annotated = annotate_frame(
                frame,
                frame_index=frame_index,
                tracks=annotation_tracks,
                profiles=profile_by_track,
                detections=detections,
                zones=rule_engine.zone_evaluator.zones,
                processing_fps=(frame_count + 1) / elapsed,
                diagnostics_enabled=enable_detection_diagnostics,
                small_person_height_px=rules_config.min_person_height_px,
            )
            writer.write(annotated)
            if screenshots_dir is not None:
                _write_event_screenshots(annotated, screenshot_events, screenshots_dir)

            frame_count += 1
            if progress_callback is not None:
                progress_callback(frame_count, frame_source.processing_total)
    finally:
        frame_source.release()
        writer.release()

    if frame_count == 0:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"Video input contained no readable frames: {input_path}")

    workers = smoother.profiles()
    events.append(
        _event(
            counter=event_counter,
            video_id=resolved_video_id,
            frame=last_frame_index,
            fps=frame_source.fps,
            event_type="processing_completed",
            severity=EventSeverity.INFO,
            metadata={"frame_count": frame_count},
        )
    )

    elapsed = time.perf_counter() - started_at
    person_detection_summary = diagnostics.summary()
    metrics = summarize_metrics(
        video_id=resolved_video_id,
        input_path=str(input_path),
        annotated_video_path=str(output_path) if output_path.exists() else None,
        total_frames=frame_source.total_frames,
        frame_count=frame_count,
        source_fps=frame_source.fps,
        elapsed_seconds=elapsed,
        detection_seconds=detection_seconds,
        detector=detector.name,
        tracker=tracker.name,
        workers=workers,
        events=events,
        peak_confirmed_tracks=peak_confirmed_tracks,
        person_detection=person_detection_summary,
        notes=_processing_notes(
            detector=detector,
            person_result=person_result,
            diagnostics_enabled=enable_detection_diagnostics,
        ),
    )

    write_events(events_path, events)
    write_json(
        workers_path,
        {"video_id": resolved_video_id, "workers": [model_dump(worker) for worker in workers]},
    )
    write_json(metrics_path, model_dump(metrics))
    if enable_detection_diagnostics and detection_diagnostics_path is not None:
        write_json(detection_diagnostics_path, diagnostics.artifact())
    _write_processing_log(
        log_path,
        video_id=resolved_video_id,
        detector=detector.name,
        tracker=tracker.name,
        frames=frame_count,
        workers=len(workers),
        events=len(events),
        elapsed=elapsed,
    )

    return {
        "video_id": resolved_video_id,
        "events_path": str(events_path),
        "workers_path": str(workers_path),
        "metrics_path": str(metrics_path),
        "annotated_video_path": str(output_path),
        "screenshots_path": str(screenshots_dir) if screenshots_dir is not None else None,
        "detection_diagnostics_path": (
            str(detection_diagnostics_path)
            if enable_detection_diagnostics and detection_diagnostics_path is not None
            else None
        ),
        "events": len(events),
        "workers": len(workers),
        "frames": frame_count,
    }


class _FrameSource:
    def __init__(
        self,
        input_path: Path,
        max_frames: int | None = None,
        *,
        synthetic: bool = False,
    ) -> None:
        self.input_path = input_path
        self.max_frames = max_frames
        self.capture: Any | None = None
        self.fps = 12.0
        self.width = 1280
        self.height = 720
        self.synthetic = synthetic
        self.total_frames: int | None = None

        if synthetic:
            if np is None or cv2 is None:
                raise RuntimeError("OpenCV and NumPy are required for explicit synthetic mode")
            self.total_frames = max_frames or 72
            return
        if cv2 is None:
            raise RuntimeError("OpenCV is required to process video files. Run make setup.")
        if not input_path.is_file():
            raise FileNotFoundError(f"Video input does not exist: {input_path}")

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError(f"Video input is unreadable or unsupported: {input_path}")
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError(f"Video reports an invalid frame rate: {input_path}")
        if width <= 0 or height <= 0:
            capture.release()
            raise ValueError(f"Video reports invalid dimensions: {input_path}")
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.capture = capture
        self.fps = fps
        self.width = width
        self.height = height
        self.total_frames = total_frames if total_frames > 0 else None

    @property
    def processing_total(self) -> int | None:
        if self.max_frames is None:
            return self.total_frames
        if self.total_frames is None:
            return self.max_frames
        return min(self.max_frames, self.total_frames)

    def frames(self) -> Iterator[tuple[int, Any]]:
        if self.synthetic:
            for frame_index in range(self.max_frames or 72):
                yield frame_index, _synthetic_frame(self.width, self.height, frame_index)
            return
        if self.capture is None:  # pragma: no cover - constructor guarantees this state
            return

        frame_index = 0
        while self.max_frames is None or frame_index < self.max_frames:
            ok, frame = self.capture.read()
            if not ok:
                break
            yield frame_index, frame
            frame_index += 1

    def release(self) -> None:
        if self.capture is not None:
            self.capture.release()


def _build_detector(
    detector_name: str | None,
    *,
    document: Mapping[str, Any] | None = None,
) -> Detector:
    config = document or load_yaml(project_path("configs", "detection.yaml"))
    section = copy.deepcopy(config.get("detection", {}))
    if not isinstance(section, dict):
        raise ValueError("configs/detection.yaml must contain a detection mapping")
    if detector_name is not None:
        normalized = detector_name.casefold().replace("-", "_")
        section["active_detector"] = {
            "yolo": "yolo_world",
            "ultralytics": "yolo_world",
        }.get(normalized, normalized)
    return detector_from_config({"detection": section})


def _build_person_pipeline(
    document: Mapping[str, Any],
    *,
    detector: Detector,
    preset: str | None,
    person_confidence: float | None,
    person_image_size: int | None,
    enable_tiled: bool | None,
    tile_size: int | None,
    tile_overlap: float | None,
) -> PersonDetectionPipeline:
    is_mock = detector.name == "mock-detector"
    overrides = PersonConfigOverrides(
        confidence_threshold=person_confidence,
        image_size=person_image_size,
        tile_enabled=False if is_mock else enable_tiled,
        tile_size=tile_size,
        tile_overlap=tile_overlap,
        roi_enabled=False if is_mock else None,
    )
    return person_pipeline_from_config(
        document,
        preset=preset,
        overrides=overrides,
        detector_override=detector if is_mock else None,
    )


def _build_tracker(
    tracker_name: str | None,
    *,
    source_fps: float,
    person_confidence_threshold: float,
    document: Mapping[str, Any] | None = None,
) -> Tracker:
    config = document or load_yaml(project_path("configs", "detection.yaml"))
    section = copy.deepcopy(config.get("tracking", {}))
    if not isinstance(section, dict):
        raise ValueError("configs/detection.yaml must contain a tracking mapping")
    if tracker_name is not None:
        normalized = tracker_name.casefold().replace("-", "_")
        section["active_tracker"] = "simple_iou" if normalized == "iou" else normalized
    active = str(section.get("active_tracker", "simple_iou"))
    if active in {"bytetrack", "byte_track"} and isinstance(section.get(active), dict):
        section[active]["frame_rate"] = source_fps
        # Keep ByteTrack's new-track floor independent from the lower detector
        # floor. Candidates below the configured split remain available for the
        # second association stage, but cannot seed a new tracker identity.
        _ = person_confidence_threshold
    return tracker_from_config({"tracking": section})


def _build_track_lifecycle(document: Mapping[str, Any]) -> TrackLifecycleManager:
    tracking = document.get("tracking", {})
    if not isinstance(tracking, Mapping):
        raise ValueError("configs/detection.yaml must contain a tracking mapping")
    lifecycle = tracking.get("lifecycle", {})
    if not isinstance(lifecycle, Mapping):
        raise ValueError("tracking.lifecycle must be a mapping")
    return TrackLifecycleManager(
        minimum_hits=int(lifecycle.get("minimum_hits", 4)),
        confirmation_window_frames=int(lifecycle.get("confirmation_window_frames", 10)),
        expiration_frames=int(lifecycle.get("expiration_frames", 30)),
    )


def _detect_objects(
    detector: Detector,
    frame: Any,
    frame_index: int,
) -> tuple[Detection, ...]:
    detailed = getattr(detector, "detect_detailed", None)
    if callable(detailed):
        return tuple(detailed(frame, frame_index).accepted)
    return tuple(detector.detect(frame, frame_index))


def _person_result_contains_complete_object_output(
    detector: Detector,
    person_pipeline: PersonDetectionPipeline,
    result: PersonPipelineResult,
) -> bool:
    if person_pipeline.detector is not detector:
        return False
    return any(
        pass_result.source_kind == "full_frame" and pass_result.request.output_classes is None
        for pass_result in result.pass_results
    )


def _rejection_detections(
    rejections: Sequence[RejectedDetection],
    *,
    reasons: set[str] | None = None,
) -> tuple[Detection, ...]:
    detections: list[Detection] = []
    for rejection in rejections:
        if reasons is not None and rejection.reason not in reasons:
            continue
        if rejection.class_name != "person":
            continue
        if rejection.detection is not None:
            detection = rejection.detection
            detections.append(
                Detection(
                    detection.class_name,
                    detection.confidence,
                    list(detection.bbox),
                    {
                        **detection.metadata,
                        **rejection.metadata,
                        "rejection_reason": rejection.reason,
                    },
                )
            )
            continue
        if rejection.bbox is None or rejection.confidence is None:
            continue
        detections.append(
            Detection(
                "person",
                rejection.confidence,
                list(rejection.bbox),
                {
                    **rejection.metadata,
                    "rejection_reason": rejection.reason,
                },
            )
        )
    return tuple(detections)


def _person_timing_groups(
    result: PersonPipelineResult,
) -> dict[str, tuple[float, int]]:
    totals: dict[str, tuple[float, int]] = {}
    for pass_result in result.pass_results:
        name = pass_result.source_kind
        seconds = pass_result.elapsed_seconds
        previous_seconds, previous_calls = totals.get(name, (0.0, 0))
        totals[name] = (previous_seconds + seconds, previous_calls + 1)
    return totals


def _normalise_diagnostic_frames(
    value: int | list[int] | tuple[int, ...] | None,
) -> tuple[int, ...]:
    if value is None:
        return ()
    return (value,) if isinstance(value, int) else tuple(value)


def _processing_notes(
    *,
    detector: Detector,
    person_result: PersonPipelineResult,
    diagnostics_enabled: bool,
) -> list[str]:
    notes = [
        "Person thresholds and presets require calibration on representative footage; "
        "runtime completion does not validate safety accuracy.",
        "Worker profile totals count confirmed tracker IDs, not unique physical identities; "
        "peak confirmed tracks is the maximum visible in one processed frame.",
    ]
    if detector.name == "mock-detector":
        notes.append("Mock detections are deterministic test data, not model inference.")
    if person_result.tiled_enabled:
        notes.append(
            "Overlapping tiled person inference was enabled and increases processing cost."
        )
    if diagnostics_enabled:
        notes.append("Bounded detection diagnostics were enabled for this run.")
    return notes


def _build_rule_engine() -> RuleEngine:
    payload = load_zones_config()
    zone_evaluator = ZoneRuleEvaluator.from_config(payload)
    proximity_payload = payload.get("proximity", {})
    if not isinstance(proximity_payload, dict):
        raise ValueError("zones proximity config must be a mapping")
    proximity_evaluator = ProximityRuleEvaluator(
        distance_threshold_px=float(proximity_payload.get("distance_threshold_px", 120)),
        cooldown_frames=int(proximity_payload.get("alert_cooldown_frames", 60)),
    )
    return RuleEngine(zone_evaluator, proximity_evaluator)


def _synthetic_frame(width: int, height: int, frame_index: int) -> Any:
    return render_synthetic_frame(width, height, frame_index)


def _write_event_screenshots(
    frame: Any,
    events: list[Event],
    screenshots_dir: Path,
) -> None:
    if cv2 is None:
        raise RuntimeError("OpenCV is required to write event screenshots")
    for event in events:
        filename = f"{event.event_id}.jpg"
        destination = screenshots_dir / filename
        if not cv2.imwrite(str(destination), frame):
            raise RuntimeError(f"Could not write event screenshot: {destination}")
        event.screenshot_path = str(destination)


def _write_input_metadata(
    path: Path | None,
    *,
    video_id: str,
    input_path: Path,
    frame_source: _FrameSource,
    detector: Detector,
    person_pipeline: PersonDetectionPipeline,
    tracker: Tracker,
    max_frames: int | None,
    synthetic: bool,
    diagnostics: DiagnosticsOptions,
) -> None:
    if path is None:
        return
    write_json(
        path,
        {
            "video_id": video_id,
            "input_path": str(input_path),
            "source_fps": frame_source.fps,
            "width": frame_source.width,
            "height": frame_source.height,
            "total_frames": frame_source.total_frames,
            "max_frames": max_frames,
            "detector": detector.name,
            "person_detection": person_pipeline.config.as_dict(),
            "tracker": tracker.name,
            "synthetic": synthetic,
            "detection_diagnostics": {
                "enabled": diagnostics.enabled,
                "selected_frames": sorted(diagnostics.selected_frames),
                "every_n_frames": diagnostics.every_n_frames,
                "max_records": diagnostics.max_records,
            },
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    )


def _write_processing_log(
    path: Path | None,
    *,
    video_id: str,
    detector: str,
    tracker: str,
    frames: int,
    workers: int,
    events: int,
    elapsed: float,
) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                f"video_id={video_id}",
                f"detector={detector}",
                f"tracker={tracker}",
                f"frames={frames}",
                f"workers={workers}",
                f"events={events}",
                f"elapsed_seconds={elapsed:.6f}",
                "status=completed",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _event(
    *,
    counter: int,
    video_id: str,
    frame: int,
    fps: float,
    event_type: str,
    severity: EventSeverity,
    track_id: int | None = None,
    confidence: float = 0.0,
    person_bbox: list[int] | None = None,
    ppe_item: str | None = None,
    ppe_status: PPEStatus | None = None,
    metadata: dict[str, object] | None = None,
) -> Event:
    return Event(
        event_id=f"evt_{counter:06d}",
        video_id=video_id,
        frame=frame,
        time_seconds=frame / fps if fps > 0 else 0.0,
        event_type=event_type,
        severity=severity,
        track_id=track_id,
        confidence=confidence,
        person_bbox=person_bbox,
        ppe_item=ppe_item,
        ppe_status=ppe_status,
        metadata=metadata or {},
    )


def _optional_int(value: object) -> int | None:
    return int(value) if value is not None else None


def _optional_bbox(value: object) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, list | tuple) or len(value) != 4:
        raise ValueError("Rule result person_bbox must contain four coordinates")
    return [int(item) for item in value]


def _metadata_dict(value: object) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("Rule result metadata must be a mapping")
    return {str(key): item for key, item in value.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Process a local industrial video.")
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--events", type=Path)
    parser.add_argument("--workers", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--video-id")
    parser.add_argument("--detector", choices=("mock", "yolo", "yolo_world", "yolo_custom"))
    parser.add_argument("--tracker", choices=("simple_iou", "iou", "bytetrack"))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--person-preset", choices=("fast", "balanced", "accuracy"))
    parser.add_argument("--person-confidence", type=float)
    parser.add_argument("--person-image-size", type=int)
    tiled_group = parser.add_mutually_exclusive_group()
    tiled_group.add_argument(
        "--enable-tiled-person-detection",
        dest="enable_tiled_person_detection",
        action="store_true",
        default=None,
    )
    tiled_group.add_argument(
        "--disable-tiled-person-detection",
        dest="enable_tiled_person_detection",
        action="store_false",
    )
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--tile-overlap", type=float)
    parser.add_argument("--enable-detection-diagnostics", action="store_true")
    parser.add_argument("--diagnostic-frame", action="append", type=int)
    parser.add_argument("--diagnostic-every-n", type=int)
    parser.add_argument("--diagnostics-max-records", type=int, default=100)
    parser.add_argument("--detection-diagnostics", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = _resolve_cli_paths(args)
    result = process_video(
        input_path=args.input,
        output_path=paths["output_path"],
        events_path=paths["events_path"],
        workers_path=paths["workers_path"],
        metrics_path=paths["metrics_path"],
        screenshots_dir=paths["screenshots_dir"],
        input_metadata_path=paths["input_metadata_path"],
        log_path=paths["log_path"],
        detection_diagnostics_path=paths["detection_diagnostics_path"],
        video_id=args.video_id,
        detector_name=args.detector,
        tracker_name=args.tracker,
        max_frames=args.max_frames,
        synthetic=args.synthetic,
        person_preset=args.person_preset,
        person_confidence=args.person_confidence,
        person_image_size=args.person_image_size,
        enable_tiled_person_detection=args.enable_tiled_person_detection,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        enable_detection_diagnostics=args.enable_detection_diagnostics,
        diagnostic_frame=args.diagnostic_frame,
        diagnostic_every_n=args.diagnostic_every_n,
        diagnostics_max_records=args.diagnostics_max_records,
    )
    print("Processing completed.")
    for key, value in result.items():
        print(f"{key}: {value}")


def _resolve_cli_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    if args.run_dir is not None:
        run_dir = Path(args.run_dir)
        return {
            "output_path": args.output or run_dir / "annotated_video.mp4",
            "events_path": args.events or run_dir / "events.json",
            "workers_path": args.workers or run_dir / "workers.json",
            "metrics_path": args.metrics or run_dir / "metrics.json",
            "screenshots_dir": args.screenshots or run_dir / "screenshots",
            "input_metadata_path": run_dir / "input_metadata.json",
            "log_path": run_dir / "logs/processing.log",
            "detection_diagnostics_path": args.detection_diagnostics
            or run_dir / "detection_diagnostics.json",
        }
    required = {
        "--output": args.output,
        "--events": args.events,
        "--workers": args.workers,
        "--metrics": args.metrics,
    }
    missing = [flag for flag, value in required.items() if value is None]
    if missing:
        raise SystemExit(f"Missing required arguments without --run-dir: {', '.join(missing)}")
    return {
        "output_path": args.output,
        "events_path": args.events,
        "workers_path": args.workers,
        "metrics_path": args.metrics,
        "screenshots_dir": args.screenshots,
        "input_metadata_path": None,
        "log_path": None,
        "detection_diagnostics_path": args.detection_diagnostics,
    }


def _validate_person_cli_options(
    *,
    person_confidence: float | None,
    person_image_size: int | None,
    tile_size: int | None,
    tile_overlap: float | None,
    diagnostic_frame: int | list[int] | tuple[int, ...] | None,
    diagnostic_every_n: int | None,
    diagnostics_max_records: int,
) -> None:
    if person_confidence is not None and not 0.0 <= person_confidence <= 1.0:
        raise ValueError("person_confidence must be between 0 and 1")
    if person_image_size is not None and not 320 <= person_image_size <= 4096:
        raise ValueError("person_image_size must be between 320 and 4096")
    if tile_size is not None and not 128 <= tile_size <= 4096:
        raise ValueError("tile_size must be between 128 and 4096")
    if tile_overlap is not None and not 0.0 <= tile_overlap <= 0.9:
        raise ValueError("tile_overlap must be between 0 and 0.9")
    frames = (
        [diagnostic_frame] if isinstance(diagnostic_frame, int) else list(diagnostic_frame or [])
    )
    if any(frame < 0 for frame in frames):
        raise ValueError("diagnostic_frame values must be non-negative")
    if diagnostic_every_n is not None and diagnostic_every_n < 1:
        raise ValueError("diagnostic_every_n must be at least 1")
    if diagnostics_max_records < 0:
        raise ValueError("diagnostics_max_records must be non-negative")


if __name__ == "__main__":
    main()
