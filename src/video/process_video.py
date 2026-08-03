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
from src.incidents import Incident, IncidentManager
from src.operator import AnnotationMode, load_operator_config
from src.ppe.association import PPEAssociator
from src.ppe.inference import PPEInferenceConfig, WorkerCropPPEPipeline
from src.ppe.profile import (
    PPEIncidentState,
    PPEObservationReason,
    PPEStatus,
    PPETransitionType,
)
from src.ppe.smoothing import TemporalSmoother
from src.rules.engine import RuleEngine
from src.rules.proximity import VEHICLE_CLASSES, ProximityRuleEvaluator
from src.rules.zones import ZoneRuleEvaluator
from src.tracking import tracker_from_config
from src.tracking.base import Tracker
from src.tracking.diagnostics import TrackingDiagnosticsCollector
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
PPE_DETECTION_CLASSES = (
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
    incidents_path: Path | None = None,
    tracking_diagnostics_path: Path | None = None,
    progress_callback: ProgressCallback | None = None,
    person_preset: str | None = None,
    person_confidence: float | None = None,
    person_image_size: int | None = None,
    camera_profile: str | None = None,
    enable_tiled_person_detection: bool | None = None,
    tile_size: int | None = None,
    tile_overlap: float | None = None,
    enable_detection_diagnostics: bool = False,
    diagnostic_frame: int | list[int] | tuple[int, ...] | None = None,
    diagnostic_every_n: int | None = None,
    diagnostics_max_records: int = 100,
    annotation_mode: str | None = None,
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
    incidents_path = (
        Path(incidents_path)
        if incidents_path is not None
        else metrics_path.with_name("incidents.json")
    )
    tracking_diagnostics_path = (
        Path(tracking_diagnostics_path)
        if tracking_diagnostics_path is not None
        else metrics_path.with_name("tracking_diagnostics.json")
    )
    screenshots_dir = Path(screenshots_dir) if screenshots_dir is not None else None
    detection_diagnostics_path = (
        Path(detection_diagnostics_path) if detection_diagnostics_path is not None else None
    )
    if enable_detection_diagnostics and detection_diagnostics_path is None:
        detection_diagnostics_path = metrics_path.with_name("detection_diagnostics.json")

    frame_source = _FrameSource(input_path, max_frames=max_frames, synthetic=synthetic)
    detection_document = load_yaml(project_path("configs", "detection.yaml"))
    detector = _build_detector(detector_name, document=detection_document)
    ppe_detector = _build_ppe_detector(
        detection_document,
        primary_detector=detector,
        detector_name=detector_name,
    )
    ppe_pipeline = _build_ppe_inference_pipeline(
        detection_document,
        ppe_detector=ppe_detector,
        primary_detector=detector,
    )
    person_pipeline = _build_person_pipeline(
        detection_document,
        detector=detector,
        preset=person_preset,
        person_confidence=person_confidence,
        person_image_size=person_image_size,
        camera_profile=camera_profile,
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
    operator_config = load_operator_config()
    resolved_annotation_mode = AnnotationMode(annotation_mode or operator_config.annotations.mode)
    associator = PPEAssociator(
        required_items=tuple(rules_config.required_items),
        absence_inference_items=tuple(getattr(ppe_detector, "absence_inference_items", ())),
        min_person_height_px=rules_config.min_person_height_px,
        overlap_threshold=rules_config.association_overlap,
        detection_confidence=rules_config.detection_confidence,
    )
    smoother = TemporalSmoother(
        min_frames_visible=rules_config.min_frames_visible,
        missing_frames_threshold=rules_config.missing_frames_threshold,
        missing_window_frames=(rules_config.track_conclusions.confirmation.window_frames),
        alert_cooldown_frames=rules_config.alert_cooldown_frames,
        present_frames_threshold=rules_config.present_frames_threshold,
        present_window_frames=rules_config.present_window_frames,
        present_hold_frames=rules_config.present_hold_frames,
        polarity_switch_window_frames=rules_config.polarity_switch_window_frames,
        confirmation_min_evaluable_frames=(
            rules_config.track_conclusions.confirmation.min_evaluable_frames
        ),
        confirmation_min_missing_frames=(
            rules_config.track_conclusions.confirmation.min_missing_frames
        ),
        min_missing_ratio=(rules_config.track_conclusions.confirmation.min_missing_ratio),
        resolution_min_evaluable_frames=(
            rules_config.track_conclusions.resolution.min_evaluable_frames
        ),
        resolution_min_present_frames=(
            rules_config.track_conclusions.resolution.min_present_frames
        ),
        min_present_ratio=rules_config.track_conclusions.resolution.min_present_ratio,
        resolution_window_frames=(rules_config.track_conclusions.resolution.window_frames),
        max_unknown_grace_frames=rules_config.track_conclusions.unknown_grace.max_frames,
        max_unknown_grace_seconds=(rules_config.track_conclusions.unknown_grace.max_seconds),
        retain_confirmed_missing_during_unknown_frames=(
            rules_config.track_conclusions.unknown_grace.retain_confirmed_missing_during_unknown_frames
        ),
        preserve_final_conclusion=(
            rules_config.track_conclusions.track_end.preserve_final_conclusion
        ),
        close_active_incident_at_track_end=(
            rules_config.track_conclusions.track_end.close_active_incident
        ),
        source_fps=frame_source.fps,
    )
    rule_engine = _build_rule_engine()

    resolved_video_id = video_id or input_path.stem or "sample"
    tracking_config = operator_config.tracking_diagnostics
    tracking_diagnostics = TrackingDiagnosticsCollector(
        video_id=resolved_video_id,
        source_fps=frame_source.fps,
        frame_width=frame_source.width,
        frame_height=frame_source.height,
        enabled=tracking_config.enabled,
        short_track_max_frames=tracking_config.short_track_max_frames,
        probable_fragmentation_max_gap_frames=(
            tracking_config.probable_fragmentation_max_gap_frames
        ),
        probable_fragmentation_max_distance_ratio=(
            tracking_config.probable_fragmentation_max_distance_ratio
        ),
        max_fragmentation_candidates=tracking_config.max_fragmentation_candidates,
    )
    incident_config = operator_config.incidents
    incident_manager = IncidentManager(
        video_id=resolved_video_id,
        merge_gap_frames=incident_config.merge_gap_frames,
        merge_gap_seconds=incident_config.merge_gap_seconds,
        max_representative_screenshots=(incident_config.max_representative_screenshots),
    )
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
        ppe_detector=ppe_detector,
        ppe_pipeline=ppe_pipeline,
        person_pipeline=person_pipeline,
        tracker=tracker,
        max_frames=max_frames,
        synthetic=synthetic,
        diagnostics=diagnostics.options,
        annotation_mode=resolved_annotation_mode,
        operator_config=operator_config.model_dump(mode="json"),
    )

    events: list[Event] = []
    seen_workers: set[int] = set()
    finalized_track_ids: set[int] = set()
    seen_ppe: set[tuple[int, str]] = set()
    seen_vehicle_classes: set[str] = set()
    event_counter = 1
    started_at = time.perf_counter()
    detection_seconds = 0.0
    ppe_inference_seconds = 0.0
    ppe_runtime = {
        "frames_observed": 0,
        "frames_with_views": 0,
        "worker_crops": 0,
        "skipped_worker_crops": 0,
        "raw_detections": 0,
        "accepted_detections": 0,
        "fused_duplicates": 0,
        "detector_calls": 0,
        "batch_frames": 0,
        "conflicts": 0,
    }
    frame_count = 0
    last_frame_index = 0
    peak_confirmed_tracks = 0

    try:
        for frame_index, frame in frame_source.frames():
            last_frame_index = frame_index
            incident_event_cursor = len(events)
            detection_started = time.perf_counter()
            person_result = person_pipeline.detect_detailed(
                frame,
                frame_index,
                collect_confidence_rejections=enable_detection_diagnostics,
            )
            complete_primary_output = _person_result_contains_complete_object_output(
                detector, person_pipeline, person_result
            )
            if complete_primary_output:
                detections = list(person_result.detections)
                ppe_detections = tuple(
                    detection
                    for detection in detections
                    if detection.class_name in PPE_DETECTION_CLASSES
                )
            else:
                object_detections = _detect_classes(
                    detector,
                    frame,
                    frame_index,
                    output_classes=tuple(VEHICLE_CLASSES),
                )
            detection_seconds += time.perf_counter() - detection_started
            tracker_detections = list(person_result.person_detections)
            backend_tracks = tracker.update(tracker_detections, frame_index)
            lifecycle = track_lifecycle.update(backend_tracks, frame_index)
            tracking_diagnostics.observe(lifecycle)
            tracks = list(lifecycle.confirmed)
            peak_confirmed_tracks = max(peak_confirmed_tracks, len(tracks))
            annotation_tracks = (
                list(lifecycle.all_visible)
                if resolved_annotation_mode is AnnotationMode.DIAGNOSTIC
                else tracks
            )

            if not complete_primary_output:
                if ppe_pipeline is None:  # defensive fallback for custom non-YOLO detectors
                    ppe_started = time.perf_counter()
                    ppe_detections = _detect_classes(
                        ppe_detector,
                        frame,
                        frame_index,
                        output_classes=PPE_DETECTION_CLASSES,
                    )
                    ppe_elapsed = time.perf_counter() - ppe_started
                else:
                    ppe_started = time.perf_counter()
                    ppe_result = ppe_pipeline.detect(frame, frame_index, tracks)
                    ppe_elapsed = time.perf_counter() - ppe_started
                    ppe_detections = ppe_result.detections
                    ppe_runtime["frames_observed"] += 1
                    ppe_runtime["frames_with_views"] += int(bool(ppe_result.pass_results))
                    ppe_runtime["worker_crops"] += len(ppe_result.selected_track_ids)
                    ppe_runtime["skipped_worker_crops"] += len(ppe_result.skipped_track_ids)
                    ppe_runtime["raw_detections"] += len(ppe_result.raw_detections)
                    ppe_runtime["accepted_detections"] += len(ppe_result.detections)
                    ppe_runtime["fused_duplicates"] += len(ppe_result.fusion_removed)
                    ppe_runtime["detector_calls"] += ppe_result.detector_calls
                    ppe_runtime["batch_frames"] += int(ppe_result.used_batch_inference)
                ppe_inference_seconds += ppe_elapsed
                detection_seconds += ppe_elapsed
                detections = [
                    *person_result.person_detections,
                    *ppe_detections,
                    *object_detections,
                ]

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
            camera_exclusion_rejected = _rejection_detections(
                person_result.rejected,
                reasons={"camera_exclusion_region"},
            )
            fusion_removed = _rejection_detections(person_result.fusion_removed)
            diagnostics.observe(
                frame_index=frame_index,
                raw_detections=(*accepted_before_fusion, *rejected_people),
                accepted_before_fusion=accepted_before_fusion,
                rejected_by_confidence=confidence_rejected,
                rejected_by_internal_tile_boundary=tile_boundary_rejected,
                rejected_by_camera_exclusion=camera_exclusion_rejected,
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
                list(ppe_detections),
                frame_size=(frame_source.width, frame_source.height),
            )
            ppe_runtime["conflicts"] += sum(
                association.evidence == "conflict"
                for per_track in all_associations.values()
                for association in per_track.values()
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
                update_result = smoother.update_detailed(
                    track,
                    associations,
                    frame_index,
                )
                profile = update_result.profile
                profile_by_track[track.track_id] = profile

                for item, association in associations.items():
                    if association.matched_detection is None or association.evidence != "positive":
                        continue
                    if profile.ppe_profile[item].status != PPEStatus.PRESENT:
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
                                **_ppe_evidence_metadata(association.matched_detection),
                            },
                        )
                    )
                    event_counter += 1

                alerts_by_item = {
                    alert.event_type.removeprefix("missing_"): alert
                    for alert in update_result.alerts
                }
                for transition in update_result.transitions:
                    item = transition.item
                    state = profile.ppe_profile[item]
                    evidence = state.evidence
                    conclusion = state.track_conclusion
                    association = associations.get(item)
                    common_metadata: dict[str, object] = {
                        "transition": transition.transition.value,
                        "observation_reason": (
                            transition.reason.value if transition.reason is not None else None
                        ),
                        "evaluable_frames": evidence.evaluable_frames if evidence else 0,
                        "present_frames": evidence.present_frames if evidence else 0,
                        "missing_frames": evidence.missing_frames if evidence else 0,
                        "missing_ratio": evidence.missing_ratio if evidence else None,
                        "present_ratio": evidence.present_ratio if evidence else None,
                        "last_verified_frame": (
                            conclusion.last_verified_frame if conclusion else None
                        ),
                    }
                    if transition.transition in {
                        PPETransitionType.CONFIRMED_MISSING,
                        PPETransitionType.REOPENED_MISSING,
                    }:
                        alert = alerts_by_item.get(item)
                        event = _event(
                            counter=event_counter,
                            video_id=resolved_video_id,
                            frame=frame_index,
                            fps=frame_source.fps,
                            event_type=f"missing_{item}",
                            severity=_missing_item_severity(item),
                            track_id=track.track_id,
                            confidence=state.confidence,
                            person_bbox=track.bbox,
                            ppe_item=item,
                            ppe_status=PPEStatus.MISSING,
                            metadata={
                                **common_metadata,
                                "missing_evidence_start_frame": (
                                    alert.start_frame if alert is not None else frame_index
                                ),
                                "missing_evidence_threshold": (
                                    rules_config.track_conclusions.confirmation.min_missing_frames
                                ),
                                "missing_evidence_window": (
                                    rules_config.track_conclusions.confirmation.window_frames
                                ),
                                "rule_name": f"ppe_missing_{item}_track_conclusion",
                                "association_evidence": (
                                    association.evidence if association is not None else None
                                ),
                                **_ppe_evidence_metadata(
                                    association.matched_detection
                                    if association is not None
                                    else None
                                ),
                            },
                        )
                        events.append(event)
                        screenshot_events.append(event)
                        event_counter += 1
                    elif transition.transition is PPETransitionType.RESOLVED_PRESENT:
                        event = _event(
                            counter=event_counter,
                            video_id=resolved_video_id,
                            frame=frame_index,
                            fps=frame_source.fps,
                            event_type=f"missing_{item}_resolved",
                            severity=_missing_item_severity(item),
                            track_id=track.track_id,
                            confidence=state.confidence,
                            person_bbox=track.bbox,
                            ppe_item=item,
                            ppe_status=PPEStatus.PRESENT,
                            metadata={
                                **common_metadata,
                                "resolution_reason": "sustained_present_evidence",
                                "rule_name": f"ppe_missing_{item}_track_conclusion",
                            },
                        )
                        events.append(event)
                        screenshot_events.append(event)
                        event_counter += 1
                    elif transition.transition is PPETransitionType.BECAME_STALE:
                        events.append(
                            _event(
                                counter=event_counter,
                                video_id=resolved_video_id,
                                frame=frame_index,
                                fps=frame_source.fps,
                                event_type="ppe_conclusion_stale",
                                severity=EventSeverity.INFO,
                                track_id=track.track_id,
                                confidence=state.confidence,
                                person_bbox=track.bbox,
                                ppe_item=item,
                                ppe_status=state.status,
                                metadata={
                                    **common_metadata,
                                    "incident_type": "missing_ppe",
                                    "rule_name": "ppe_unknown_grace",
                                },
                            )
                        )
                        event_counter += 1

            visible_track_ids = {track.track_id for track in tracks}
            expired_track_ids = {track.track_id for track in lifecycle.expired}
            finalized_track_ids.update(expired_track_ids)
            for track_id in sorted(seen_workers - visible_track_ids - finalized_track_ids):
                for transition in smoother.mark_track_unobserved(track_id, frame_index):
                    if transition.transition is not PPETransitionType.BECAME_STALE:
                        continue
                    profile = next(
                        item for item in smoother.profiles() if item.track_id == track_id
                    )
                    state = profile.ppe_profile[transition.item]
                    events.append(
                        _event(
                            counter=event_counter,
                            video_id=resolved_video_id,
                            frame=frame_index,
                            fps=frame_source.fps,
                            event_type="ppe_conclusion_stale",
                            severity=EventSeverity.INFO,
                            track_id=track_id,
                            confidence=state.confidence,
                            person_bbox=profile.person_bbox,
                            ppe_item=transition.item,
                            ppe_status=state.status,
                            metadata={
                                "transition": transition.transition.value,
                                "incident_type": "missing_ppe",
                                "observation_reason": (
                                    transition.reason.value
                                    if transition.reason is not None
                                    else None
                                ),
                                "rule_name": "ppe_unknown_grace",
                            },
                        )
                    )
                    event_counter += 1
            for expired_track in lifecycle.expired:
                smoother.finalize_track(
                    expired_track.track_id,
                    frame_index,
                    reason=PPEObservationReason.TRACK_EXPIRED,
                )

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

            for rule_result in rule_engine.evaluate(
                tracks,
                detections,
                frame_index,
                expired_tracks=lifecycle.expired,
            ):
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
                annotation_mode=resolved_annotation_mode,
                show_current_observation=(operator_config.annotations.show_current_observation),
                show_track_conclusion=operator_config.annotations.show_track_conclusion,
                show_unverified_items=operator_config.annotations.show_unverified_items,
                max_label_lines=operator_config.annotations.max_label_lines,
            )
            writer.write(annotated)
            if screenshots_dir is not None:
                _write_event_screenshots(annotated, screenshot_events, screenshots_dir)
            for incident_event in events[incident_event_cursor:]:
                incident_manager.observe(incident_event)
            for expired_track in lifecycle.expired:
                incident_manager.track_expired(
                    expired_track.track_id,
                    frame=frame_index,
                    time_seconds=(frame_index / frame_source.fps if frame_source.fps > 0 else 0.0),
                    close_missing_ppe=(
                        rules_config.track_conclusions.track_end.close_active_incident
                    ),
                )

            frame_count += 1
            if progress_callback is not None:
                progress_callback(frame_count, frame_source.processing_total)
    finally:
        frame_source.release()
        writer.release()

    if frame_count == 0:
        output_path.unlink(missing_ok=True)
        raise ValueError(f"Video input contained no readable frames: {input_path}")

    smoother.finalize_all(
        last_frame_index,
        reason=PPEObservationReason.PROCESSING_COMPLETED,
    )
    completion_event = _event(
        counter=event_counter,
        video_id=resolved_video_id,
        frame=last_frame_index,
        fps=frame_source.fps,
        event_type="processing_completed",
        severity=EventSeverity.INFO,
        metadata={"frame_count": frame_count},
    )
    events.append(completion_event)
    incident_manager.observe(completion_event)

    run_end_time_seconds = last_frame_index / frame_source.fps if frame_source.fps > 0 else 0.0
    incidents_artifact = incident_manager.artifact(
        run_end_frame=last_frame_index,
        run_end_time_seconds=run_end_time_seconds,
    )
    incidents = incidents_artifact.incidents
    _attach_incident_references(smoother, incidents)

    tracking_artifact = tracking_diagnostics.artifact()
    _add_zone_fragmentation_diagnostics(tracking_artifact, incidents)
    tracking_summary = dict(tracking_artifact["summary"])
    workers = smoother.profiles()
    _attach_tracking_summaries(workers, tracking_artifact, incidents)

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
        ppe_detection=_ppe_detection_summary(
            ppe_detector,
            ppe_pipeline,
            ppe_runtime,
            ppe_inference_seconds,
        ),
        incidents=incidents,
        tracking_quality=tracking_summary,
        notes=_processing_notes(
            detector=detector,
            ppe_detector=ppe_detector,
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
    write_json(incidents_path, incidents_artifact.model_dump(mode="json"))
    if tracking_config.enabled:
        write_json(tracking_diagnostics_path, tracking_artifact)
    else:
        tracking_diagnostics_path.unlink(missing_ok=True)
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
        incidents=len(incidents),
        elapsed=elapsed,
    )

    return {
        "video_id": resolved_video_id,
        "events_path": str(events_path),
        "workers_path": str(workers_path),
        "metrics_path": str(metrics_path),
        "incidents_path": str(incidents_path),
        "tracking_diagnostics_path": (
            str(tracking_diagnostics_path) if tracking_config.enabled else None
        ),
        "annotated_video_path": str(output_path),
        "screenshots_path": str(screenshots_dir) if screenshots_dir is not None else None,
        "detection_diagnostics_path": (
            str(detection_diagnostics_path)
            if enable_detection_diagnostics and detection_diagnostics_path is not None
            else None
        ),
        "events": len(events),
        "workers": len(workers),
        "incidents": len(incidents),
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
    camera_profile: str | None,
    enable_tiled: bool | None,
    tile_size: int | None,
    tile_overlap: float | None,
) -> PersonDetectionPipeline:
    is_mock = detector.name == "mock-detector"
    overrides = PersonConfigOverrides(
        confidence_threshold=person_confidence,
        image_size=person_image_size,
        camera_profile=camera_profile,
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


def _build_ppe_detector(
    document: Mapping[str, Any],
    *,
    primary_detector: Detector,
    detector_name: str | None,
) -> Detector:
    """Build a PPE-specific detector while keeping mock/custom paths explicit."""

    if primary_detector.name == "mock-detector":
        return primary_detector
    normalized = (detector_name or "").casefold().replace("-", "_")
    if normalized == "yolo_custom":
        return primary_detector

    detection = copy.deepcopy(document.get("detection", {}))
    if not isinstance(detection, dict):
        raise ValueError("configs/detection.yaml must contain a detection mapping")
    profile_name = str(detection.get("ppe_detector_profile", "yolo_world")).strip()
    if not profile_name:
        raise ValueError("detection.ppe_detector_profile must not be blank")
    detection["active_detector"] = profile_name
    return detector_from_config({"detection": detection})


def _build_ppe_inference_pipeline(
    document: Mapping[str, Any],
    *,
    ppe_detector: Detector,
    primary_detector: Detector,
) -> WorkerCropPPEPipeline | None:
    """Build real worker-crop PPE inference without changing the mock contract."""

    if primary_detector.name == "mock-detector":
        return None
    detection = document.get("detection", {})
    if not isinstance(detection, Mapping):
        raise ValueError("configs/detection.yaml must contain a detection mapping")
    raw_pipeline = detection.get("ppe_pipeline", {})
    if not isinstance(raw_pipeline, Mapping):
        raise ValueError("detection.ppe_pipeline must be a mapping")
    return WorkerCropPPEPipeline(
        ppe_detector,
        PPEInferenceConfig.from_mapping(raw_pipeline),
        output_classes=PPE_DETECTION_CLASSES,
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


def _detect_classes(
    detector: Detector,
    frame: Any,
    frame_index: int,
    *,
    output_classes: tuple[str, ...],
) -> tuple[Detection, ...]:
    detailed = getattr(detector, "detect_detailed", None)
    if callable(detailed):
        return tuple(
            detailed(
                frame,
                frame_index,
                output_classes=output_classes,
            ).accepted
        )
    allowed = frozenset(output_classes)
    return tuple(
        detection
        for detection in detector.detect(frame, frame_index)
        if detection.class_name in allowed
    )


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
    ppe_detector: Detector,
    person_result: PersonPipelineResult,
    diagnostics_enabled: bool,
) -> list[str]:
    notes = [
        "Person thresholds and presets require calibration on representative footage; "
        "runtime completion does not validate safety accuracy.",
        "Worker profile totals count confirmed tracker IDs, not unique physical identities; "
        "peak confirmed tracks is the maximum visible in one processed frame.",
        "Current PPE observations are separated from persistent track conclusions; unknown "
        "evidence never counts as proof that PPE is missing.",
        "Operator incidents group compatible raw transitions; events.json remains the audit "
        "record and incident counts are not raw event counts.",
        "Probable track fragmentation is an anonymous temporal/spatial heuristic, not a "
        "verified identity switch.",
    ]
    if detector.name == "mock-detector":
        notes.append("Mock detections are deterministic test data, not model inference.")
    elif ppe_detector is not detector:
        notes.append(
            "PPE inference used a separate domain model; its classes and thresholds still "
            "require representative-camera validation."
        )
    if not tuple(getattr(ppe_detector, "absence_inference_items", ())):
        notes.append(
            "A missing PPE state requires explicit negative model evidence; an unmatched item "
            "remains unknown instead of treating detector silence as proof of absence."
        )
    if person_result.tiled_enabled:
        notes.append(
            "Overlapping tiled person inference was enabled and increases processing cost."
        )
    if diagnostics_enabled:
        notes.append("Bounded detection diagnostics were enabled for this run.")
    return notes


def _detector_effective_config(detector: Detector) -> dict[str, Any]:
    payload: dict[str, Any] = {"name": detector.name}
    for attribute in (
        "model_path",
        "model_revision",
        "model_sha256",
        "image_size",
        "confidence_threshold",
    ):
        value = getattr(detector, attribute, None)
        if value is not None and value != "":
            payload[attribute] = value
    output_classes = getattr(detector, "output_classes", None)
    allowed_threshold_classes: set[str] | None = None
    if output_classes is not None:
        allowed_threshold_classes = {str(item) for item in output_classes}
        payload["output_classes"] = sorted(allowed_threshold_classes)
    class_thresholds = getattr(detector, "class_thresholds", None)
    if isinstance(class_thresholds, Mapping):
        payload["class_thresholds"] = {
            str(key): float(value)
            for key, value in sorted(class_thresholds.items())
            if allowed_threshold_classes is None or str(key) in allowed_threshold_classes
        }
    payload["absence_inference_items"] = sorted(
        str(item) for item in getattr(detector, "absence_inference_items", ())
    )
    return payload


def _ppe_pipeline_effective_config(
    pipeline: WorkerCropPPEPipeline | None,
) -> dict[str, Any]:
    if pipeline is None:
        return {
            "mode": "embedded_primary_output",
            "full_frame_enabled": True,
            "worker_crops_enabled": False,
        }
    config = pipeline.config
    crops = config.worker_crops
    fusion = config.fusion
    detector_threshold = getattr(pipeline.detector, "confidence_threshold", None)
    return {
        "mode": "worker_crop",
        "full_frame_enabled": config.full_frame_enabled,
        "output_classes": list(pipeline.output_classes),
        "batch_size": config.batch_size,
        "image_size": config.image_size,
        "confidence_threshold": (
            config.confidence_threshold
            if config.confidence_threshold is not None
            else detector_threshold
        ),
        "confidence_threshold_override": config.confidence_threshold,
        "class_thresholds_applied": config.confidence_threshold is None,
        "worker_crops": {
            "enabled": crops.enabled,
            "padding_x_ratio": crops.padding_x_ratio,
            "padding_top_ratio": crops.padding_top_ratio,
            "padding_bottom_ratio": crops.padding_bottom_ratio,
            "min_person_width_px": crops.min_person_width_px,
            "min_person_height_px": crops.min_person_height_px,
            "max_crops_per_frame": crops.max_crops_per_frame,
            "boundary_margin_px": crops.boundary_margin_px,
        },
        "fusion": {
            "iou_threshold": fusion.iou_threshold,
            "containment_threshold": fusion.containment_threshold,
            "provenance_limit": fusion.provenance_limit,
        },
    }


def _ppe_detection_summary(
    detector: Detector,
    pipeline: WorkerCropPPEPipeline | None,
    runtime: Mapping[str, int],
    inference_seconds: float,
) -> dict[str, Any]:
    payload = _detector_effective_config(detector)
    payload["pipeline"] = _ppe_pipeline_effective_config(pipeline)
    payload["runtime"] = {
        **{str(key): int(value) for key, value in runtime.items()},
        "inference_seconds": round(float(inference_seconds), 6),
        "inference_fps": (
            round(float(runtime.get("frames_observed", 0)) / inference_seconds, 6)
            if inference_seconds > 0
            else 0.0
        ),
    }
    return payload


def _ppe_evidence_metadata(detection: Detection | None) -> dict[str, Any]:
    if detection is None:
        return {}
    metadata: dict[str, Any] = {
        "ppe_bbox": list(detection.bbox),
        "ppe_source_kind": detection.metadata.get("source_kind"),
        "ppe_source_id": detection.metadata.get("source_id"),
    }
    provenance = detection.metadata.get("ppe_provenance")
    if isinstance(provenance, list):
        metadata["ppe_provenance"] = provenance
    return metadata


def _missing_item_severity(item: str) -> EventSeverity:
    return EventSeverity.HIGH if item in {"helmet", "vest"} else EventSeverity.MEDIUM


def _attach_incident_references(
    smoother: TemporalSmoother,
    incidents: Sequence[Incident],
) -> None:
    by_item: dict[tuple[int, str], list[Incident]] = {}
    for incident in incidents:
        if (
            incident.incident_type != "missing_ppe"
            or incident.track_id is None
            or incident.ppe_item is None
        ):
            continue
        by_item.setdefault((incident.track_id, incident.ppe_item), []).append(incident)

    for (track_id, item), item_incidents in by_item.items():
        ordered = sorted(item_incidents, key=lambda value: (value.start_frame, value.incident_id))
        latest = ordered[-1]
        smoother.set_incident_reference(
            track_id,
            item,
            incident_id=latest.incident_id,
            state=PPEIncidentState(latest.state.value),
            incident_ids=(incident.incident_id for incident in ordered),
        )
        profile = next(
            (candidate for candidate in smoother.profiles() if candidate.track_id == track_id),
            None,
        )
        if profile is None:
            continue
        matching_alerts = [
            alert for alert in profile.alerts if alert.event_type == f"missing_{item}"
        ]
        for alert, incident in zip(matching_alerts, ordered, strict=False):
            alert.incident_id = incident.incident_id
            alert.incident_state = PPEIncidentState(incident.state.value)


def _attach_tracking_summaries(
    workers: Sequence[Any],
    tracking_artifact: Mapping[str, Any],
    incidents: Sequence[Incident],
) -> None:
    raw_tracks = tracking_artifact.get("tracks", [])
    tracks_by_id = {
        int(item["track_id"]): item
        for item in raw_tracks
        if isinstance(item, Mapping) and item.get("track_id") is not None
    }
    incidents_by_track: dict[int, list[str]] = {}
    for incident in incidents:
        if incident.track_id is not None:
            incidents_by_track.setdefault(incident.track_id, []).append(incident.incident_id)

    for worker in workers:
        detail = tracks_by_id.get(worker.track_id, {})
        duration_frames = detail.get("duration_frames")
        duration_seconds = detail.get("duration_seconds")
        worker.duration_frames = (
            int(duration_frames)
            if duration_frames is not None
            else max(0, worker.last_seen_frame - worker.first_seen_frame + 1)
        )
        worker.duration_seconds = float(duration_seconds) if duration_seconds is not None else None
        worker.short_track = bool(detail.get("short_confirmed_track", False))
        worker.probable_fragment_source = bool(detail.get("probable_fragment_source", False))
        worker.probable_fragment_target = bool(detail.get("probable_fragment_target", False))
        worker.incident_ids = list(dict.fromkeys(incidents_by_track.get(worker.track_id, ())))[
            -100:
        ]


def _add_zone_fragmentation_diagnostics(
    tracking_artifact: dict[str, Any],
    incidents: Sequence[Incident],
) -> None:
    zone_by_track: dict[int, list[Incident]] = {}
    for incident in incidents:
        if (
            incident.incident_type == "restricted_zone_occupancy"
            and incident.track_id is not None
            and incident.zone_name is not None
        ):
            zone_by_track.setdefault(incident.track_id, []).append(incident)

    matches: list[dict[str, object]] = []
    raw_fragmentations = tracking_artifact.get("probable_fragmentations", [])
    if isinstance(raw_fragmentations, list):
        for fragmentation in raw_fragmentations:
            if not isinstance(fragmentation, Mapping):
                continue
            source_id = _optional_int(fragmentation.get("from_track_id"))
            target_id = _optional_int(fragmentation.get("to_track_id"))
            if source_id is None or target_id is None:
                continue
            for source in zone_by_track.get(source_id, ()):
                compatible = [
                    target
                    for target in zone_by_track.get(target_id, ())
                    if target.zone_name == source.zone_name
                    and target.start_frame >= source.start_frame
                ]
                if not compatible:
                    continue
                target = min(compatible, key=lambda item: item.start_frame)
                matches.append(
                    {
                        "from_track_id": source_id,
                        "to_track_id": target_id,
                        "zone_name": source.zone_name,
                        "from_incident_id": source.incident_id,
                        "to_incident_id": target.incident_id,
                        "heuristic": "track_fragmentation_with_same_zone_entry",
                    }
                )
                break
    summary = tracking_artifact.get("summary")
    if isinstance(summary, dict):
        summary["probable_fragmented_zone_reentry_count"] = len(matches)
    tracking_artifact["probable_fragmented_zone_reentries"] = matches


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
    ppe_detector: Detector,
    ppe_pipeline: WorkerCropPPEPipeline | None,
    person_pipeline: PersonDetectionPipeline,
    tracker: Tracker,
    max_frames: int | None,
    synthetic: bool,
    diagnostics: DiagnosticsOptions,
    annotation_mode: AnnotationMode,
    operator_config: Mapping[str, Any],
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
            "object_detection": _detector_effective_config(detector),
            "ppe_detection": {
                **_detector_effective_config(ppe_detector),
                "pipeline": _ppe_pipeline_effective_config(ppe_pipeline),
            },
            "person_detection": person_pipeline.config.as_dict(),
            "tracker": tracker.name,
            "synthetic": synthetic,
            "detection_diagnostics": {
                "enabled": diagnostics.enabled,
                "selected_frames": sorted(diagnostics.selected_frames),
                "every_n_frames": diagnostics.every_n_frames,
                "max_records": diagnostics.max_records,
            },
            "operator_runtime": {
                **dict(operator_config),
                "annotations": {
                    **dict(operator_config.get("annotations", {})),
                    "mode": annotation_mode.value,
                },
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
    incidents: int,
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
                f"incidents={incidents}",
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
    parser.add_argument("--incidents", type=Path)
    parser.add_argument("--tracking-diagnostics", type=Path)
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--video-id")
    parser.add_argument("--detector", choices=("mock", "yolo", "yolo_world", "yolo_custom"))
    parser.add_argument("--tracker", choices=("simple_iou", "iou", "bytetrack"))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--person-preset", choices=("fast", "balanced", "accuracy"))
    parser.add_argument("--person-confidence", type=float)
    parser.add_argument("--person-image-size", type=int)
    parser.add_argument("--camera-profile", choices=("none", "mendeley_te7"))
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
    parser.add_argument(
        "--annotation-mode",
        choices=(AnnotationMode.OPERATOR.value, AnnotationMode.DIAGNOSTIC.value),
    )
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
        incidents_path=paths["incidents_path"],
        tracking_diagnostics_path=paths["tracking_diagnostics_path"],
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
        camera_profile=(None if args.camera_profile == "none" else args.camera_profile),
        enable_tiled_person_detection=args.enable_tiled_person_detection,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
        enable_detection_diagnostics=args.enable_detection_diagnostics,
        diagnostic_frame=args.diagnostic_frame,
        diagnostic_every_n=args.diagnostic_every_n,
        diagnostics_max_records=args.diagnostics_max_records,
        annotation_mode=args.annotation_mode,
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
            "incidents_path": args.incidents or run_dir / "incidents.json",
            "tracking_diagnostics_path": args.tracking_diagnostics
            or run_dir / "tracking_diagnostics.json",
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
        "incidents_path": args.incidents,
        "tracking_diagnostics_path": args.tracking_diagnostics,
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
