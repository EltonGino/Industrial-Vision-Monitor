# Architecture

## System overview

```text
Browser / API client
        |
        | multipart upload + backend choices
        v
FastAPI run service ----------------------+
        |                                 |
        | queued / processing / terminal  | status polling
        v                                 |
Video pipeline                            |
  dedicated person passes -> NMS          |
  -> PPE/object detector -> canonical      |
  -> fused people -> tracker               |
  -> track lifecycle -> PPE association   |
  -> temporal smoothing -> safety rules   |
  -> annotation + screenshots + metrics  |
        |                                 |
        v                                 |
Local per-run repository -----------------+
        |
        v
React dashboard / JSON and media endpoints
```

The application is local-first. It does not require a database, cloud service, paid API, or `.env` file for the checked-in development path.

## Components

- `src/detection`: shared detection contract, deterministic mock detector, lazy Ultralytics adapter, config-driven factory, dedicated person presets, full-frame/tile/ROI geometry, and deterministic fusion.
- `src/tracking`: track contract, maintained ByteTrack adapter, deterministic simple-IoU tracker, path histories, and application-level tentative/confirmed/expired lifecycle management.
- `src/ppe`: worker profile schema, global one-to-one PPE association, visibility handling, and temporal smoothing.
- `src/rules`: stateful restricted-entry, dwell, congestion, and worker/vehicle proximity rules.
- `src/events`: event schema and JSON exporters.
- `src/diagnostics`: bounded aggregate and sampled detection/tracking diagnostics.
- `src/evaluation`: versioned manual person annotations, deterministic IoU matching, count metrics, reporting, comparison images, and preset benchmarks.
- `src/video`: input validation, composite frame loop, annotations, screenshots, run metadata, artifacts, and CLI.
- `src/video/synthetic_scene.py`: visible versioned demo scene aligned with the deterministic mock detections.
- `src/analytics`: processing, event, severity, worker, and PPE metrics.
- `src/storage`: safe local repository, run lifecycle, atomic JSON writes, upload limits, and path validation.
- `apps/api`: upload/status/result/media HTTP interface.
- `apps/web`: upload controls, polling, result loading, filtering, playback, and run-state UI.

## Backend selection

Detector and tracker selection is explicit; dependency or inference failures are not silently replaced with mock output.

| Purpose                   | Detector                                             | Tracker      |
| ------------------------- | ---------------------------------------------------- | ------------ |
| Real baseline             | `yolo` / `yolo_world`                                | `bytetrack`  |
| Local custom weights      | `yolo_custom` (CLI/config only, disabled by default) | `bytetrack`  |
| Deterministic development | `mock`                                               | `simple_iou` |

The API accepts `mock` or `yolo`; `yolo` maps to the `yolo_world` profile. It accepts `simple_iou`, `iou`, or `bytetrack`. The CLI additionally exposes named YOLO profiles.

## Separate person and PPE/object flow

Real inference uses two model-facing responsibilities:

1. A dedicated closed-vocabulary person profile runs the selected person preset. Its output is restricted to `person` and has its own confidence, input size, crop strategy, and NMS setting.
2. Person fragments touching an internal tile boundary are discarded while true frame-edge boxes remain valid. Retained full-frame, tile, and ROI boxes are mapped into full-frame coordinates. Deterministic person-only IoU and containment suppression keeps the strongest geometry/confidence and merges source provenance instead of averaging boxes.
3. The selected generic detector then produces canonical PPE and vehicle/object detections using the per-class thresholds in `configs/detection.yaml`.
4. Only fused dedicated-person boxes are sent to the tracker. Non-person detections remain available for PPE association and vehicle rules. When one detector invocation already contains the complete person and object output, the pipeline reuses it instead of repeating inference.

This separation lets small-worker settings change without lowering helmet, vest, glove, boot, goggle, or vehicle thresholds. The mock development path remains deterministic and does not become real inference when person settings are selected.

The operator presets are:

| Preset     | Person model | Full-frame input / threshold | Additional passes                                      |
| ---------- | ------------ | ---------------------------- | ------------------------------------------------------ |
| `fast`     | `yolo11n.pt` | 640 / `0.25`                 | None; configured ROIs are disabled by default          |
| `balanced` | `yolo11s.pt` | 960 / `0.18`                 | Configured ROIs, when present; no tiles by default     |
| `accuracy` | `yolo11m.pt` | 1280 / `0.12`                | 640-pixel tiles at `0.20` overlap plus configured ROIs |

`balanced` is the default. `baseline` is a fourth evaluation control using the legacy `yolov8s-world.pt` path, 640 input, `0.50` person confidence, and no tile/ROI passes; it is intentionally absent from API, dashboard, and processing-CLI choices.

Tiles cover the full frame in deterministic row-major order, overlap as configured, and force border coverage. They can make a small person occupy more input pixels after resize, at the cost of extra inference and boundary/duplicate candidates. Rectangle or polygon ROIs provide a camera-specific alternative. Pixel ROI coordinates bind to a resolution; normalized `[0, 1]` coordinates scale by frame width/height but still bind to the viewpoint. Polygon pixels outside the configured shape are masked, and a mapped detection is retained only when its box center belongs to the polygon.

## API run lifecycle

1. The API validates the filename extension and streams the upload to a server-generated directory with a byte limit.
2. The repository creates a run with `queued` status and immutable input metadata.
3. An in-process FastAPI background task transitions it to `processing`.
4. The pipeline processes the uploaded video and writes isolated artifacts.
5. The repository marks the run `completed` only after required JSON artifacts exist. Any exception is recorded as `failed` with an actionable error.
6. The dashboard polls the run summary, then loads all result endpoints after completion.

Terminal states are immutable. Result endpoints return `409 Conflict` until a run is complete rather than returning sample-shaped data.

## Storage contract

```text
data/raw/uploads/{video_id}/
└── {video_id}.{source_extension}

data/processed/runs/{video_id}/
├── status.json
├── input_metadata.json
├── annotated_video.mp4
├── events.json
├── workers.json
├── metrics.json
├── detection_diagnostics.json  # optional
├── logs/processing.log
└── screenshots/{event_id}.jpg
```

Run IDs are generated by the server. Client-provided paths are never joined into repository storage paths. JSON status writes are atomic, uploads are streamed through a temporary file, and artifact names come from a fixed allowlist.

The CLI uses the same pipeline but does not create API lifecycle state. A CLI `--run-dir` is therefore not automatically discoverable through API routes.

When enabled, `detection_diagnostics.json` contains all-frame aggregate counts/timings plus only the selected or cadence-matched detailed frames. The default maximum is 100 detailed records and excess matches are counted as dropped, so diagnostics memory and artifact growth are bounded. Records distinguish raw/accepted/rejected/fused person detections and tentative/confirmed/expired tracks when the selected detector can expose those details. Internal tile-boundary and containment rejections retain their reason and geometry metadata. Diagnostics describe pipeline behavior; they are not ground truth and are not an accuracy report.

## Data flow inside one frame

1. Decode a frame and run the dedicated person full-frame pass and any preset/configured tile or ROI passes.
2. Reject internal tile-edge fragments, map retained crop boxes to the full frame, apply the person threshold, and fuse IoU or strongly contained person candidates.
3. Run the PPE/object detector after person fusion, reusing a complete compatible full-frame result when safe.
4. Send fused people to the selected tracker, then apply one lifecycle contract independent of tracker backend.
5. Keep new IDs tentative until they receive four observations within the ten-frame confirmation window. Confirmed IDs are the only tracks sent to worker profiles, PPE smoothing, and safety rules. Missing/stale or unconfirmed IDs eventually become terminal expired tracks.
6. Globally assign PPE detections to expected regions of confirmed worker boxes.
7. Update per-worker histories and emit missing-PPE alerts only after persistence gates.
8. Evaluate zone, congestion, dwell, and vehicle-proximity rules on confirmed tracks.
9. Draw tracks, PPE state, zones, vehicles, paths, diagnostics labels, and processing FPS as enabled.
10. Write the annotated frame and one screenshot for each alert event on that frame.

At end of stream, the pipeline exports worker profiles, events, metrics, input metadata, a completion log, and the optional bounded diagnostics artifact. Metrics report both cumulative confirmed tracker IDs and the maximum confirmed tracks visible in one frame; neither is unique-person re-identification.

Tentative tracks can be visible in diagnostic annotations but cannot create a worker-detected, missing-PPE, zone, congestion, dwell, or proximity alert. Expired IDs are terminal for one processing run, preventing a tracker-local ID reuse from silently attaching a new worker to old application state.

## Configuration boundaries

- `configs/app.yaml` declares local path/default conventions and controls API metadata and the upload limit.
- `configs/detection.yaml` controls generic and dedicated person profiles, prompts/weights, canonical class thresholds, person presets/ROIs, fusion settings, and tracking parameters.
- `configs/ppe_rules.yaml` controls PPE requirements and temporal gates.
- `configs/zones.yaml` controls camera-coordinate polygons and proximity thresholds.
- `configs/evaluation.yaml` controls manual manifest/report paths, person matching/size thresholds, comparison images, and benchmark defaults.

Person ROIs, zone polygons, and proximity settings are camera-specific. Normalized ROIs adapt to resolution changes only; they do not calibrate a new viewpoint. Pixel coordinates, polygons, and pixel-distance thresholds copied between resolutions or cameras are not transformed or calibrated automatically.

For example, ROI entries under `detection.person_pipeline` use either normalized or pixel coordinates:

```yaml
person_pipeline:
  presets:
    balanced:
      roi_enabled: true
  rois:
    - name: distant_loading_bay
      shape: rectangle
      coordinate_mode: normalized
      coordinates: [0.55, 0.10, 0.98, 0.62]
      image_size: 1280
      confidence_threshold: 0.15
    - name: fixed_walkway
      shape: polygon
      coordinate_mode: pixel
      coordinates: [[80, 220], [740, 180], [910, 690], [30, 690]]
```

Normalized rectangle values must remain in `[0, 1]`; pixel polygons should be recorded with the expected camera resolution. An ROI can override person input size and confidence. Disabled entries are skipped; enabled empty, collapsed, or out-of-frame geometry fails instead of silently becoming the full frame.

Run-time API/CLI person overrides are deliberately narrow: preset, confidence, person input size, tile enablement, tile size, and overlap. ROI geometry stays in reviewed configuration rather than multipart form data. Omitting an override inherits the preset; an explicit false tile option disables preset tiling.

The checked-in ByteTrack activation and high-confidence spawn floors are both `0.20` and remain independent from the lower detector thresholds. Detections below `0.20` remain available for ByteTrack's second-stage association with an established trajectory, but unmatched low-confidence boxes cannot seed new IDs. Application confirmation then requires four observations within ten frames. These guards reduce transient false profiles while preserving low-confidence continuation; they do not eliminate persistent model false positives or identity fragmentation.

## Evaluation boundary

The runtime metrics and diagnostics describe processing behavior, not correctness. Ground-truth comparison is a separate offline path under `src/evaluation` and the three `scripts/*person*` entry points. Accuracy evaluation refuses draft annotations before constructing the detector. Preset benchmarking times `detect()` calls only and may use drafts for speed, but only complete manual annotations contribute precision/recall/F1. See [Person detection evaluation](evaluation.md).

## Deployment boundary

The current service is designed for one local Uvicorn process. Background work is in-process and is not durable across service restarts. The repository lock is process-local, there is no authentication, and there is no workload scheduler. A multi-user or production deployment needs a durable queue, shared transactional storage, authentication/authorization, quotas, retention/deletion controls, observability, and validated model/hardware capacity.
