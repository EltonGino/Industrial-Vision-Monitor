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
  -> fused people -> tracker               |
  -> track lifecycle -> padded crops      |
  -> pinned PPE specialist -> canonical   |
  -> PPE association                      |
  YOLO-World vehicles -> canonical        |
  -> observation/conclusion state         |
  -> safety-rule transitions -> incidents |
  -> annotation + screenshots + metrics   |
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
- `src/tracking`: track contract, maintained ByteTrack adapter, deterministic simple-IoU tracker, path histories, application-level tentative/confirmed/expired lifecycle management, and bounded anonymous continuity diagnostics.
- `src/ppe`: confirmed-track worker-crop inference, full-frame coordinate mapping/fusion, worker profile schema, global one-to-one PPE association, current-observation reasons, persistent track conclusions, evidence statistics, staleness, resolution/reopen transitions, and track finalization.
- `src/rules`: stateful restricted occupancy/dwell and start/resolution lifecycles for congestion and worker/vehicle proximity.
- `src/incidents`: deterministic grouping of compatible raw rule/PPE transitions into operator-facing active/resolved/closed episodes while retaining raw event IDs.
- `src/operator`: strict loading of incident, tracking-diagnostic, and annotation presentation defaults from `configs/operator.yaml`.
- `src/events`: event schema and JSON exporters.
- `src/diagnostics`: bounded aggregate and sampled detection/tracking diagnostics.
- `src/evaluation`: versioned manual person/PPE annotations, camera/session and source-hash split guards, deterministic worker/evidence matching, per-item abstention/ownership metrics, comparison reports, and controlled detector ablations.
- `src/training`: dry-run-first PPE dataset export and guarded Ultralytics transfer learning with exact taxonomy, local output confinement, authorization gates, hashes, and training manifests.
- `src/video`: input validation, composite frame loop, annotations, screenshots, run metadata, artifacts, and CLI.
- `src/video/synthetic_scene.py`: visible versioned demo scene aligned with the deterministic mock detections.
- `src/analytics`: processing, event, severity, worker, and PPE metrics.
- `src/storage`: safe local repository, run lifecycle, atomic JSON writes, upload limits, and path validation.
- `apps/api`: upload/status/result/media HTTP interface.
- `apps/web`: upload controls, polling, result loading, filtering, playback, and run-state UI.

## Backend selection

Detector and tracker selection is explicit; dependency or inference failures are not silently replaced with mock output.

| Purpose                   | Detector composition                                                        | Tracker      |
| ------------------------- | --------------------------------------------------------------------------- | ------------ |
| Real baseline             | `yolo`: person preset + `ppe_specialist` + `yolo_world` vehicle/object path | `bytetrack`  |
| Local custom weights      | `yolo_custom` (CLI/config only, disabled by default)                        | `bytetrack`  |
| Validated local PPE model | `ppe_local_finetuned` (PPE slot only, disabled by default)                  | `bytetrack`  |
| Deterministic development | `mock`                                                                      | `simple_iou` |

The API accepts `mock` or `yolo`. `yolo` selects the composite real path: a dedicated person profile from the requested preset, the configured PPE-specialist profile, and the YOLO-World vehicle/object profile. It accepts `simple_iou`, `iou`, or `bytetrack`. The CLI additionally exposes named YOLO profiles; `yolo_custom` remains a deliberately separate operator-supplied path. Fine-tuning writes an isolated artifact and manifest; it never selects the disabled `ppe_local_finetuned` profile or copies weights into `models/`.

## Separate person, PPE, and object flow

Real inference uses three model-facing responsibilities:

1. A dedicated closed-vocabulary person profile runs the selected person preset. Its output is restricted to `person` and has its own confidence, input size, crop strategy, and NMS setting.
2. After lifecycle confirmation, the pinned [SafeSight construction-PPE specialist](https://huggingface.co/killuminati1/construction-ppe-yolov8) runs at 896 input on person crops padded `20%` on every side. It produces canonical positive and explicit-negative evidence for helmet, vest, gloves, boots, and goggles. Full-frame PPE inference is disabled by default but remains available for controlled comparison. PPE output is mapped back to frame coordinates and is never sent to the tracker.
3. YOLO-World produces canonical vehicle/forklift detections for proximity rules. Its PPE prompts are not used as the normal real run's PPE evidence.
4. Person fragments touching an internal tile boundary are discarded while true frame-edge boxes remain valid. Retained full-frame, tile, and ROI boxes are mapped into full-frame coordinates. Optional camera-profile fixture exclusions are applied before deterministic person-only IoU and containment suppression keeps the strongest geometry/confidence and merges source provenance instead of averaging boxes.
5. Only fused dedicated-person boxes are sent to the tracker. PPE and vehicle detections remain available to their downstream association and rule paths.

This separation lets small-worker settings change without lowering PPE or vehicle thresholds. The mock development path remains deterministic and does not become real inference when person settings are selected.

The operator presets are:

| Preset     | Person model | Full-frame input / threshold | Additional passes                                      |
| ---------- | ------------ | ---------------------------- | ------------------------------------------------------ |
| `fast`     | `yolo11n.pt` | 640 / `0.25`                 | None; configured ROIs are disabled by default          |
| `balanced` | `yolo11s.pt` | 960 / `0.18`                 | Configured ROIs, when present; no tiles by default     |
| `accuracy` | `yolo11m.pt` | 1280 / `0.12`                | 640-pixel tiles at `0.20` overlap plus configured ROIs |

`balanced` is the default. `baseline` is a fourth evaluation control using the legacy `yolov8s-world.pt` path, 640 input, `0.50` person confidence, and no tile/ROI passes; it is intentionally absent from API, dashboard, and processing-CLI choices.

Tiles cover the full frame in deterministic row-major order, overlap as configured, and force border coverage. They can make a small person occupy more input pixels after resize, at the cost of extra inference and boundary/duplicate candidates. Rectangle or polygon ROIs provide a camera-specific alternative. Pixel ROI coordinates bind to a resolution; normalized `[0, 1]` coordinates scale by frame width/height but still bind to the viewpoint. Polygon pixels outside the configured shape are masked, and a mapped detection is retained only when its box center belongs to the polygon.

Camera profiles are a separate opt-in configuration layer. The checked-in `mendeley_te7` profile is tied to one fixed `te7` source view and suppresses person boxes substantially covered by either of two normalized hard-negative rectangles: one around a known upper-left machine fixture and one around a right-door glass reflection. Selecting no profile leaves all person candidates untouched. Because either exclusion rectangle can also hide a real worker after a crop, camera move, or resolution/view change, the profile must not be reused without fresh review.

## API run lifecycle

1. The API validates the filename extension and streams the upload to a server-generated directory with a byte limit.
2. The repository creates a run with `queued` status and immutable input metadata.
3. An in-process FastAPI background task transitions it to `processing`.
4. The pipeline processes the uploaded video and writes isolated artifacts.
5. The repository marks a new run `completed` only after required event, worker, metric, and incident JSON artifacts exist. Any exception is recorded as `failed` with an actionable error.
6. The dashboard polls the run summary, then loads the raw events, grouped incidents, worker profiles, metrics, diagnostics, screenshots, and annotated video after completion.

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
├── incidents.json
├── workers.json
├── metrics.json
├── tracking_diagnostics.json  # default; omitted when operator config disables it
├── detection_diagnostics.json  # optional
├── logs/processing.log
└── screenshots/{event_id}.jpg
```

Run IDs are generated by the server. Client-provided paths are never joined into repository storage paths. JSON status writes are atomic, uploads are streamed through a temporary file, and artifact names come from a fixed allowlist. `events.json` remains the raw chronological audit record. `incidents.json` is a derived, versioned grouping and records both `raw_event_count` and each incident's contributing `raw_event_ids`; incident totals must never be substituted for raw event totals.

The CLI uses the same pipeline but does not create API lifecycle state. A CLI `--run-dir` is therefore not automatically discoverable through API routes.

When enabled, `detection_diagnostics.json` contains all-frame aggregate counts/timings plus only the selected or cadence-matched detailed frames. The default maximum is 100 detailed records and excess matches are counted as dropped, so diagnostics memory and artifact growth are bounded. Records distinguish raw/accepted/rejected/fused person detections and tentative/confirmed/expired tracks when the selected detector can expose those details. Internal tile-boundary, camera-exclusion, and containment rejections retain their reason and geometry metadata. Diagnostics describe pipeline behavior; they are not ground truth and are not an accuracy report.

With the checked-in operator config, `tracking_diagnostics.json` records one compact entry per tracker ID and at most 100 probable-fragmentation candidates. It reports lifecycle counts, peak confirmed tracks visible, confirmed-track durations, short confirmed tracks (12 frames or fewer), and anonymous temporal/spatial continuity candidates. Candidate matching uses a maximum 20-frame gap and a maximum center distance equal to `0.20` of the frame diagonal. It can additionally flag candidate pairs associated with repeated entry into the same named zone. These are review heuristics only: profiles are not merged, no person is re-identified, and `identity_switches` is `null` because no identity ground truth exists.

## Data flow inside one frame

1. Decode a frame and run the dedicated person full-frame pass and any preset/configured tile or ROI passes.
2. Reject detections below the person threshold and internal tile-edge fragments, map retained crop boxes to the full frame, apply any selected camera-profile fixture exclusions, and fuse IoU or strongly contained person candidates.
3. Run YOLO-World for vehicles/forklifts, send fused people to the selected tracker, and apply one lifecycle contract independent of tracker backend.
4. Keep new IDs tentative until they receive four observations inside a sliding ten-frame interval. Sparse observations age out without permanently rejecting a still-visible ID. An ID becomes terminally expired only after exceeding the configured absence allowance.
5. For confirmed tracks only, extract 20%-padded person crops, run the PPE specialist at 896 input, reject unsafe crop-boundary negative evidence, and map accepted boxes back into full-frame coordinates. Full-frame PPE inference is off by default.
6. Globally assign positive and explicit-negative PPE detections independently to expected worker regions without reusing a detection. Record a frame-level `current_observation` with an explicit reason. If both polarities match one worker/item in the same frame, retain the supporting evidence but report `unknown`; detector silence is also unevaluable `unknown`.
7. Update the separate persistent `track_conclusion`. Initial present confirmation uses three evaluable positives in the latest five and the configured `0.75` present ratio. Missing confirmation uses at least eight evaluable observations, six missing observations, and a `0.70` missing ratio in the latest fifteen, after the visibility gate. Sustained present resolution requires eight present observations with a `0.75` ratio in the latest thirty. Unknown evidence neither confirms absence nor resolves a prior missing conclusion; it marks a preserved conclusion stale after the configured frame/second grace.
8. Evaluate zone, dwell, congestion, and vehicle-proximity rules on confirmed tracks. Zone occupancy survives tolerated missing-track frames and resolves only when the worker is visibly outside or the lifecycle expires the track. Congestion and proximity emit one start and one explicit resolution per episode rather than repeated cooldown alerts.
9. Convert recognized PPE/rule transitions into deterministic incidents keyed by rule plus worker/item/zone/vehicle context. Missing-PPE incidents remain active through unknown evidence and, by default, through track expiry; sustained present evidence resolves them, and a later confirmed missing transition opens a new incident.
10. Draw the selected annotation mode. Operator mode draws confirmed worker conclusions with bounded labels; diagnostic mode can expose current observation versus conclusion, evidence counts, paths, tentative tracks, and additional detections. Annotation density is independent of whether bounded detection-diagnostic collection is enabled.
11. Write the annotated frame and one screenshot for each alert or resolution event on that frame, then retain the event IDs in any grouped incident.

At end of stream, the pipeline finalizes track conclusions without deleting their last confirmed state, groups incidents, attaches incident and tracking references to worker profiles, and exports events, incidents, workers, metrics, input metadata, tracking diagnostics, a completion log, and the optional bounded detection diagnostics. Normal processing-completion finalization preserves the final actual current observation and its reason, records `processing_completed`, and does not itself mark a freshly verified conclusion stale. A track that expired during processing retains its last confirmed conclusion as stale and records `track_expired`. By default an active missing-PPE incident is marked active at track end rather than silently resolved. Metrics report both cumulative confirmed tracker IDs and the maximum confirmed tracks visible in one frame; neither is unique-person re-identification.

Tentative tracks can be visible in diagnostic annotations but cannot create a worker-detected, missing-PPE, zone, congestion, dwell, or proximity alert. Expired IDs are terminal for one processing run, preventing a tracker-local ID reuse from silently attaching a new worker to old application state.

## Configuration boundaries

- `configs/app.yaml` declares local path/default conventions and controls API metadata and the upload limit.
- `configs/detection.yaml` controls dedicated person, PPE-specialist, and YOLO-World profiles; prompts/weights; canonical class thresholds; person presets/ROIs; camera fixture exclusions; fusion settings; and tracking parameters.
- `configs/ppe_rules.yaml` controls PPE requirements, association thresholds, and `ppe_track_conclusions` confirmation, unknown-grace, resolution, and track-end behavior.
- `configs/zones.yaml` controls camera-coordinate polygons and proximity thresholds.
- `configs/operator.yaml` controls incident merge and representative-screenshot limits, tracking-diagnostic thresholds/caps, and operator/diagnostic annotation presentation.
- `configs/evaluation.yaml` controls person/PPE manifest/report paths, matching thresholds, comparison images, and named one-factor benchmark variants.
- `configs/ppe_training.yaml` controls the reviewed dataset YAML, pinned transfer starting point, local run directory, and training parameters; commands still require explicit authorization flags before copying data or training.

Person ROIs, camera fixture exclusions, zone polygons, and proximity settings are camera-specific. Normalized geometry adapts to resolution changes only; it does not calibrate a new viewpoint. Pixel coordinates, polygons, and pixel-distance thresholds copied between resolutions or cameras are not transformed or calibrated automatically.

The checked-in PPE class thresholds are inherited from the specialist profile: `0.35` for seven classes, `0.45` for positive vest, and `0.65` for positive gloves and `no_vest`. The PPE pipeline does not apply a global confidence override. The model, 896 input, 20% crop padding, association geometry, temporal windows, and these class thresholds are TE7 calibration starting points, not validated guarantees for another clip or camera.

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

Run-time API/CLI person overrides are deliberately narrow: preset, confidence, person input size, tile enablement, tile size, overlap, and a named `camera_profile`. ROI and fixture geometry stay in reviewed configuration rather than multipart form data. Omitting the camera profile applies no fixture exclusion; choosing `mendeley_te7` applies only that named profile's checked-in geometry. Omitting another override inherits the preset, while an explicit false tile option disables preset tiling.

The checked-in ByteTrack activation and high-confidence spawn floors are both `0.20` and remain independent from the lower detector thresholds. Detections below `0.20` remain available for ByteTrack's second-stage association with an established trajectory, but unmatched low-confidence boxes cannot seed new IDs. Application confirmation then requires four observations inside a sliding ten-frame interval. These guards reduce transient false profiles while preserving low-confidence continuation; they do not eliminate persistent model false positives or identity fragmentation.

All frame-count thresholds depend on source FPS and clip length. Short or frame-limited videos may end before track confirmation, missing confirmation, sustained-present resolution, dwell, or staleness gates can complete. Such a run can truthfully contain no incident or an unresolved/stale conclusion; that output does not establish safe behavior. Camera rules, diagnostic thresholds, and incident merge windows are starting points that require representative per-camera calibration.

## Evaluation and training boundary

Runtime metrics and diagnostics describe processing behavior, not correctness. Ground-truth comparison is a separate offline path under `src/evaluation`. Person evaluation measures person boxes and preset cost. PPE evaluation instead converts manually reviewed worker boxes to confirmed track-shaped inputs, runs the production worker-crop detector and body-region associator, and scores fused evidence plus `present`/`missing`/`unknown` states. This deliberately isolates PPE recognition and ownership from person detection, ByteTrack, temporal smoothing, and safety alerts.

Both paths refuse unreviewed selected frames. PPE manifests additionally keep each `group_id`, source path, and source SHA-256 in one train/validation/test split. Named resolution, padding, and threshold overrides are deep-copied in memory and never rewrite the production detector configuration. Test evaluation permits one explicitly selected variant. Reports record the effective configuration and a deterministic hash. See [Person detection evaluation](evaluation.md) and [PPE evaluation and fine-tuning](ppe_evaluation.md).

Training is a separate guarded path under `src/training`. The exporter accepts only complete manual evidence, never manufactures `no_*` labels from silence, and writes empty label files only for reviewed worker-free backgrounds. Training and data export are dry runs by default and require different authorization acknowledgements for actual execution. Successful training writes a manifest and hashed `best.pt`; it never promotes a model into the runtime configuration automatically.

## Deployment boundary

The current service is designed for one local Uvicorn process. Background work is in-process and is not durable across service restarts. The repository lock is process-local, there is no authentication, and there is no workload scheduler. A multi-user or production deployment needs a durable queue, shared transactional storage, authentication/authorization, quotas, retention/deletion controls, observability, and validated model/hardware capacity.

## Future Evolution — Live Safety Operations

This is a deferred architecture, not a description of current functionality:

```text
RTSP/IP camera feed
→ continuous low-latency inference
→ persistent anonymous worker tracks
→ PPE and safety incident state
→ alert dispatcher
→ supervisor/worker notification application
→ acknowledgement
→ escalation
→ incident audit trail
```

A production design would need reconnect and camera-health handling, bounded low-latency queues,
offline delivery, durable acknowledgement, assignment/escalation policy, multi-camera tenancy,
retention/deletion policy, access controls, audit logs, model/config rollout monitoring, and
calibrated real-world proximity. Privacy, labor/workplace policy, false positives, false negatives,
notification fatigue, connectivity failures, acknowledgement reliability, human review, and
incident correction would be first-class design inputs. Tracking would remain anonymous: no
biometric identification, named-worker inference, or automatic disciplinary decisions.
