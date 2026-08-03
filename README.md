# Industrial Vision Monitor

Industrial Vision Monitor is a local-first video analytics application for industrial safety review. It combines person and PPE detection, worker tracking, worker-level PPE profiles, restricted-zone and proximity rules, annotated video, event screenshots, a FastAPI service, and a React dashboard.

The implementation is ready for the next QA phase. It has automated checks and deterministic development backends, but it has not yet been benchmarked or approved for real safety decisions.

## What is implemented

- Multipart video upload with a unique, isolated run for every request.
- Truthful `queued` → `processing` → `completed`/`failed` status reporting.
- A composite real-inference path: dedicated closed-vocabulary person models, a separately pinned PPE-specialist model, and YOLO-World for vehicle/object detections.
- A dedicated person-detection path with `fast`, `balanced`, and `accuracy` presets, optional camera ROIs and overlapping tiles, deterministic person-box fusion, and opt-in camera fixture exclusions.
- Roboflow ByteTrack integration for worker IDs and track histories.
- Tentative, confirmed, and expired track lifecycle states; only confirmed tracks feed worker profiles and safety alerts. Low-confidence boxes can continue an established ByteTrack trajectory but cannot create a new ID by themselves.
- Explicit deterministic `mock` detector and `simple_iou` tracker plus a visible, animated industrial scene for offline development.
- One-to-one PPE-to-worker association from padded confirmed-track crops, explicit negative evidence for all five PPE items, and separate frame observations and persistent track conclusions. A real detector's silence and same-frame contradictory evidence remain `unknown`; neither is proof that PPE is missing.
- Explicit PPE conclusion transitions for confirmation, staleness, sustained-present resolution, reopening, and track finalization. A confirmed missing conclusion remains active through unknown evidence and, by default, through track expiry until contradictory evidence resolves it.
- Lifecycle-based missing-PPE, restricted-zone occupancy/dwell, congestion, and worker/vehicle proximity incidents. The original transition events remain the immutable audit layer; incidents group compatible events for operator review.
- Operator and diagnostic annotation modes, annotated MP4, JSON metrics/events/workers/incidents/tracking diagnostics, event screenshots, processing logs, and optional bounded detection diagnostics.
- Separate cumulative confirmed track-ID, profile, peak-visible-track, duration, short-track, and probable-fragmentation diagnostics. These are anonymous tracker-trajectory measures, never biometric or unique-person identification.
- Interactive upload, person-preset and advanced controls, status polling, metrics, worker PPE cards, alerts, timeline, screenshots, and video playback in the dashboard.
- Draft-safe person and worker-level PPE frame extraction; split/hash leakage guards; person-box, PPE-state, evidence, and ownership metrics; controlled PPE ablations; and guarded local fine-tuning/export commands for the QA phase.

## Safety boundary

This software is decision support, not a certified safety system. A trained person must review alerts and original footage. Do not use it for face recognition, biometric identification, automated discipline, productivity scoring, or unattended safety enforcement. See [Ethics](docs/ethics.md) and [Model card](docs/model_card.md).

## Requirements

- Python 3.10 or newer
- A current Node.js LTS release with `npm`
- Network access and enough disk space for first-time YOLO model or dataset downloads
- An OpenCV build with H.264/AVC encoding support (verified by the included writer test)

CPU-only processing works but real inference can be slow. A supported accelerator is optional.

## Setup

From the repository root:

```bash
make setup
make verify
```

`make setup` creates `.venv`, installs the pinned Python requirements, and runs `npm ci` for the dashboard.

## Run the application

Start the API in one terminal:

```bash
make run-api
```

Start the dashboard in another:

```bash
make run-web
```

Open `http://127.0.0.1:5173`. The dashboard initially selects YOLO + ByteTrack. The first real run may download the selected person weights, `yolov8s-world.pt`, and the pinned PPE-specialist weights. For a fast, repeatable offline run, select **Synthetic demo detector** + **Simple IoU tracker**; the UI labels this as synthetic test data.

The API is at `http://127.0.0.1:8000`, and its interactive schema is at `http://127.0.0.1:8000/docs`.

## Process the generated sample from the CLI

```bash
make process-sample
```

This creates or upgrades `data/raw/sample.mp4` to the current version and processes it with the explicit mock/simple-IoU development path. The video visibly shows two stylized workers, their PPE, safety zones, and a moving forklift; it is synthetic contract data, not real inference footage. Artifacts are written to:

```text
data/processed/cli_runs/sample/
├── annotated_video.mp4
├── events.json
├── incidents.json
├── input_metadata.json
├── metrics.json
├── tracking_diagnostics.json  # written when enabled in configs/operator.yaml
├── workers.json
├── detection_diagnostics.json  # only when enabled
├── logs/processing.log
└── screenshots/*.jpg
```

CLI run directories are not registered as API runs. To review a run in the dashboard, upload the video through the dashboard or API.

For a real CLI run:

```bash
.venv/bin/python -m src.video.process_video \
  --input path/to/video.mp4 \
  --run-dir data/processed/cli_runs/my_run \
  --video-id my_run \
  --detector yolo \
  --tracker bytetrack \
  --person-preset balanced \
  --annotation-mode operator
```

Omit `--max-frames` to process the entire readable video. Missing or unreadable input fails explicitly; the pipeline never substitutes synthetic frames unless `--synthetic` is passed.

The person controls can override a preset for one run. For example, this enables tiled inference and retains diagnostics for selected frames and every 100th frame, capped at 50 detailed records:

```bash
.venv/bin/python -m src.video.process_video \
  --input path/to/video.mp4 \
  --run-dir data/processed/cli_runs/accuracy_check \
  --detector yolo \
  --tracker bytetrack \
  --person-preset accuracy \
  --enable-tiled-person-detection \
  --diagnostic-frame 0 \
  --diagnostic-frame 120 \
  --diagnostic-every-n 100 \
  --diagnostics-max-records 50 \
  --enable-detection-diagnostics \
  --annotation-mode operator
```

`--person-confidence` accepts `0`–`1`, `--person-image-size` accepts `320`–`4096`, `--tile-size` accepts `128`–`4096`, and `--tile-overlap` accepts `0`–`0.9`. Omit an option to inherit the preset. `--disable-tiled-person-detection` is an explicit false override. `--camera-profile mendeley_te7` enables the checked-in fixture/reflection exclusions only for the fixed `te7` camera view described below; leave it unset for every other view.

## Use the API directly

Submit a development run:

```bash
curl -sS -X POST http://127.0.0.1:8000/videos/process \
  -F 'file=@data/raw/sample.mp4' \
  -F 'detector=mock' \
  -F 'tracker=simple_iou' \
  -F 'max_frames=36' \
  -F 'person_preset=balanced' \
  -F 'enable_detection_diagnostics=true' \
  -F 'diagnostic_frame=12' \
  -F 'annotation_mode=operator'
```

The response contains a server-generated `video_id`. Poll `GET /videos/{video_id}` until it reaches a terminal status, then follow its result links. Full request and response details are in [API reference](docs/api.md).

For a completed API run, compare the raw transition log with grouped operator incidents:

```bash
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/events" > /tmp/ivm-events.json
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/incidents" > /tmp/ivm-incidents.json
.venv/bin/python -c 'import json; e=json.load(open("/tmp/ivm-events.json")); i=json.load(open("/tmp/ivm-incidents.json")); print({"raw_events": len(e["events"]), "incident_raw_event_count": i["raw_event_count"], "grouped_incidents": len(i["incidents"])})'
```

`raw_events` and `incident_raw_event_count` should agree for a new run. `grouped_incidents` is normally smaller because one incident can contain multiple start/update/resolution events; it is not a replacement audit count.

API uploads and results are isolated here:

```text
data/raw/uploads/{video_id}/
data/processed/runs/{video_id}/
```

## Configuration

- `configs/app.yaml`: service metadata, conventional local paths/default declarations, and upload limit.
- `configs/detection.yaml`: dedicated person, PPE-specialist, and YOLO-World object profiles; person presets/ROIs; camera fixture exclusions; weights, prompts, thresholds, and tracker profiles.
- `configs/ppe_rules.yaml`: required/optional PPE, per-frame association thresholds, and the `ppe_track_conclusions` confirmation, unknown-grace, resolution, and track-end policy.
- `configs/zones.yaml`: pixel-coordinate polygons, dwell/congestion rules, and proximity threshold.
- `configs/operator.yaml`: incident merge/representative limits, bounded anonymous tracking diagnostics, and operator/diagnostic annotation presentation.
- `configs/evaluation.yaml`: person/PPE annotation paths, metrics, split defaults, and one-factor benchmark variants.
- `configs/ppe_training.yaml`: guarded local transfer-learning source, output path, and training parameters.

When API form fields are omitted, active profiles in `configs/detection.yaml` select `mock` and `simple_iou`; the dedicated person path defaults to `balanced`. The dashboard sends the options selected in its controls. `detector=yolo` composes the selected dedicated person profile, the configured `ppe_specialist` profile, and the `yolo_world` vehicle/object path. Generic local custom weights are configured in `yolo_custom`. A reviewed model produced by the guarded PPE workflow has a separate disabled `ppe_local_finetuned` promotion target; neither profile is enabled or selected automatically.

| Person preset | Checked-in behavior                                                                                             | Intended starting point                          |
| ------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `fast`        | `yolo11n`, 640 input, `0.25` confidence, full frame only                                                        | Lowest-cost real baseline                        |
| `balanced`    | `yolo11s`, 960 input, `0.18` confidence, full frame plus configured ROIs                                        | Default speed/recall trade-off                   |
| `accuracy`    | `yolo11m`, 1280 input, `0.12` confidence, full frame plus 640-pixel tiles at `0.20` overlap and configured ROIs | Small/distant-worker investigation; highest cost |

Tiles and ROI crops can make a distant worker occupy more model-input pixels, but they add inference calls and can add false positives. The pipeline rejects person fragments clipped by internal tile boundaries, maps retained crop detections back to the full frame, and fuses IoU or strongly contained duplicates; improved accuracy is not guaranteed. A fourth `baseline` preset uses the legacy YOLO-World path at 640/`0.50` with full-frame inference for controlled evaluation; it is not an API, dashboard, or processing-CLI run choice.

ByteTrack uses a checked-in `0.20` new-track/high-confidence floor while lower preset detections remain available for second-stage association with an existing track. The application then requires four visible observations inside a sliding ten-frame interval before an ID can create profiles or alerts. Sparse observations age out without permanently rejecting a still-visible tentative ID. These are precision guards, not evidence that the remaining boxes or IDs are correct.

ROIs are configured per camera under `detection.person_pipeline.rois`. Pixel coordinates are tied to the calibrated resolution. Normalized coordinates in `[0, 1]` scale with frame width and height, but remain viewpoint-specific. Validate either form against representative footage before enabling alerts.

Named camera profiles are opt-in. The checked-in `mendeley_te7` profile is defined only for the fixed view in the Mendeley `te7` footage and masks two recurring hard negatives that the person model confused with workers: an upper-left machine fixture and a right-door glass reflection. With no profile selected, neither exclusion is applied. Selecting this profile for a different crop, resolution, or camera can hide a real person; review the diagnostics and original footage before use.

The default PPE specialist is the [SafeSight construction-PPE model](https://huggingface.co/killuminati1/construction-ppe-yolov8). It runs at 896 input on crops around confirmed worker tracks, with `20%` padding on every side; full-frame PPE inference is available for controlled comparisons but disabled by default. The specialist supplies positive and explicit-negative evidence for helmet, vest, gloves, boots, and goggles. Thresholds inherit from the specialist profile: `0.35` for seven classes, positive vest at `0.45`, and positive gloves plus `no_vest` at `0.65`; the PPE pipeline applies no global confidence override. An unmatched item remains a frame-level `unknown`, and positive plus negative evidence for the same worker/item in one frame produces `unknown` rather than choosing a side.

The stable track conclusion is separate from that current observation. With checked-in `ppe_track_conclusions` values, initial `present` requires at least three evaluable positive observations in the latest five and a present ratio of at least `0.75`. `missing` requires at least eight evaluable observations, six explicit missing observations, and a missing ratio of at least `0.70` in the latest fifteen, after 15 continuously visible frames. Resolving a confirmed missing conclusion requires at least eight evaluable present observations and a present ratio of at least `0.75` in the latest thirty. Unknown evidence does not resolve either state; after more than 45 frames or 2 seconds without verification, whichever limit is exceeded first, the preserved conclusion is marked stale. A later missing episode can reopen only after the missing gates pass again. These model, crop, association, and temporal settings are TE7 calibration starting points, not validated guarantees. Confidence scores are not calibrated probabilities.

`configs/operator.yaml` defaults `annotations.mode` to `operator`: the video shows confirmed worker boxes, zones, vehicles, and confirmed missing conclusions with bounded labels. It hides current-observation and unverified-item lines by default, shows track conclusions, and caps operator labels at three lines. “No confirmed violation” does not mean every PPE item was verified. `--annotation-mode diagnostic` exposes per-item current observation versus track conclusion, evidence counts, tentative tracks, paths, and additional detection detail; it does not by itself enable the separately bounded `detection_diagnostics.json` artifact.

The same file defaults incident merge gaps to 15 frames or 0.75 seconds and retains at most three representative screenshot event IDs per incident. Anonymous tracking diagnostics are enabled with a 12-frame short-track threshold, 20-frame/`0.20`-diagonal probable-fragment limits, and a 100-candidate output cap. These are bounded review and presentation defaults, not validated safety thresholds.

The real profiles load models lazily. The SafeSight file is resolved from `hf://killuminati1/construction-ppe-yolov8/best.pt` at revision `06ce70134a78f31881e2f9a223719d60a0a9a6a9` and verified against SHA-256 `31ef3ca04a17cf545f3fcfc64c4af8993a41d52ccc460e82aff01d5354603533` before Ultralytics loads it. Pinning makes the configured bytes reproducible; it does not validate accuracy, safety, training-data provenance, or licensing. The previous Hexmon model remains pinned only as the `ppe_specialist_legacy` QA baseline. Review network policy, disk usage, model provenance, and applicable terms before running or redistributing any weights; custom weights default to local-only with downloads disabled.

## Prepare person-detection QA

Extract frames as annotation drafts, manually add `xyxy` person boxes and mark reviewed entries complete, then evaluate and benchmark:

```bash
make extract-person-evaluation-frames \
  PERSON_EXTRACT_ARGS="--video path/to/video.mp4 --frame-index 0 --frame-index 120"

make evaluate-person-detection \
  PERSON_EVAL_ARGS="--preset balanced --comparison-images"

make benchmark-person-detection \
  PERSON_BENCHMARK_ARGS="--preset baseline --preset fast --preset balanced --preset accuracy --warmup-frames 1 --repetitions 3"
```

The extractor never invents annotations, and accuracy evaluation refuses draft frames. These reports describe only the selected, manually reviewed frames and current hardware/configuration. See [Person detection evaluation](docs/evaluation.md) before interpreting precision, recall, F1, size recall, or benchmark FPS.

## Prepare PPE QA and fine-tuning

Extract sparse frames into a camera/session-isolated draft manifest:

```bash
make extract-ppe-evaluation-frames \
  PPE_EXTRACT_ARGS="--video path/to/video.mp4 --frame-index 40 --frame-index 258 --split train --group-id camera-session-a"
```

After manually reviewing worker boxes, all five item states/visibility values, and owned PPE evidence boxes, evaluate the unchanged baseline or run the checked-in one-factor variants:

```bash
make evaluate-ppe-detection PPE_EVAL_ARGS="--split validation --variant baseline"
make ablate-ppe PPE_ABLATION_ARGS="--split validation --warmup-frames 1 --repetitions 3"
```

Training-data export and transfer learning are both non-mutating dry runs by default:

```bash
make export-ppe-training-dataset
make train-ppe-detector
```

Actual data copying and training require separate explicit authorization flags. No model output is promoted automatically, and test scoring accepts only one deliberately selected variant. See [PPE evaluation and fine-tuning](docs/ppe_evaluation.md) for the annotation schema, leakage rules, metrics, commands, and authorization boundaries.

## Datasets

Inspect planned actions without downloading:

```bash
make dataset-dry-run
make check-dataset-access
```

Download approved automatic sources (potentially large):

```bash
make download-datasets
```

Each run updates `data/dataset_manifest.json`. Sources that require account access, license acceptance, or dataset selection remain manual and fail transparently. See [Dataset card](docs/dataset_card.md).

Optional credentials can be exported in the shell or placed in a local `.env` copied from `.env.example`; download scripts read it without overriding existing environment variables.

## Checks

```bash
make check
```

Or run stages independently:

```bash
make verify
make lint
make test
make build-web
```

`make format` modifies source formatting; use it intentionally. Passing checks establishes implementation health, not model accuracy or deployment readiness.

## Documentation

- [Architecture](docs/architecture.md)
- [API reference](docs/api.md)
- [Demo script](docs/demo_script.md)
- [Person detection evaluation](docs/evaluation.md)
- [PPE evaluation and fine-tuning](docs/ppe_evaluation.md)
- [PPE association](docs/ppe_association.md)
- [Model card](docs/model_card.md)
- [Dataset card](docs/dataset_card.md)
- [Ethics and deployment safeguards](docs/ethics.md)

## Current limitations

- The evaluation tooling does not include representative reviewed annotations or establish a real-world accuracy result. Precision, recall, ID stability, zone calibration, latency, and hardware compatibility still need QA on representative footage.
- Worker profiles are run-local tracker trajectories, not unique physical identities. The dashboard's peak-visible value is a per-frame track count; cumulative confirmed IDs can still increase after occlusion, missed detections, or ID switches.
- Confirmed profiles remain in `workers.json` after their tracker IDs expire. A duration of 12 frames or fewer is flagged as a short confirmed track by the checked-in operator config. Probable fragment pairs use only temporal gap and normalized box-center distance, are capped at 100, and do not merge profiles or establish an identity switch; `identity_switches` is `null` without ground truth.
- Generated MP4 output intentionally requires H.264/AVC so the dashboard never serves an apparently black, browser-incompatible MPEG-4 Part 2 artifact.
- The pinned PPE specialist and its TE7 starting thresholds have not been validated on representative project footage. It can miss, contradict, or misassociate small, occluded, blurred, crop-truncated, or domain-shifted PPE across any of the five supported items.
- `unknown` means the system could not verify either presence or absence, including a same-frame positive/negative conflict; it is an honest abstention and must not be converted to non-compliance.
- Short clips, frame-limited runs, long unknown stretches, and briefly visible workers may end before track or PPE conclusion gates can pass. No incident or a stale conclusion is not proof that the observed behavior was safe.
- Zone polygons and pixel-distance proximity thresholds are camera-specific and are not real-world distance estimates.
- Processing uses an in-process FastAPI background task. It is intended for a local single-process deployment, not a durable distributed job queue.
- Storage is local and has no authentication, retention scheduler, or delete endpoint.
- The repository's own distribution license has not been selected. Review all dependency, model-weight, and dataset licenses before redistribution or commercial use. The [SafeSight model repository](https://huggingface.co/killuminati1/construction-ppe-yolov8) declares Apache-2.0, but that declaration does not settle the applicable Ultralytics/base-model terms or the lineage and terms of every training image; those obligations still require independent review.

## Future Evolution — Live Safety Operations

Live camera ingestion and notification delivery are deferred roadmap work; they are **not**
implemented by this offline milestone. A possible future flow is:

```text
RTSP/IP camera feed
→ continuous low-latency inference
→ persistent anonymous worker tracks
→ PPE and safety incident state
→ alert dispatcher
→ supervisor or worker notification application
→ acknowledgement and escalation
→ incident audit trail
```

That evolution would require camera reconnect and health monitoring, durable incident state,
offline queues, multi-camera management, acknowledgement reliability, escalation and assignment,
access control, audit logs, retention policies, deployment monitoring, calibrated real-world
proximity, and an appropriate edge/runtime design. It would also require a fresh privacy,
workplace-policy, false-positive/false-negative, notification-fatigue, connectivity, human-review,
and security assessment. It must not introduce biometric identification or automatic disciplinary
decisions.
