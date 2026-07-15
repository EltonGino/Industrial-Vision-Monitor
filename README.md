# Industrial Vision Monitor

Industrial Vision Monitor is a local-first video analytics application for industrial safety review. It combines person and PPE detection, worker tracking, worker-level PPE profiles, restricted-zone and proximity rules, annotated video, event screenshots, a FastAPI service, and a React dashboard.

The implementation is ready for the next QA phase. It has automated checks and deterministic development backends, but it has not yet been benchmarked or approved for real safety decisions.

## What is implemented

- Multipart video upload with a unique, isolated run for every request.
- Truthful `queued` → `processing` → `completed`/`failed` status reporting.
- Ultralytics YOLO-World inference and a profile for local PPE-trained YOLO weights.
- A dedicated person-detection path with `fast`, `balanced`, and `accuracy` presets, optional camera ROIs and overlapping tiles, and deterministic person-box fusion.
- Roboflow ByteTrack integration for worker IDs and track histories.
- Tentative, confirmed, and expired track lifecycle states; only confirmed tracks feed worker profiles and safety alerts. Low-confidence boxes can continue an established ByteTrack trajectory but cannot create a new ID by themselves.
- Explicit deterministic `mock` detector and `simple_iou` tracker plus a visible, animated industrial scene for offline development.
- One-to-one PPE-to-worker association, visibility-aware absence inference, and temporal alert smoothing.
- Missing-PPE, restricted-entry, dwell-time, congestion, and worker/vehicle proximity events.
- Annotated MP4, JSON metrics/events/workers, event screenshots, processing logs, and optional bounded detection diagnostics.
- Separate cumulative confirmed track-ID and peak-visible-track metrics; neither is presented as biometric or unique-person identification.
- Interactive upload, person-preset and advanced controls, status polling, metrics, worker PPE cards, alerts, timeline, screenshots, and video playback in the dashboard.
- Manual frame extraction, person-box evaluation, comparison images, and inference-only preset benchmarking for the QA phase.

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

Open `http://127.0.0.1:5173`. The dashboard initially selects YOLO + ByteTrack. On first YOLO use, Ultralytics may download `yolov8s-world.pt`. For a fast, repeatable offline run, select **Synthetic demo detector** + **Simple IoU tracker**; the UI labels this as synthetic test data.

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
├── input_metadata.json
├── metrics.json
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
  --person-preset balanced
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
  --enable-detection-diagnostics
```

`--person-confidence` accepts `0`–`1`, `--person-image-size` accepts `320`–`4096`, `--tile-size` accepts `128`–`4096`, and `--tile-overlap` accepts `0`–`0.9`. Omit an option to inherit the preset. `--disable-tiled-person-detection` is an explicit false override.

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
  -F 'diagnostic_frame=12'
```

The response contains a server-generated `video_id`. Poll `GET /videos/{video_id}` until it reaches a terminal status, then follow its result links. Full request and response details are in [API reference](docs/api.md).

API uploads and results are isolated here:

```text
data/raw/uploads/{video_id}/
data/processed/runs/{video_id}/
```

## Configuration

- `configs/app.yaml`: service metadata, conventional local paths/default declarations, and upload limit.
- `configs/detection.yaml`: generic PPE/object and dedicated person profiles, person presets/ROIs, weights, prompts, class thresholds, and tracker profiles.
- `configs/ppe_rules.yaml`: required/optional PPE and temporal association thresholds.
- `configs/zones.yaml`: pixel-coordinate polygons, dwell/congestion rules, and proximity threshold.
- `configs/evaluation.yaml`: local annotation paths, IoU/size thresholds, comparison-image default, and benchmark presets/repetitions.

When API form fields are omitted, active profiles in `configs/detection.yaml` select `mock` and `simple_iou`; the dedicated person path defaults to `balanced`. The dashboard sends the options selected in its controls. `detector=yolo` selects the `yolo_world` PPE/object profile plus the selected dedicated person profile. Local custom weights are configured in `yolo_custom`; enable that profile before selecting it from the CLI.

| Person preset | Checked-in behavior                                                                                             | Intended starting point                          |
| ------------- | --------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ |
| `fast`        | `yolo11n`, 640 input, `0.25` confidence, full frame only                                                        | Lowest-cost real baseline                        |
| `balanced`    | `yolo11s`, 960 input, `0.18` confidence, full frame plus configured ROIs                                        | Default speed/recall trade-off                   |
| `accuracy`    | `yolo11m`, 1280 input, `0.12` confidence, full frame plus 640-pixel tiles at `0.20` overlap and configured ROIs | Small/distant-worker investigation; highest cost |

Tiles and ROI crops can make a distant worker occupy more model-input pixels, but they add inference calls and can add false positives. The pipeline rejects person fragments clipped by internal tile boundaries, maps retained crop detections back to the full frame, and fuses IoU or strongly contained duplicates; improved accuracy is not guaranteed. A fourth `baseline` preset uses the legacy YOLO-World path at 640/`0.50` with full-frame inference for controlled evaluation; it is not an API, dashboard, or processing-CLI run choice.

ByteTrack uses a checked-in `0.20` new-track/high-confidence floor while lower preset detections remain available for second-stage association with an existing track. The application then requires four visible observations within ten frames before an ID can create profiles or alerts. These are precision guards, not evidence that the remaining boxes or IDs are correct.

ROIs are configured per camera under `detection.person_pipeline.rois`. Pixel coordinates are tied to the calibrated resolution. Normalized coordinates in `[0, 1]` scale with frame width and height, but remain viewpoint-specific. Validate either form against representative footage before enabling alerts.

Generic YOLO PPE/object detections use the canonical per-class thresholds in `configs/detection.yaml`; the dedicated person threshold comes from the selected preset or explicit run override. Confidence scores are not calibrated probabilities.

The real profiles load models lazily. First use may download the configured Ultralytics weights because `allow_model_download` is enabled. Review network policy, disk usage, model provenance, and applicable licenses before running or redistributing them; custom weights default to local-only with downloads disabled.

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
- [PPE association](docs/ppe_association.md)
- [Model card](docs/model_card.md)
- [Dataset card](docs/dataset_card.md)
- [Ethics and deployment safeguards](docs/ethics.md)

## Current limitations

- The evaluation tooling does not include representative reviewed annotations or establish a real-world accuracy result. Precision, recall, ID stability, zone calibration, latency, and hardware compatibility still need QA on representative footage.
- Worker profiles are run-local tracker trajectories, not unique physical identities. The dashboard's peak-visible value is a per-frame track count; cumulative confirmed IDs can still increase after occlusion, missed detections, or ID switches.
- Generated MP4 output intentionally requires H.264/AVC so the dashboard never serves an apparently black, browser-incompatible MPEG-4 Part 2 artifact.
- YOLO-World prompts are a baseline, not a PPE-specialized production model.
- Zone polygons and pixel-distance proximity thresholds are camera-specific and are not real-world distance estimates.
- Processing uses an in-process FastAPI background task. It is intended for a local single-process deployment, not a durable distributed job queue.
- Storage is local and has no authentication, retention scheduler, or delete endpoint.
- The repository's own distribution license has not been selected. Review all dependency, model-weight, and dataset licenses before redistribution or commercial use; Ultralytics is installed under AGPL-3.0 in this environment.
