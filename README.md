# Industrial Vision Monitor

Industrial Vision Monitor is a local-first video analytics application for industrial safety review. It combines person and PPE detection, worker tracking, worker-level PPE profiles, restricted-zone and proximity rules, annotated video, event screenshots, a FastAPI service, and a React dashboard.

The implementation is ready for the next QA phase. It has automated checks and deterministic development backends, but it has not yet been benchmarked or approved for real safety decisions.

## What is implemented

- Multipart video upload with a unique, isolated run for every request.
- Truthful `queued` → `processing` → `completed`/`failed` status reporting.
- Ultralytics YOLO-World inference and a profile for local PPE-trained YOLO weights.
- Roboflow ByteTrack integration for worker IDs and track histories.
- Explicit deterministic `mock` detector and `simple_iou` tracker plus a visible, animated industrial scene for offline development.
- One-to-one PPE-to-worker association, visibility-aware absence inference, and temporal alert smoothing.
- Missing-PPE, restricted-entry, dwell-time, congestion, and worker/vehicle proximity events.
- Annotated MP4, JSON metrics/events/workers, event screenshots, and processing logs.
- Interactive upload, status polling, metrics, worker PPE cards, alerts, timeline, screenshots, and video playback in the dashboard.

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
  --tracker bytetrack
```

Omit `--max-frames` to process the entire readable video. Missing or unreadable input fails explicitly; the pipeline never substitutes synthetic frames unless `--synthetic` is passed.

## Use the API directly

Submit a development run:

```bash
curl -sS -X POST http://127.0.0.1:8000/videos/process \
  -F 'file=@data/raw/sample.mp4' \
  -F 'detector=mock' \
  -F 'tracker=simple_iou' \
  -F 'max_frames=36'
```

The response contains a server-generated `video_id`. Poll `GET /videos/{video_id}` until it reaches a terminal status, then follow its result links. Full request and response details are in [API reference](docs/api.md).

API uploads and results are isolated here:

```text
data/raw/uploads/{video_id}/
data/processed/runs/{video_id}/
```

## Configuration

- `configs/app.yaml`: service metadata, conventional local paths/default declarations, and upload limit.
- `configs/detection.yaml`: detector and tracker profiles, weights, prompts, confidence thresholds.
- `configs/ppe_rules.yaml`: required/optional PPE and temporal association thresholds.
- `configs/zones.yaml`: pixel-coordinate polygons, dwell/congestion rules, and proximity threshold.

When API form fields are omitted, active profiles in `configs/detection.yaml` select `mock` and `simple_iou`. The dashboard sends the options selected in its controls. `detector=yolo` selects the `yolo_world` profile. Local custom weights are configured in `yolo_custom`; enable that profile before selecting it from the CLI.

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
- [PPE association](docs/ppe_association.md)
- [Model card](docs/model_card.md)
- [Dataset card](docs/dataset_card.md)
- [Ethics and deployment safeguards](docs/ethics.md)

## Current limitations

- Real-world precision, recall, ID stability, zone calibration, latency, and hardware compatibility still need QA on representative footage.
- Generated MP4 output intentionally requires H.264/AVC so the dashboard never serves an apparently black, browser-incompatible MPEG-4 Part 2 artifact.
- YOLO-World prompts are a baseline, not a PPE-specialized production model.
- Zone polygons and pixel-distance proximity thresholds are camera-specific and are not real-world distance estimates.
- Processing uses an in-process FastAPI background task. It is intended for a local single-process deployment, not a durable distributed job queue.
- Storage is local and has no authentication, retention scheduler, or delete endpoint.
- The repository's own distribution license has not been selected. Review all dependency, model-weight, and dataset licenses before redistribution or commercial use; Ultralytics is installed under AGPL-3.0 in this environment.
