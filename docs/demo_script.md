# Demo script

This walkthrough demonstrates the implemented product flow. It is an operator demo, not a substitute for the upcoming QA protocol or a real-world accuracy evaluation.

## Before the demo

From the repository root:

```bash
make setup
make check
make download-samples
```

For a reliable offline presentation, use the mock detector and simple-IoU tracker. For a real-inference presentation, run one YOLO + ByteTrack upload beforehand so model weights are already cached and processing time is known on the demo machine.

## Start the services

Terminal 1:

```bash
make run-api
```

Terminal 2:

```bash
make run-web
```

Open `http://127.0.0.1:5173`. Confirm the header says **API online**.

## Reliable local flow

1. Click **Select video** and choose `data/raw/sample.mp4`. The source should visibly contain two stylized workers, helmets, one vest, safety zones, and later a forklift; regenerate it with `make download-samples` if it does not.
2. Select **Synthetic demo detector**.
3. Select **Simple IoU tracker**.
4. Leave **Person preset** at **Balanced (default)**. Point out that person controls are shown for configuration parity but do not turn synthetic detections into model inference.
5. Leave the frame limit empty for the full 72-frame generated sample, or enter `36` for a shorter run.
6. Expand **Advanced accuracy** and enable **Detection diagnostics**. Enter diagnostic frame `12` to retain one detailed sample; leave the other numeric overrides blank so they inherit the selected preset.
7. Point out the disclosure that mock detections are deterministic test data.
8. Click **Process**.
9. Show the run moving through queued/processing to completed. The UI polls the run; it does not substitute sample results while waiting.
10. Review the metrics cards, annotated video, worker PPE cards, event timeline, alert filters, and event screenshots.
11. Call out that all data belongs to the displayed unique run ID. If useful, open `/videos/VIDEO_ID/detection-diagnostics` in the API docs and show that diagnostics are a bounded engineering artifact, not ground truth.

Expected development-run behavior includes visible worker/PPE overlays and, later in the sample, a missing-vest condition and vehicle-related rule output. Exact totals can change when thresholds or mock scenarios are intentionally updated; do not memorize counts as acceptance criteria.

## Real baseline flow

Repeat the upload with:

- **YOLO model**
- **ByteTrack**
- **Balanced (default)** person preset
- a short explicit frame limit for a time-bounded demo

Explain before starting:

- `yolo` is the YOLO-World prompt profile, not a PPE-specialized validated model.
- Person detection is a separate closed-vocabulary profile; balanced currently uses `yolo11s.pt` at 960 input and `0.18` confidence.
- The first run may download both configured weight files and take longer. A download does not settle model-license obligations.
- **Fast**, **Balanced**, and **Accuracy** are operating presets, not measured quality guarantees.
- **Accuracy** adds a larger model/input and overlapping tiles, so it can be substantially slower and may add false positives.
- Real detections can be absent or incorrect on synthetic footage.
- ByteTrack preserves worker IDs only as well as detections, motion, occlusion, and camera conditions allow.
- New tracks are tentative. Only IDs observed four times within ten frames create worker profiles and safety alerts; diagnostics can show the lifecycle transition.
- The headline worker value is peak confirmed tracks visible in one frame. The profile list is cumulative run-local track IDs, not a count of unique physical people.

If real inference fails, show the run's failed state and error. Do not switch to mock while describing the output as real inference.

For a preset comparison, process the same short real clip with **Fast**, **Balanced**, and **Accuracy** while keeping all other settings fixed. Compare processing time and review the actual missed/extra boxes. Do not infer accuracy from preset names or runtime metrics; use complete manual annotations and the [evaluation workflow](evaluation.md).

The advanced dashboard fields override one run only:

- **Person confidence**: `0`–`1`;
- **Person image size**: `320`–`4096` pixels;
- **Enable tiled person detection**, with tile size `128`–`4096` and overlap `0`–`0.9`;
- **Enable detection diagnostics**, with one optional zero-based frame index.

Blank numeric fields inherit the preset. The dashboard checkbox sends an explicit tiling choice. Camera ROI rectangles/polygons are reviewed in `configs/detection.yaml`, not entered in the browser.

## API-only alternative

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

Copy `video_id` from the response, then:

```bash
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/metrics"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/events"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/detection-diagnostics"
```

Replace `VIDEO_ID` literally with the returned identifier.

## Suggested talk track

- “Every upload creates a separate local run with explicit lifecycle state.”
- “Detection and tracking backends are visible choices; development data is labeled.”
- “Person inference is independently tunable; preset names describe cost/recall intent, not guaranteed accuracy.”
- “Tentative tracks are visible for diagnostics, but only confirmed workers can generate alerts.”
- “PPE detections are associated with tracked workers and smoothed over time, rather than treated as isolated objects.”
- “Safety rules produce reviewable events, timestamps, metadata, and screenshots.”
- “The system supports human review; it is not certified and does not make disciplinary decisions.”
- “The next phase is QA on representative videos, hardware, failure cases, and calibrated camera rules.”

## Troubleshooting

- **API offline:** run `make run-api`; confirm `curl http://127.0.0.1:8000/health` succeeds.
- **Frontend dependencies missing:** run `make setup`.
- **Upload rejected:** use one of `.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, or `.webm`, and check `app.max_upload_mb`.
- **Run failed as unreadable:** verify the source plays locally and that OpenCV can decode it. Extension alone is not validation.
- **YOLO fails or downloads slowly:** verify network/model access and `configs/detection.yaml`; use mock only if the demo is explicitly described as development mode.
- **Diagnostics route returns 404:** detailed diagnostics were not enabled for that completed run. Before completion, result routes return 409.
- **Accuracy mode is very slow:** it uses more expensive full-frame and tile passes. Start with balanced, benchmark on the target hardware, and enable tiles/ROIs only when labeled-frame evidence supports them.
- **Annotated MP4 does not play in the browser:** run `make verify` and the writer test. Generated MP4s must be H.264/`avc1`; the pipeline fails rather than silently emitting the MPEG-4 Part 2 format rejected by Chromium.
- **No alerts in real mode:** detections or temporal thresholds may not support an alert. This is valid output, not a reason to inject demo results.
