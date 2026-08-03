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
10. Review the metrics cards, operator-mode annotated video, worker PPE cards, grouped incidents, raw event timeline, alert filters, and event screenshots. Explain that “No confirmed violation” means only that a missing conclusion did not pass its evidence gates; it is not verified compliance.
11. Compare `/videos/VIDEO_ID/events` with `/videos/VIDEO_ID/incidents`: events are the immutable transition audit records, while incidents group compatible transitions into operator episodes and retain their raw event IDs.
12. Open `/videos/VIDEO_ID/tracking-diagnostics` and distinguish peak simultaneous confirmed tracks, cumulative confirmed track profiles, short tracks, and probable fragment pairs. The pairs are anonymous geometry/time hints; `identity_switches: null` means unmeasured, not zero.
13. Call out that all data belongs to the displayed unique run ID. If useful, open `/videos/VIDEO_ID/detection-diagnostics` in the API docs and show that diagnostics are a bounded engineering artifact, not ground truth.

Expected development-run behavior includes visible worker, zone, and vehicle overlays plus structured PPE observations and rule transitions. Whether a short run reaches a PPE conclusion depends on the configured evidence and visibility gates. Exact states and totals can change when thresholds or mock scenarios are intentionally updated; do not present an unverified expected count as an acceptance criterion.

## Real baseline flow

Repeat the upload with:

- **YOLO model**
- **ByteTrack**
- **Balanced (default)** person preset
- a short explicit frame limit for a time-bounded demo

Explain before starting:

- `yolo` is a composite real path: the selected closed-vocabulary person model finds workers, the pinned PPE specialist supplies PPE evidence, and YOLO-World supplies vehicle/forklift evidence.
- Person detection is a separate closed-vocabulary profile; balanced currently uses `yolo11s.pt` at 960 input and `0.18` confidence.
- The [SafeSight PPE specialist](https://huggingface.co/killuminati1/construction-ppe-yolov8) runs at 896 input on confirmed-worker crops padded `20%` on every side; normal full-frame PPE inference is off. It supports positive and explicit-negative helmet, vest, gloves, boots, and goggles evidence.
- PPE thresholds inherit from the specialist profile: `0.35` for seven classes, positive vest at `0.45`, and positive gloves plus `no_vest` at `0.65`. They are TE7 calibration starting points, not calibrated probabilities or validated guarantees.
- Detector silence stays a frame-level **UNKNOWN**, as does a same-frame positive/negative conflict. Current observation and persistent track conclusion are separate. With checked-in defaults, initial **PRESENT** requires three evaluable positives in the latest five and a `0.75` present ratio. **MISSING** requires eight evaluable observations, six explicit missing observations, and a `0.70` missing ratio in the latest fifteen after the 15-frame visibility gate. Resolving missing requires eight evaluable present observations with a `0.75` ratio in the latest thirty.
- Unknown evidence never resolves a confirmed conclusion. After more than 45 frames or 2 seconds without verification, whichever configured limit is exceeded first, the conclusion is marked stale. Track expiry preserves the final conclusion and does not automatically close active missing PPE. Sustained present evidence resolves it; a later confirmed missing episode reopens a new incident.
- The first run may download the configured person, PPE-specialist, and YOLO-World weight files and take longer. The PPE file is pinned to revision `06ce70134a78f31881e2f9a223719d60a0a9a6a9` and SHA-256 `31ef3ca04a17cf545f3fcfc64c4af8993a41d52ccc460e82aff01d5354603533`, but a successful verified download does not settle accuracy, provenance, Ultralytics/base-model terms, training-data lineage, or model-license obligations.
- **Fast**, **Balanced**, and **Accuracy** are operating presets, not measured quality guarantees.
- **Accuracy** adds a larger model/input and overlapping tiles, so it can be substantially slower and may add false positives.
- Real detections can be absent or incorrect on synthetic footage.
- ByteTrack preserves worker IDs only as well as detections, motion, occlusion, and camera conditions allow.
- New tracks are tentative. Only IDs observed four times inside a sliding ten-frame interval create worker profiles and safety alerts; sparse evidence can age out without permanently rejecting a still-visible ID. Diagnostics can show the lifecycle transition.
- The headline worker value is peak confirmed tracks visible in one frame. The profile list is cumulative run-local track IDs, not a count of unique physical people.
- A confirmed profile remains after its tracker ID expires. The checked-in diagnostic flags confirmed tracks lasting 12 frames or fewer and caps probable fragment candidates at 100; it does not merge profiles or identify people.
- Restricted-zone occupancy survives tolerated missed-track frames and resolves on a visible exit or track expiry. Congestion and proximity use explicit start/resolution episodes rather than repeated cooldown alerts.

If real inference fails, show the run's failed state and error. Do not switch to mock while describing the output as real inference.

For a preset comparison, process the same short real clip with **Fast**, **Balanced**, and **Accuracy** while keeping all other settings fixed. Compare processing time and review the actual missed/extra boxes. Do not infer accuracy from preset names or runtime metrics; use complete manual annotations and the [evaluation workflow](evaluation.md).

The advanced dashboard fields override one run only:

- **Person confidence**: `0`–`1`;
- **Person image size**: `320`–`4096` pixels;
- **Camera profile**: leave **None** selected unless the footage is the exact fixed `mendeley_te7` view;
- **Enable tiled person detection**, with tile size `128`–`4096` and overlap `0`–`0.9`;
- **Enable detection diagnostics**, with one optional zero-based frame index.

Blank numeric fields inherit the preset. The dashboard checkbox sends an explicit tiling choice. The `mendeley_te7` profile masks two recurring person false positives in that view—an upper-left machine fixture and a right-door glass reflection; it is view-specific and can hide a real worker if reused elsewhere. Camera ROI/exclusion rectangles and polygons are reviewed in `configs/detection.yaml`, not entered in the browser.

Dashboard uploads use the API's default `operator` annotation mode. For an intentionally dense engineering video, use the CLI or API with `diagnostic`; presentation mode is independent from collection of the optional detection-diagnostics artifact.

## API-only alternative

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

Copy `video_id` from the response, then:

```bash
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/metrics"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/events"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/incidents"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/tracking-diagnostics"
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/detection-diagnostics"
```

Replace `VIDEO_ID` literally with the returned identifier.

To make the raw-versus-grouped distinction concrete:

```bash
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/events" > /tmp/ivm-events.json
curl -sS "http://127.0.0.1:8000/videos/VIDEO_ID/incidents" > /tmp/ivm-incidents.json
.venv/bin/python -c 'import json; e=json.load(open("/tmp/ivm-events.json")); i=json.load(open("/tmp/ivm-incidents.json")); print({"raw_events": len(e["events"]), "incident_raw_event_count": i["raw_event_count"], "grouped_incidents": len(i["incidents"])})'
```

For a new run, the first two counts should match. The grouped count answers a different question and is normally no larger than the number of raw events.

## Suggested talk track

- “Every upload creates a separate local run with explicit lifecycle state.”
- “Detection and tracking backends are visible choices; development data is labeled.”
- “Person inference is independently tunable; preset names describe cost/recall intent, not guaranteed accuracy.”
- “Tentative tracks are visible for diagnostics, but only confirmed workers can generate alerts.”
- “PPE inference runs on padded confirmed-worker crops; the latest observation and the persistent track conclusion are separate.”
- “Unknown means the model could not verify present or missing, including contradictory evidence; it is an honest abstention, not a violation or a resolution.”
- “Raw events preserve every transition; incidents group compatible events for review without erasing the audit trail.”
- “Operator overlays prioritize confirmed conclusions. Diagnostic overlays expose evidence details but are still model output, not ground truth.”
- “The system supports human review; it is not certified and does not make disciplinary decisions.”
- “The next phase is QA on representative videos, hardware, failure cases, and calibrated camera rules.”

## Troubleshooting

- **API offline:** run `make run-api`; confirm `curl http://127.0.0.1:8000/health` succeeds.
- **Frontend dependencies missing:** run `make setup`.
- **Upload rejected:** use one of `.avi`, `.m4v`, `.mkv`, `.mov`, `.mp4`, or `.webm`, and check `app.max_upload_mb`.
- **Run failed as unreadable:** verify the source plays locally and that OpenCV can decode it. Extension alone is not validation.
- **YOLO fails or downloads slowly:** verify network/model access and `configs/detection.yaml`; use mock only if the demo is explicitly described as development mode.
- **Diagnostics route returns 404:** detailed diagnostics were not enabled for that completed run. Before completion, result routes return 409.
- **Tracking diagnostics route returns 404:** `tracking_diagnostics.enabled` is false in `configs/operator.yaml`, or the run predates that artifact.
- **Accuracy mode is very slow:** it uses more expensive full-frame and tile passes. Start with balanced, benchmark on the target hardware, and enable tiles/ROIs only when labeled-frame evidence supports them.
- **Annotated MP4 does not play in the browser:** run `make verify` and the writer test. Generated MP4s must be H.264/`avc1`; the pipeline fails rather than silently emitting the MPEG-4 Part 2 format rejected by Chromium.
- **No alerts in real mode:** detections or temporal thresholds may not support an alert. This is valid output, not a reason to inject demo results.
- **Short clip has mostly unknown/pending output:** process more representative footage or calibrate only after labeled QA. Do not lower evidence gates merely to make a demo produce an alert.
