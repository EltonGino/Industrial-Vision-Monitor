# Model card

## Summary

Industrial Vision Monitor is a configurable inference pipeline, not one trained model. It currently offers a real YOLO-World baseline, a slot for local PPE-trained Ultralytics weights, deterministic mock detections, and two worker trackers.

The implementation is ready for QA, but no real-world accuracy, fairness, latency, or deployment-readiness claim has been established.

## Detector profiles

| Profile | Availability | Purpose | Important boundary |
| --- | --- | --- | --- |
| `mock` | API, CLI, dashboard | Deterministic offline development and tests | Synthetic output; never describe it as inference |
| `yolo_world` (`yolo` in API/UI) | API, CLI, dashboard | Open-vocabulary person/PPE/vehicle baseline | General prompt-based model, not PPE-specialized validation |
| `yolo_custom` | CLI/config; disabled by default | Locally supplied PPE-trained `.pt` weights | Operator must provide licensed compatible weights/classes |

The checked-in YOLO-World profile uses `yolov8s-world.pt` with prompts for person, hard hat, safety vest, protective gloves, safety boots, safety goggles, forklift, and truck. The adapter applies canonical class aliases and class-specific confidence thresholds, validates required classes, and fails explicitly when weights or labels are incompatible.

Model loading is lazy. With `allow_model_download: true`, the first real-inference request may download weights. The configured `device` is `null`, allowing Ultralytics to choose its runtime device.

The custom profile points to `models/ppe_detector.pt`, is disabled, and disallows automatic download. Before using it, supply compatible weights, set the correct required classes/aliases, review the model license/provenance, and enable the profile in `configs/detection.yaml`.

## Tracking profiles

- `bytetrack`: adapter to Roboflow's maintained `trackers` ByteTrack implementation, with Supervision detections and source-video FPS.
- `simple_iou`: small deterministic worker tracker intended for mock/offline development.

Tracking consumes person detections only. Track IDs are local to one run and are not identities. They can switch or fragment during missed detections, occlusion, crowding, rapid movement, or scene cuts.

## Downstream inference

PPE detections are not reported in isolation. The pipeline assigns them to expected regions of tracked person boxes, maintains per-worker state, and applies temporal gates before missing alerts. Zone and proximity events are geometric rules, not learned predictions. See [PPE association](ppe_association.md).

## Intended uses

- Offline review of industrial safety footage.
- Prototype PPE and zone-rule workflows.
- Human-reviewed event triage and analytics.
- Software integration and UI testing with clearly labeled mock output.

## Out-of-scope uses

- Certified or unattended hazard prevention.
- Automated punishment, disciplinary decisions, or worker productivity scoring.
- Face recognition, biometric identification, or cross-video identity linkage.
- Inferring intent, negligence, protected traits, or legal compliance from detections.
- Any use where a missed or false alert can directly trigger a harmful action without human review.

## Known limitations

- YOLO-World PPE prompts can confuse clothing, headwear, tools, background objects, and partial workers.
- Camera angle, resolution, compression, blur, lighting, occlusion, PPE style/color, crowding, and domain shift affect detection.
- A detection box does not establish correct fit, certification, condition, or safe use of PPE.
- PPE absence may be inferred only under geometric visibility assumptions; those assumptions can still be wrong.
- Pixel polygons and distances do not represent calibrated real-world geometry.
- Processing FPS depends on video resolution, model, device, codec, and concurrent workload.
- Confidence scores are not calibrated probabilities.
- No representative test-set benchmark is included yet.

## Required QA before deployment

- Freeze weights, prompts, thresholds, configs, and dependency versions.
- Measure per-class detection and per-worker association quality on representative held-out footage.
- Measure tracking ID switches and missed/late safety alerts across camera/environment slices.
- Validate zone polygons per camera and replace pixel proximity with calibrated geometry if distance matters.
- Test corrupted media, long videos, restarts, low disk, unsupported codecs, and resource saturation.
- Establish alert review, escalation, correction, audit, retention, and model-change procedures.

## Licensing and provenance

The installed `ultralytics` Python distribution declares AGPL-3.0. Ultralytics also offers separate commercial licensing; determine which terms apply before distribution or commercial deployment. The configured weight name may be downloaded separately on first use, so record the exact resolved file, checksum, source, and applicable terms.

The installed Roboflow `trackers` package declares Apache-2.0. Other runtime dependencies, datasets, and any custom weights have their own terms. This repository has not yet selected its own distribution license. This section is an engineering notice, not legal advice.

## Configuration record

The operative baseline lives in:

- `configs/detection.yaml`
- `configs/ppe_rules.yaml`
- `configs/zones.yaml`
- `requirements.txt`

Record copies of these files with every formal evaluation so results remain reproducible.
