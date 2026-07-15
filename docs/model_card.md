# Model card

## Summary

Industrial Vision Monitor is a configurable inference pipeline, not one trained model. It currently offers a YOLO-World PPE/object baseline, dedicated closed-vocabulary person profiles, a slot for local PPE-trained Ultralytics weights, deterministic mock detections, and two worker trackers.

The implementation is ready for QA, but no real-world accuracy, fairness, latency, or deployment-readiness claim has been established.

## Detector profiles

| Profile                         | Availability                    | Purpose                                     | Important boundary                                         |
| ------------------------------- | ------------------------------- | ------------------------------------------- | ---------------------------------------------------------- |
| `mock`                          | API, CLI, dashboard             | Deterministic offline development and tests | Synthetic output; never describe it as inference           |
| `yolo_world` (`yolo` in API/UI) | API, CLI, dashboard             | Open-vocabulary person/PPE/vehicle baseline | General prompt-based model, not PPE-specialized validation |
| `yolo_custom`                   | CLI/config; disabled by default | Locally supplied PPE-trained `.pt` weights  | Operator must provide licensed compatible weights/classes  |

The checked-in YOLO-World profile uses `yolov8s-world.pt` with prompts for person, hard hat, safety vest, protective gloves, safety boots, safety goggles, forklift, and truck. The adapter applies canonical class aliases and class-specific confidence thresholds, validates required classes, and fails explicitly when weights or labels are incompatible.

The checked-in generic thresholds are `0.50` for person, `0.35` for helmet/vest, `0.30` for gloves/boots/goggles, `0.45` for vehicle, and `0.40` for forklift. Supported explicit negative PPE aliases use the corresponding positive-item threshold when a compatible custom model emits them. The YOLO-World prompt list does not by itself create negative-class detections. Change these values only with labeled validation evidence.

Model loading is lazy. With `allow_model_download: true`, the first real-inference request may download weights. The configured `device` is `null`, allowing Ultralytics to choose its runtime device.

The custom profile points to `models/ppe_detector.pt`, is disabled, and disallows automatic download. Before using it, supply compatible weights, set the correct required classes/aliases, review the model license/provenance, and enable the profile in `configs/detection.yaml`.

## Dedicated person presets

Person detections are produced separately from PPE and vehicle detections so the system can tune small-worker recall without globally lowering other class thresholds.

| Preset     | Weight reference | Effective default             | Additional crops                                               | Surface                         |
| ---------- | ---------------- | ----------------------------- | -------------------------------------------------------------- | ------------------------------- |
| `fast`     | `yolo11n.pt`     | 640 input, `0.25` confidence  | Full frame only                                                | API, CLI, dashboard, evaluation |
| `balanced` | `yolo11s.pt`     | 960 input, `0.18` confidence  | Full frame plus configured ROIs                                | API, CLI, dashboard, evaluation |
| `accuracy` | `yolo11m.pt`     | 1280 input, `0.12` confidence | Full frame, 640-pixel tiles at `0.20` overlap, configured ROIs | API, CLI, dashboard, evaluation |
| `baseline` | `yolov8s-world.pt` | 640 input, `0.50` person confidence | Legacy YOLO-World full-frame path                         | Evaluation control              |

`balanced` is the checked-in runtime default. The names describe intended operating points, not measured guarantees. `accuracy` can be slower without being more accurate on a particular camera, and low thresholds can increase false positives. Person fragments clipped at internal tile boundaries are rejected. Retained full-frame, tile, and ROI candidates are mapped to one coordinate space and fused with deterministic person-only IoU and containment suppression. The winning box and confidence are retained; fusion does not average geometry or manufacture a better prediction.

Tiles and ROI crops can increase the apparent input size of distant workers. They also add inference calls and introduce crop-boundary and duplicate-detection risks. ROI geometry is camera-specific: pixel coordinates depend on resolution, while normalized coordinates scale with resolution but not viewpoint. Both require per-camera review.

The generic YOLO profile applies canonical class thresholds from `configs/detection.yaml` to PPE and vehicles. Dedicated person passes use the preset confidence or explicit run override instead. The association-stage confidence floor in `configs/ppe_rules.yaml` is not a second model calibration step. None of these confidence values is a calibrated probability.

## Tracking profiles

- `bytetrack`: adapter to Roboflow's maintained `trackers` ByteTrack implementation, with Supervision detections and source-video FPS.
- `simple_iou`: small deterministic worker tracker intended for mock/offline development.

Tracking consumes person detections only. Track IDs are local to one run and are not identities. They can switch or fragment during missed detections, occlusion, crowding, rapid movement, or scene cuts.

An application lifecycle is applied consistently after either tracker. A new ID is tentative, becomes confirmed after four visible observations within ten frames, and becomes terminally expired after the allowed gap or a failed confirmation window. Only confirmed tracks create worker profiles or feed PPE and safety-alert rules. This gate reduces short false alerts; it can also delay a valid alert or suppress a briefly visible worker.

The checked-in ByteTrack activation and high-confidence pool thresholds are `0.20`, independently of the lower detector floors. A candidate below `0.20` can participate in ByteTrack's second association stage and continue a seeded trajectory, but it cannot create a new ID by itself. This preserves low-confidence recovery without turning every accepted background flicker into a worker profile. It does not make candidates correct, and a persistent false positive that exceeds the spawn floor can still confirm.

Metrics distinguish `confirmed_track_ids_total` from `peak_confirmed_tracks`. The former is the cumulative number of confirmed run-local tracker IDs; the latter is the maximum confirmed tracks visible in any one processed frame. Neither is a unique-person count, and the legacy `workers_detected` fields remain cumulative tracker-ID aliases for compatibility.

## Downstream inference

PPE detections are not reported in isolation. The pipeline assigns them to expected regions of tracked person boxes, maintains per-worker state, and applies temporal gates before missing alerts. Zone and proximity events are geometric rules, not learned predictions. See [PPE association](ppe_association.md).

## Evaluation status

The repository now includes manual frame extraction, a versioned `xyxy` person-box manifest, deterministic one-threshold IoU matching, per-frame count metrics, approximate size recall, comparison images, and inference-only preset benchmarking. See [Person detection evaluation](evaluation.md).

That tooling is not a validation result. No representative reviewed annotation set, independently audited benchmark, AP/mAP study, tracking/PPE/event evaluation, fairness study, or safety-certification evidence is included. Any generated precision, recall, F1, or FPS applies only to the selected frames, exact weights/configuration, and hardware used for that run.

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
- A larger input, lower threshold, tile pass, ROI, or larger weight does not guarantee better precision or recall.
- The `fast`/`balanced`/`accuracy` names have not been validated on a representative test set.
- The included evaluation path measures person boxes only and does not establish downstream safety-event quality.

## Required QA before deployment

- Freeze weights, prompts, thresholds, configs, and dependency versions.
- Record automatically downloaded weight files, checksums, source, and license terms.
- Build and independently review a representative person-box manifest with held-out site/camera splits.
- Compare person presets on deployment hardware and calibrate the speed/recall trade-off per camera.
- Measure per-class detection and per-worker association quality on representative held-out footage.
- Measure tracking ID switches and missed/late safety alerts across camera/environment slices.
- Validate zone polygons per camera and replace pixel proximity with calibrated geometry if distance matters.
- Test corrupted media, long videos, restarts, low disk, unsupported codecs, and resource saturation.
- Establish alert review, escalation, correction, audit, retention, and model-change procedures.

## Licensing and provenance

The installed `ultralytics` Python distribution declares AGPL-3.0. Ultralytics also offers separate commercial licensing; determine which terms apply before distribution or commercial deployment. The configured YOLO-World and dedicated person weight names may be downloaded separately on first use because their profiles set `allow_model_download: true`. A successful automatic download is a technical action, not license acceptance. Record each resolved file, checksum, source, and applicable terms; cache or mirror it only when those terms and local policy allow.

The custom profile sets `allow_model_download: false`; a missing local file causes an explicit failure rather than an implicit network fetch. Use the same fail-closed approach for any model that must remain offline or whose distribution cannot be automated.

The installed Roboflow `trackers` package declares Apache-2.0. Other runtime dependencies, datasets, and any custom weights have their own terms. This repository has not yet selected its own distribution license. This section is an engineering notice, not legal advice.

## Configuration record

The operative baseline lives in:

- `configs/detection.yaml`
- `configs/ppe_rules.yaml`
- `configs/zones.yaml`
- `configs/evaluation.yaml`
- `requirements.txt`

Record copies of these files with every formal evaluation so results remain reproducible.
