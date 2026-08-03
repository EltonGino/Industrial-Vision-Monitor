# Model card

## Summary

Industrial Vision Monitor is a configurable inference pipeline, not one trained model. Its checked-in real path combines dedicated closed-vocabulary person profiles, a pinned PPE-specialist profile, and YOLO-World vehicle/object inference. It also includes a slot for local PPE-trained Ultralytics weights, deterministic mock detections, two worker trackers, an evidence-based PPE conclusion state machine, geometric safety rules, and a derived incident layer.

The implementation is ready for QA, but no real-world accuracy, fairness, latency, or deployment-readiness claim has been established.

## Detector profiles

| Profile                 | Availability                     | Purpose                                            | Important boundary                                        |
| ----------------------- | -------------------------------- | -------------------------------------------------- | --------------------------------------------------------- |
| `mock`                  | API, CLI, dashboard              | Deterministic offline development and tests        | Synthetic output; never describe it as inference          |
| `ppe_specialist`        | Composed into real `yolo` runs   | Confirmed-worker-crop positive/negative PPE        | Pinned third-party model; not validated for project sites |
| `ppe_specialist_legacy` | Configured QA baseline only      | Previous Hexmon positive/negative PPE model        | Not selected by normal real processing                    |
| `ppe_local_finetuned`   | Config only; disabled by default | Reviewed local ten-class PPE artifact              | Must pass validation/test before deliberate promotion     |
| `yolo_world`            | Composed into real `yolo` runs   | Vehicle/forklift detections; legacy person control | Open-vocabulary baseline, not a PPE decision model        |
| `yolo_custom`           | CLI/config; disabled by default  | Locally supplied compatible Ultralytics weights    | Operator must provide licensed weights and class mapping  |

Selecting `yolo` in the API, dashboard, or CLI builds a composite run rather than selecting one all-purpose model. The selected person preset produces person boxes, `ppe_specialist` produces PPE evidence, and `yolo_world` produces vehicle/forklift evidence. Only the dedicated person output is sent to the worker tracker.

The checked-in PPE reference is the [SafeSight construction-PPE model](https://huggingface.co/killuminati1/construction-ppe-yolov8), resolved from `hf://killuminati1/construction-ppe-yolov8/best.pt`. It is fixed to revision `06ce70134a78f31881e2f9a223719d60a0a9a6a9` and SHA-256 `31ef3ca04a17cf545f3fcfc64c4af8993a41d52ccc460e82aff01d5354603533`; the resolver downloads that exact revision lazily and verifies it before Ultralytics loads it. Normal real processing runs the model at 896 input on crops around confirmed worker tracks, padded `20%` on each side. Full-frame PPE inference remains available for a controlled comparison but is disabled by default.

The runtime allowlist contains helmet, vest, gloves, boots, goggles and an explicit negative class for each item. Thresholds inherit from the specialist profile: helmet, boots, goggles, `no_helmet`, `no_gloves`, `no_boots`, and `no_goggles` use `0.35`; positive vest uses `0.45`; positive gloves and `no_vest` use `0.65`. The PPE pipeline applies no global confidence override. Source classes outside the allowlist are discarded. These thresholds, the 896 input, and the worker-crop geometry are TE7 calibration starting points, not validated accuracy or safety guarantees. The prior pinned Hexmon weights remain configured as `ppe_specialist_legacy` for QA comparisons and are not selected by normal real processing.

The YOLO-World profile still declares prompts for person, PPE, forklift, and truck for compatibility and the evaluation-only legacy person control. A normal real `yolo` processing run requests only the canonical vehicle/forklift output from this profile, at checked-in thresholds `0.45` and `0.40`. The adapter applies canonical aliases and thresholds, validates required classes, and fails explicitly when weights or labels are incompatible. Change any model, class mapping, or threshold only with labeled validation evidence.

Model loading is lazy. With `allow_model_download: true`, the first real-inference request may download the selected person, PPE-specialist, and YOLO-World weights. The configured `device` is `null`, allowing Ultralytics to choose its runtime device. A revision and checksum establish the configured bytes, not their accuracy, safety, or fitness for a camera.

The custom profile points to `models/ppe_detector.pt`, is disabled, and disallows automatic download. Before using it, supply compatible weights, set the correct required classes/aliases, review the model license/provenance, and enable the profile in `configs/detection.yaml`.

## Dedicated person presets

Person detections are produced separately from PPE and vehicle detections so the system can tune small-worker recall without globally lowering other class thresholds.

| Preset     | Weight reference   | Effective default                   | Additional crops                                               | Surface                         |
| ---------- | ------------------ | ----------------------------------- | -------------------------------------------------------------- | ------------------------------- |
| `fast`     | `yolo11n.pt`       | 640 input, `0.25` confidence        | Full frame only                                                | API, CLI, dashboard, evaluation |
| `balanced` | `yolo11s.pt`       | 960 input, `0.18` confidence        | Full frame plus configured ROIs                                | API, CLI, dashboard, evaluation |
| `accuracy` | `yolo11m.pt`       | 1280 input, `0.12` confidence       | Full frame, 640-pixel tiles at `0.20` overlap, configured ROIs | API, CLI, dashboard, evaluation |
| `baseline` | `yolov8s-world.pt` | 640 input, `0.50` person confidence | Legacy YOLO-World full-frame path                              | Evaluation control              |

`balanced` is the checked-in runtime default. The names describe intended operating points, not measured guarantees. `accuracy` can be slower without being more accurate on a particular camera, and low thresholds can increase false positives. Person fragments clipped at internal tile boundaries are rejected. Retained full-frame, tile, and ROI candidates are mapped to one coordinate space and fused with deterministic person-only IoU and containment suppression. The winning box and confidence are retained; fusion does not average geometry or manufacture a better prediction.

Tiles and ROI crops can increase the apparent input size of distant workers. They also add inference calls and introduce crop-boundary and duplicate-detection risks. ROI geometry is camera-specific: pixel coordinates depend on resolution, while normalized coordinates scale with resolution but not viewpoint. Both require per-camera review.

The PPE-specialist and YOLO-World object paths apply canonical class thresholds from `configs/detection.yaml`. Dedicated person passes use the preset confidence or explicit run override instead. The association-stage confidence floor in `configs/ppe_rules.yaml` is not a second model calibration step. None of these confidence values is a calibrated probability, and all checked-in PPE thresholds are TE7 calibration starting points rather than validated guarantees.

## Tracking profiles

- `bytetrack`: adapter to Roboflow's maintained `trackers` ByteTrack implementation, with Supervision detections and source-video FPS.
- `simple_iou`: small deterministic worker tracker intended for mock/offline development.

Tracking consumes person detections only. Track IDs are local to one run and are not identities. They can switch or fragment during missed detections, occlusion, crowding, rapid movement, or scene cuts.

An application lifecycle is applied consistently after either tracker. A new ID is tentative and becomes confirmed after four visible observations fall inside a sliding ten-frame interval. Sparse observations age out without blacklisting an ID that remains visible; it can still confirm when enough newer evidence accumulates. An ID becomes terminally expired only after exceeding the allowed absence gap. Only confirmed tracks create worker profiles or feed PPE and safety-alert rules. This gate reduces short false alerts; it can also delay a valid alert or suppress a briefly visible worker.

The checked-in ByteTrack activation and high-confidence pool thresholds are `0.20`, independently of the lower detector floors. A candidate below `0.20` can participate in ByteTrack's second association stage and continue a seeded trajectory, but it cannot create a new ID by itself. This preserves low-confidence recovery without turning every accepted background flicker into a worker profile. It does not make candidates correct, and a persistent false positive that exceeds the spawn floor can still confirm.

Metrics distinguish `confirmed_track_ids_total` from `peak_confirmed_tracks`. The former is the cumulative number of confirmed run-local tracker IDs; the latter is the maximum confirmed tracks visible in any one processed frame. `workers.json` retains one profile for each ID that became confirmed, including a finalized profile after that ID expires. Occlusion or an ID switch can therefore create several profiles for one physical person. Neither metric is a unique-person count, and the legacy `workers_detected` fields remain cumulative tracker-ID aliases for compatibility.

The default tracking artifact also reports duration distributions, confirmed tracks lasting 12 frames or fewer, and up to 100 probable-fragmentation candidates selected by temporal gap and normalized box-center distance. Those candidates do not merge profiles or verify identity. They are anonymous review hints; `identity_switches` is deliberately `null` because runtime footage has no identity ground truth.

## Downstream inference

PPE detections are not reported in isolation. After tracking and lifecycle confirmation, the pipeline extracts the padded worker crops, maps accepted PPE boxes back into frame coordinates, and globally assigns positive and explicit-negative evidence to expected body regions without reusing one detection for multiple workers. Explicit negatives require adequate person height, visible/unclipped mapped geometry, and a box that does not touch its worker-crop boundary.

Positive and negative candidates are assigned independently. If both match the same worker/item in one frame, the `current_observation` is `unknown` with conflict evidence; neither polarity wins. Detector silence also produces unevaluable `unknown` because the checked-in specialist has `absence_inference_items: []`.

The persistent `track_conclusion` is evaluated separately. With the checked-in `ppe_track_conclusions` config, initial present confirmation requires at least three evaluable positive observations within the latest five and a present ratio of at least `0.75`. Missing confirmation requires at least eight evaluable observations, six explicit missing observations, and a missing ratio of at least `0.70` in the latest fifteen, after 15 continuously visible frames. A confirmed missing conclusion resolves only after at least eight evaluable present observations with a present ratio of at least `0.75` in the latest thirty. Unknown observations do not count in either numerator or denominator and do not resolve a confirmed state. If verification is absent for more than 45 frames or 2 seconds, whichever configured limit is exceeded first, the preserved conclusion becomes stale. A later missing episode must pass the gates again and is recorded as reopened.

At track expiry, the default policy preserves the last confirmed conclusion, marks that retained conclusion stale/finalized, and records `track_expired` as the end reason. Normal processing-completion finalization instead preserves the final actual current observation and its reason; completion does not itself mark a freshly verified conclusion stale, and it records `processing_completed` as the end reason. An active missing-PPE condition remains active at track end unless policy is deliberately changed; expiration or completion is not evidence that PPE became present. These are TE7 calibration starting points and require labeled validation. Zone and proximity events are geometric rules, not learned predictions. See [PPE association](ppe_association.md).

## Operator outputs and diagnostics

Raw `events.json` records individual transitions. The derived `incidents.json` groups compatible transitions by rule and anonymous worker/item/zone/vehicle context, retains their raw event IDs, and bounds representative screenshot event IDs to first, highest-severity/confidence, and latest evidence. Incident states describe workflow continuity, not model certainty. A start plus resolution can be one incident while remaining two raw events; incident totals must not be described as event totals.

Restricted-zone state survives tolerated tracker gaps and resolves on a visible outside position or explicit track expiry. Congestion and worker/vehicle proximity use start/resolution episodes rather than repeating the same alert on a cooldown. Zone polygons and pixel-distance thresholds remain camera-specific geometry, not learned or calibrated physical-distance estimates.

The default `operator` annotation mode shows confirmed tracks, zones, vehicles, and confirmed missing conclusions with bounded labels. “No confirmed violation” means only that no missing conclusion passed its gates; it is not a verified-compliance statement. `diagnostic` annotation mode can show frame observation versus track conclusion, evidence counts, tentative tracks, paths, PPE boxes, and detection confidence/source detail. Annotation mode does not enable the separately sampled detection-diagnostics artifact.

## Evaluation and fine-tuning status

The repository includes manual person-box extraction/evaluation and a separate worker-level PPE workflow. The PPE manifest records all five item states and visibility, manual owned evidence boxes, train/validation/test groups, and source hashes. Its runtime evaluator uses reviewed worker boxes to isolate the production PPE crop detector and association logic, then reports per-item present/missing metrics, abstentions, conflicts, evidence errors, ownership, diagnostics, and cost. Named crop/resolution/threshold variants are applied only in memory and receive deterministic configuration hashes. See [Person detection evaluation](evaluation.md) and [PPE evaluation and fine-tuning](ppe_evaluation.md).

The repository also provides a dry-run-first manual-evidence exporter and guarded Ultralytics transfer-learning command. Export and training require separate authorization acknowledgements; a completed `best.pt` is hashed and recorded but never selected for production automatically. The disabled `ppe_local_finetuned` profile is the explicit promotion target: it requires the exact ten-class PPE taxonomy, local weights, the recorded model SHA-256, validation-selected thresholds, and a deliberate configuration change. The detector factory refuses to select that profile while its required checksum is absent.

That tooling is not a validation result. No representative reviewed annotation set, independently audited benchmark, tracking/temporal-alert evaluation, fairness study, or safety-certification evidence is included. The current threshold-specific PPE path does not claim AP/mAP. Any generated precision, recall, F1, ownership score, or FPS applies only to the reviewed frames, exact weights/configuration, split, and hardware used for that run.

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

- The PPE specialist can confuse clothing, headwear, tools, background objects, and partial workers, and can miss PPE that is small, occluded, blurred, or outside its training distribution.
- Explicit `no_*` detections can be wrong or associated with the wrong worker; explicit evidence is not ground truth.
- Worker crops can truncate equipment, hands, or feet. Crop-boundary explicit negatives are rejected, but that safeguard cannot recover evidence that never entered the crop.
- Camera angle, resolution, compression, blur, lighting, occlusion, PPE style/color, crowding, and domain shift affect detection.
- A detection box does not establish correct fit, certification, condition, or safe use of PPE.
- Detector silence remains `unknown` for the checked-in real specialist. Other detector profiles may opt into absence inference only under geometric visibility assumptions; those assumptions can still be wrong.
- Pixel polygons and distances do not represent calibrated real-world geometry.
- Processing FPS depends on video resolution, model, device, codec, and concurrent workload.
- Confidence scores are not calibrated probabilities.
- A larger input, lower threshold, tile pass, ROI, or larger weight does not guarantee better precision or recall.
- The `fast`/`balanced`/`accuracy` names have not been validated on a representative test set.
- Independent sampled-frame PPE evaluation does not establish person/tracking or downstream temporal safety-event quality.
- Probable-fragmentation flags are geometry/time heuristics. They can miss real fragmentation or link unrelated nearby trajectories, and they do not estimate identity-switch accuracy.
- Short or frame-limited clips may end before tracking, PPE confirmation, resolution, staleness, dwell, or incident lifecycles mature. No alert is not evidence that PPE or the scene was safe.

## Required QA before deployment

- Freeze weights, prompts, thresholds, configs, and dependency versions.
- Record automatically downloaded weight files, checksums, source, and license terms.
- Build and independently review a representative person-box manifest with held-out site/camera splits.
- Compare person presets on deployment hardware and calibrate the speed/recall trade-off per camera.
- Measure per-class detection and per-worker association quality on representative held-out footage.
- Measure tracking ID switches and missed/late safety alerts across camera/environment slices.
- Use manually reviewed trajectory ground truth before reporting ID-switch or fragmentation accuracy; runtime `identity_switches: null` is not zero.
- Validate zone polygons per camera and replace pixel proximity with calibrated geometry if distance matters.
- Test corrupted media, long videos, restarts, low disk, unsupported codecs, and resource saturation.
- Establish alert review, escalation, correction, audit, retention, and model-change procedures.

## Licensing and provenance

The installed `ultralytics` Python distribution declares AGPL-3.0. Ultralytics also offers separate commercial licensing; determine which terms apply before distribution or commercial deployment. The configured YOLO-World and dedicated person weight names may be downloaded separately on first use because their profiles set `allow_model_download: true`. A successful automatic download is a technical action, not license acceptance. Record each resolved file, checksum, source, and applicable terms; cache or mirror it only when those terms and local policy allow.

The [SafeSight model repository](https://huggingface.co/killuminati1/construction-ppe-yolov8) declares Apache-2.0 and describes a YOLOv8 base trained from multiple sources, primarily Roboflow plus at least one GitHub source. That repository declaration does not independently settle the applicable Ultralytics/base-model terms, the license and consent status of every training image, or the full training-data lineage. The pinned revision and checksum establish which bytes are configured, not whether every upstream obligation has been satisfied. Complete that review before redistribution or commercial use. The legacy Hexmon baseline has its own repository declaration and lineage and requires the same independent review if selected for QA.

The custom profile sets `allow_model_download: false`; a missing local file causes an explicit failure rather than an implicit network fetch. Use the same fail-closed approach for any model that must remain offline or whose distribution cannot be automated.

The installed Roboflow `trackers` package declares Apache-2.0. Other runtime dependencies, datasets, and any custom weights have their own terms. This repository has not yet selected its own distribution license. This section is an engineering notice, not legal advice.

## Configuration record

The operative baseline lives in:

- `configs/detection.yaml`
- `configs/ppe_rules.yaml`
- `configs/zones.yaml`
- `configs/operator.yaml`
- `configs/evaluation.yaml`
- `configs/ppe_training.yaml`
- `requirements.txt`

Record copies of these files with every formal evaluation so results remain reproducible.
