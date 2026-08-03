# PPE association

The pipeline's worker-level PPE profile is downstream of both detection and tracking. It does not identify workers; a `track_id` is a temporary run-local trajectory.

## Track lifecycle gate

The selected tracker first returns tracker-local person IDs. One application lifecycle is then applied to both tracker backends:

- `tentative`: a newly observed ID that has not yet met the confirmation requirement;
- `confirmed`: an ID with enough visible observations inside the confirmation window;
- `expired`: a terminal ID that exceeded its absence allowance.

With current defaults, confirmation requires four visible observations inside a sliding ten-frame interval. The observations need not be consecutive. Sparse observations age out of the window, but a still-visible tentative ID can confirm later when enough newer evidence accumulates. An absent track is tolerated for 30 frames and expires when that allowance is exceeded. Absence expiration is terminal for the processing run so a reused backend ID cannot inherit another worker's PPE history.

Only confirmed tracks are passed to worker profiles, PPE association/smoothing, and safety-event rules. Tentative tracks can be drawn and sampled in diagnostics, but they cannot create `worker_detected`, missing-PPE, zone, dwell, congestion, or proximity alerts. This reduces one-frame false alerts but can delay or suppress alerts for workers visible only briefly.

## Supported items and regions

| PPE item | Expected person-box region | Checked-in requirement |
| -------- | -------------------------- | ---------------------- |
| Helmet   | Head (top 25%)             | Required               |
| Goggles  | Head (top 25%)             | Optional               |
| Vest     | Torso (20%–70% height)     | Required               |
| Gloves   | Expanded arm/torso sides   | Optional               |
| Boots    | Feet (bottom 20%)          | Optional               |

The mapping and requirement policy are documented in `configs/ppe_rules.yaml`; geometric region calculations are implemented in `src/ppe/association.py`.

## Default inference path

The default real specialist is the [SafeSight construction-PPE model](https://huggingface.co/killuminati1/construction-ppe-yolov8), pinned to revision `06ce70134a78f31881e2f9a223719d60a0a9a6a9` with SHA-256 `31ef3ca04a17cf545f3fcfc64c4af8993a41d52ccc460e82aff01d5354603533`. It exposes positive and explicit-negative labels for all five profile items. The previous Hexmon specialist remains configured only as a legacy QA baseline.

PPE inference begins only after a worker track is confirmed. Each selected person box is padded `20%` on the left, right, top, and bottom, clipped to the source frame, and inferred at 896 input. Accepted PPE boxes are mapped back into full-frame coordinates before association. Full-frame PPE inference is available for controlled comparisons but disabled by default, avoiding a second PPE view and unrelated background boxes in the normal path.

Thresholds inherit from the specialist profile: helmet, boots, goggles, `no_helmet`, `no_gloves`, `no_boots`, and `no_goggles` use `0.35`; positive vest uses `0.45`; positive gloves and `no_vest` use `0.65`. The PPE pipeline applies no global confidence override. The model choice, input size, padding, thresholds, and all association/temporal values below are TE7 calibration starting points, not validated guarantees.

## Per-frame association

1. Receive canonical, full-frame-mapped PPE detections that already passed the selected specialist's class-specific thresholds in `configs/detection.yaml`. YOLO-World is used separately for vehicle/object evidence.
2. Apply the association safety floor `detection_confidence` (checked-in default `0.0`, so accepted detector boxes are not discarded twice).
3. Build the expected region for every confirmed worker and PPE item.
4. Score a candidate by intersection divided by the PPE detection's area.
5. Keep candidates at or above `association_overlap` (default `0.25`).
6. Greedily assign positive candidates and explicit-negative candidates independently and globally for that item.
7. Prevent one detection from being assigned to multiple workers and prevent multiple same-item detections from occupying one worker/item/polarity slot.
8. Accept explicit-negative evidence only when the person meets the minimum height, the mapped body region is visible and separated from the frame boundary, and a worker-crop detection is not marked as touching a crop boundary.

The checked-in specialist supports positive and `no_*` evidence for helmet, vest, gloves, boots, and goggles. If valid positive and negative detections independently match the same worker/item in one frame, the association retains both supporting detections but returns `unknown` with `conflict` evidence. It does not select whichever score is larger.

## Current observation versus track conclusion

Each worker/item exposes two deliberately different values:

- `current_observation` describes one processed frame. `present` means valid positive evidence was associated on that frame. `missing` means valid explicit-negative evidence—or an explicitly authorized absence heuristic—was available and the frame was evaluable. `unknown` means neither polarity was verified.
- `track_conclusion` is the persistent result of the configured evidence windows. It has its own status, confidence, confirmation and staleness flags, first/last verification times, missing/resolution history, and track-end reason. It is not overwritten merely because the latest frame is unknown.

Detector silence, insufficient visibility, crop-boundary negative evidence, same-frame positive/negative conflict, an unevaluated crop, or a temporarily invisible track produces an unevaluable `unknown` observation. Unknown observations increment the separate unknown count but never increment present/missing evidence and never prove compliance or non-compliance.

The checked-in real PPE specialist has `absence_inference_items: []`, so a missed helmet, vest, glove, boot, or goggle detection remains `unknown`; silence is never converted to missing. The deterministic mock detector opts into absence inference for helmet and vest to exercise development scenarios. Any detector profile that enables this heuristic must also meet the minimum person height (`80` pixels by default), fully visible expected body region, and unclipped person-box checks. Those geometry checks reduce edge-crop errors but do not prove absence and require camera-specific validation.

## Temporal smoothing

Per-worker state is gap-aware. A discontinuity in observed frames clears the recent evidence windows and consecutive-visibility count instead of treating a tracking gap as PPE absence. A previously confirmed conclusion is retained separately and can later become stale; clearing a window is not a resolution.

With the checked-in `ppe_track_conclusions` defaults, after track confirmation:

- initial `present` requires at least three evaluable positive observations among the latest five and a present ratio of at least `0.75`;
- `missing` requires at least eight evaluable observations, at least six missing observations, and a missing ratio of at least `0.70` among the latest fifteen;
- missing confirmation also requires the track to have been continuously visible for at least 15 frames;
- a confirmed missing conclusion resolves only after at least eight evaluable observations, all eight present at the minimum, and a present ratio of at least `0.75` among the latest thirty;
- the opposite-evidence window prevents a conclusion flip while enough contradictory evidence remains recent;
- after more than 45 frames or 2 seconds without a verified observation, whichever limit is exceeded first, a confirmed conclusion is marked `stale`. The checked-in policy retains a confirmed missing conclusion and its active incident while stale;
- one `missing_{item}` transition event is emitted per confirmed episode. Sustained-present resolution emits `missing_{item}_resolved`; a later missing conclusion that passes all gates emits a reopened transition and starts another incident. A 60-frame cooldown prevents an immediate repeated alert after rearming.

When a polarity change is blocked, the smoother preserves an already confirmed opposite conclusion; if none exists, the conclusion remains `unknown`. A same-frame conflict is always an immediately unknown observation even when a historical conclusion exists. Earlier evaluable evidence can still contribute while it remains inside the relevant window; unknown samples do not enter the ratio denominator.

At track expiry, the default `track_end` policy preserves the final conclusion, marks a confirmed retained conclusion stale, sets `track_ended`, and records `track_expired` as the end reason. At normal processing completion, finalization preserves the final actual current observation and its reason, sets `track_ended`, and records `processing_completed`; completion does not itself mark a freshly verified conclusion stale. Neither path silently resolves active missing PPE; the incident is marked active at track end unless the configuration is deliberately changed.

Missing helmet and vest alerts are high severity; other item severities are medium. Configuration values mix frame counts and a seconds-based unknown grace, so behavior depends on source FPS and clip duration. A short or frame-limited run may finish before confirmation or resolution gates can pass. These values are TE7 calibration starting points pending representative labeled QA, and an absent alert does not establish compliance.

## Worker profile output

Each worker record contains:

- first and last observed frame;
- last person bounding box;
- bounded frame and center-point path histories;
- bounded per-item confidence histories;
- per-item `current_observation`, including reason and whether that frame was evaluable;
- per-item persistent `track_conclusion`, including confirmation, staleness, first/last verification, resolution, and track-end fields;
- cumulative evaluable/present/missing/unknown evidence counts and ratios (separate from the recent windows used to make conclusions);
- incident state and bounded incident-ID references, plus alert start/end frames and severity;
- confirmed-track duration, short-track flag, probable-fragment source/target flags, and bounded incident IDs.

Histories are bounded to prevent unbounded growth on long videos.

A tentative ID that never confirms does not produce a worker record. Once an ID confirms, its profile remains in `workers.json` after expiry with its finalized conclusion and end reason. A profile still represents one run-local tracker trajectory, not a unique physical person; ID fragmentation can create multiple profiles for one person. The tracking artifact can flag short confirmed tracks and probable temporal/spatial fragment pairs, but it does not merge profiles or verify identity, and `identity_switches` remains `null` without ground truth.

## Failure modes

- A PPE box can overlap the wrong person in a crowd.
- Loose person boxes or unusual pose can move expected regions away from the actual PPE.
- Small, blurred, occluded, or similarly colored PPE can be missed.
- A padded worker crop can still truncate hands, feet, or equipment; rejecting crop-boundary negative boxes prevents one unsafe inference but cannot recover missing visual evidence.
- Explicit negative labels can be false positives and do not prove that PPE is absent.
- Positive and negative model outputs can conflict; the resulting `unknown` avoids an arbitrary polarity but does not identify which detection was wrong.
- A track ID switch starts or transfers temporal context in ways that can delay or misattribute alerts.
- A briefly or intermittently visible real worker can remain tentative and never create a profile; expiration can delay cleanup after the tracker stops reporting an ID.
- “Present” does not mean properly worn, certified, fastened, intact, or appropriate for the task.
- Frame-edge visibility checks do not detect self-occlusion or occlusion by machinery/other workers.

QA should score association independently of raw detection, include crowded/occluded cases, and treat `unknown` as a deliberate abstention rather than forcing a binary compliance label.
