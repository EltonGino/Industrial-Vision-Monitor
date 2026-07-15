# PPE association

The pipeline's worker-level PPE profile is downstream of both detection and tracking. It does not identify workers; a `track_id` is a temporary run-local trajectory.

## Track lifecycle gate

The selected tracker first returns tracker-local person IDs. One application lifecycle is then applied to both tracker backends:

- `tentative`: a newly observed ID that has not yet met the confirmation requirement;
- `confirmed`: an ID with enough visible observations inside the confirmation window;
- `expired`: a terminal ID that exceeded its absence allowance or failed to confirm in time.

With current defaults, confirmation requires four visible observations no more than ten frame indexes after the first report. The observations need not be consecutive. An absent track is tolerated for 30 frames and expires when that allowance is exceeded. Expiration is terminal for the processing run so a reused backend ID cannot inherit another worker's PPE history.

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

## Per-frame association

1. Receive canonical PPE/object detections that already passed the class-specific thresholds in `configs/detection.yaml`.
2. Apply the association safety floor `detection_confidence` (checked-in default `0.0`, so accepted detector boxes are not discarded twice).
3. Build the expected region for every confirmed worker and PPE item.
4. Score a candidate by intersection divided by the PPE detection's area.
5. Keep candidates at or above `association_overlap` (default `0.25`).
6. Greedily assign highest-overlap candidates globally for that item.
7. Prevent one detection from being assigned to multiple workers and prevent multiple same-item detections from occupying one worker/item slot.

Positive PPE evidence has priority. The associator can also consume explicit negative-class evidence such as `no_helmet` if the selected detector emits a supported canonical label.

## Present, missing, and unknown

- `present`: a positive PPE detection was assigned to the expected worker region.
- `missing`: explicit negative evidence was assigned, or a required item had no positive match while the expected body region was sufficiently large and completely visible.
- `unknown`: evidence or visibility was insufficient. Optional items remain unknown when absent rather than being treated as missing.

Absence inference requires a person height of at least `min_person_height_px` (default `80`) and a body region fully inside the frame. This avoids some edge-crop false alerts, but it is still a heuristic and must be validated for each camera.

## Temporal smoothing

Per-worker state is gap-aware. A discontinuity in observed frames resets consecutive-visibility and missing streaks instead of treating a tracking gap as PPE absence.

With checked-in PPE-smoothing defaults, after track confirmation:

- the track must be continuously visible for at least 15 frames;
- required-item missing evidence must persist for at least 10 frames;
- repeated alerts for the same worker/item are held for a 60-frame cooldown;
- a recent present state can survive brief detection flicker for up to three history observations.

When the gates are met, a `missing_{item}` event is emitted and stored in the worker alert history. Missing helmet and vest alerts are high severity; other item severities are medium. Configuration values are frame counts, so wall-clock delay changes with source FPS.

## Worker profile output

Each worker record contains:

- first and last observed frame;
- last person bounding box;
- bounded frame and center-point path histories;
- bounded per-item confidence histories;
- current `present`/`missing`/`unknown` state for every PPE item;
- alert start/end frames and severity.

Histories are bounded to prevent unbounded growth on long videos.

Tentative and expired IDs do not produce worker records. Diagnostics can report their lifecycle counts and sampled boxes separately from confirmed worker-profile output. A confirmed worker record still represents a run-local tracker ID, not a unique physical person; ID fragmentation can create multiple profiles for one person.

## Failure modes

- A PPE box can overlap the wrong person in a crowd.
- Loose person boxes or unusual pose can move expected regions away from the actual PPE.
- Small, blurred, occluded, or similarly colored PPE can be missed.
- A track ID switch starts or transfers temporal context in ways that can delay or misattribute alerts.
- Confirmation can reject a briefly visible real worker; expiration can delay cleanup after the tracker stops reporting an ID.
- “Present” does not mean properly worn, certified, fastened, intact, or appropriate for the task.
- Frame-edge visibility checks do not detect self-occlusion or occlusion by machinery/other workers.

QA should score association independently of raw detection, include crowded/occluded cases, and treat `unknown` as a deliberate abstention rather than forcing a binary compliance label.
