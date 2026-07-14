# PPE association

The pipeline's worker-level PPE profile is downstream of both detection and tracking. It does not identify workers; a `track_id` is a temporary run-local trajectory.

## Supported items and regions

| PPE item | Expected person-box region | Checked-in requirement |
| --- | --- | --- |
| Helmet | Head (top 25%) | Required |
| Goggles | Head (top 25%) | Optional |
| Vest | Torso (20%–70% height) | Required |
| Gloves | Expanded arm/torso sides | Optional |
| Boots | Feet (bottom 20%) | Optional |

The mapping and requirement policy are documented in `configs/ppe_rules.yaml`; geometric region calculations are implemented in `src/ppe/association.py`.

## Per-frame association

1. Discard PPE detections below `detection_confidence` (default `0.50`).
2. Build the expected region for every active worker and PPE item.
3. Score a candidate by intersection divided by the PPE detection's area.
4. Keep candidates at or above `association_overlap` (default `0.25`).
5. Greedily assign highest-overlap candidates globally for that item.
6. Prevent one detection from being assigned to multiple workers and prevent multiple same-item detections from occupying one worker/item slot.

Positive PPE evidence has priority. The associator can also consume explicit negative-class evidence such as `no_helmet` if the selected detector emits a supported canonical label.

## Present, missing, and unknown

- `present`: a positive PPE detection was assigned to the expected worker region.
- `missing`: explicit negative evidence was assigned, or a required item had no positive match while the expected body region was sufficiently large and completely visible.
- `unknown`: evidence or visibility was insufficient. Optional items remain unknown when absent rather than being treated as missing.

Absence inference requires a person height of at least `min_person_height_px` (default `80`) and a body region fully inside the frame. This avoids some edge-crop false alerts, but it is still a heuristic and must be validated for each camera.

## Temporal smoothing

Per-worker state is gap-aware. A discontinuity in observed frames resets consecutive-visibility and missing streaks instead of treating a tracking gap as PPE absence.

With checked-in defaults:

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

## Failure modes

- A PPE box can overlap the wrong person in a crowd.
- Loose person boxes or unusual pose can move expected regions away from the actual PPE.
- Small, blurred, occluded, or similarly colored PPE can be missed.
- A track ID switch starts or transfers temporal context in ways that can delay or misattribute alerts.
- “Present” does not mean properly worn, certified, fastened, intact, or appropriate for the task.
- Frame-edge visibility checks do not detect self-occlusion or occlusion by machinery/other workers.

QA should score association independently of raw detection, include crowded/occluded cases, and treat `unknown` as a deliberate abstention rather than forcing a binary compliance label.
