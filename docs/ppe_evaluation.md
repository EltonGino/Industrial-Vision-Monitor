# PPE evaluation and fine-tuning

This workflow measures and improves the worker-level PPE path without treating model output as
ground truth. It is local-only, uses manually reviewed annotations, preserves `unknown`, and keeps
camera/session groups isolated across train, validation, and test.

The evaluation deliberately feeds reviewed worker boxes into the existing worker-crop PPE
pipeline. It therefore isolates PPE recognition, body-region association, explicit-negative
evidence, conflicts, and worker ownership. It does **not** measure person detection, tracking,
temporal alert quality, or deployment safety accuracy.

## Data and review boundary

Before extracting workplace footage, verify that it may be used for model evaluation or training.
Record the source, license or authorization, camera/session grouping, access controls, retention,
and deletion plan. Extracted frames, manifests, exported datasets, model weights, and reports are
ignored by Git; that is a source-control safeguard, not an access-control system.

Split entire cameras or recording sessions, not adjacent frames:

- `train`: model fitting and calibration cases, including footage already used for debugging;
- `validation`: threshold, crop, resolution, augmentation, and model selection;
- `test`: one final comparison after the variant has been frozen.

The manifest records `group_id`, the source-video SHA-256, and the extracted-image SHA-256. Loading
refuses a group, source path, or identical source hash that spans multiple splits. Every complete
frame requires both hashes; removing either is not a way to bypass split isolation or bind stale
annotations to replacement image bytes. The previously reviewed TE7/frame 258 case belongs in
`train`/calibration because it already influenced the current thresholds and camera profile; it is
not held-out evidence.

## 1. Extract annotation drafts

Choose sparse, diverse frames instead of adjacent near-duplicates:

```bash
make extract-ppe-evaluation-frames \
  PPE_EXTRACT_ARGS="--video path/to/video.mp4 \
  --frame-index 40 --frame-index 175 --frame-index 258 \
  --split train --group-id camera-session-a"
```

The command updates `data/annotations/ppe_evaluation.json` and writes JPEGs under
`data/processed/evaluations/ppe/frames/` by default. It computes the video hash, preserves existing
manual annotations, hashes each extracted JPEG, and writes only empty `draft` records. It never
generates worker boxes, PPE states, or evidence boxes from a model. If `--overwrite-images`
changes reviewed image bytes, the frame and manifest return to `draft` while preserving the old
annotations for explicit re-review.

Useful overrides are `--manifest`, `--images-dir`, `--config`, `--name`, and
`--overwrite-images`. Re-extracting identical uploaded bytes at the same frame index does not add a
duplicate record; attempting to place those bytes in a different split is rejected.

## 2. Annotate and review

Each complete worker needs one reviewed `xyxy` person box and all five item records. Visibility is
`visible`, `partially_visible`, or `not_visible`. A non-visible body region must be `unknown`.
Visible but blurred, tiny, or ambiguous equipment may also remain `unknown`.

Canonical evidence classes are ordered as:

```text
helmet, vest, gloves, boots, goggles,
no_helmet, no_vest, no_gloves, no_boots, no_goggles
```

Evidence boxes are manual, owned by one worker in the frame, and must agree with that worker's
reviewed state. An owned box must be centered on its worker or meaningfully overlap the worker
with only a small limb/equipment protrusion; a distant background or machine box is rejected.
Never draw a `no_*` box merely because a detector found nothing. Example worker:

```json
{
  "worker_id": "worker-1",
  "bbox": [580, 715, 847, 988],
  "ppe": {
    "helmet": {"status": "unknown", "visibility": "partially_visible"},
    "vest": {"status": "present", "visibility": "visible"},
    "gloves": {"status": "missing", "visibility": "visible"},
    "boots": {"status": "unknown", "visibility": "not_visible"},
    "goggles": {"status": "unknown", "visibility": "partially_visible"}
  }
}
```

Example evidence boxes for that worker:

```json
[
  {
    "evidence_id": "worker-1-vest",
    "owner_worker_id": "worker-1",
    "class_name": "vest",
    "bbox": [646, 748, 800, 892],
    "annotation_source": "manual"
  },
  {
    "evidence_id": "worker-1-no-gloves",
    "owner_worker_id": "worker-1",
    "class_name": "no_gloves",
    "bbox": [580, 820, 674, 900],
    "annotation_source": "manual"
  }
]
```

Set a frame's `annotation_status` to `complete` only after checking the entire frame, including
background false positives and every visible worker. A selected split can be evaluated once all
of its frames are complete; other splits may remain drafts. Set the manifest-level status to
`complete` only after the whole export set has been reviewed. Complete records require both source
video and extracted-image SHA-256 values. Evaluation refuses changed image bytes or dimensions
instead of applying stale boxes to a replacement frame.

## 3. Evaluate the current baseline

```bash
make evaluate-ppe-detection \
  PPE_EVAL_ARGS="--split validation --variant baseline --warmup-frames 1 --repetitions 1"
```

The command lazily runs the pinned specialist at the production crop settings, scores fused
evidence and worker/item states, and writes predictions plus JSON/Markdown reports under
`data/processed/evaluations/ppe/{split}/`.

Before inference, the loader verifies the extracted image against its recorded SHA-256, decodes it,
and compares the decoded dimensions with the manifest. Source-video and image hashes are recorded
at extraction, and source hashes remain part of split-isolation checks; changed bytes require
re-extraction and human re-review rather than silently reusing the old boxes.

Reports include:

- per-item present/missing precision, recall, and F1;
- `present`/`missing`/`unknown` confusion and decision coverage;
- correct abstentions, abstentions on known items, and decisions on reviewer-unknown items;
- evidence false positives/negatives, polarity conflicts, and cross-worker/unresolved ownership;
- skipped crops, crop-boundary detections, fusion counts, and inference throughput;
- the complete effective model, class contract, crop, fusion, association, and threshold
  configuration plus deterministic variant and selected-manifest hashes.

Evidence predictions assigned to a matched worker/item whose reviewer status is `unknown` are
reported as ignored and excluded from localization FP/FN; the reviewer supplied no valid box
target for that item. Unresolved/full-frame evidence is still scored as a false positive when it
does not match manual evidence, because the evaluator cannot safely infer which ambiguous worker
region should excuse it. Status decisions on reviewer-unknown items remain reported separately.
Evidence matching is deterministic maximum-cardinality at the declared IoU threshold.

The reports are threshold-specific and do not claim AP/mAP because this path does not preserve a
complete confidence sweep. Confidence values are not calibrated probabilities.

## 4. Run controlled ablations

List the checked-in variants without loading a model:

```bash
.venv/bin/python scripts/evaluate_ppe_detection.py --list-variants
```

Compare every configured one-factor variant:

```bash
make ablate-ppe \
  PPE_ABLATION_ARGS="--split validation --warmup-frames 1 --repetitions 3"
```

`configs/evaluation.yaml` currently compares the unchanged baseline, 640/1280 PPE inputs, 10%/30%
worker padding, and adjacent vest/glove/`no_vest` threshold packs. Overrides are applied only to a
deep-copied in-memory configuration; `configs/detection.yaml` is never rewritten. The PPE pipeline
keeps its global confidence override `null`, which is required for per-class thresholds to remain
active.

Select a variant from validation by reviewing per-item errors, unknown behavior, ownership, and
runtime together. The aggregate table is a comparison aid, not an automatic deployment decision.
The test split refuses multiple variants and requires the deliberate `--allow-test-split` flag.
It also requires the exact variant hash selected on validation and a pre-recorded canonical hash
of the complete test annotations. Existing test reports are never overwritten.

Freeze the test annotation hash without loading a model:

```bash
.venv/bin/python scripts/evaluate_ppe_detection.py \
  --split test --show-manifest-hash
```

Then run the single locked result, substituting the full hashes recorded before the test:

```bash
make evaluate-ppe-detection \
  PPE_EVAL_ARGS="--split test --variant baseline --allow-test-split \
  --expected-variant-hash <validation-variant-sha256> \
  --expected-manifest-hash <locked-test-manifest-sha256>"
```

## 5. Export reviewed YOLO labels

Dry-run and inspect the export plan first:

```bash
make export-ppe-training-dataset
```

After data authorization is confirmed:

```bash
make export-ppe-training-dataset \
  PPE_EXPORT_ARGS="--export --acknowledge-data-authorization"
```

The atomic exporter:

- accepts only a fully complete manifest and complete reviewed frames;
- reads the operative production worker-crop configuration and exports the same padded crops used
  by runtime inference instead of full-frame worker samples;
- clips and remaps every intersecting manually reviewed evidence box into each exported crop,
  including reviewed evidence owned by another worker when it is visible in that crop;
- exports only manually authored canonical evidence boxes;
- never derives boxes from status values or detector silence;
- skips an entire worker frame when any item is reviewer-`unknown` while visible or partially
  visible, so ambiguity cannot become an implicit negative label;
- writes full-frame empty labels only for complete, reviewed, worker-free background frames;
- rejects explicit present/missing states that lack matching evidence boxes;
- skips all-unknown worker frames without evidence rather than mislabeling them as backgrounds;
- verifies the exact extracted-image SHA-256 and decoded dimensions during planning, then verifies
  the planned bytes and dimensions again while materializing the dataset;
- preserves train/validation/test, requires usable train and validation samples, validates the
  exact ten-class YOLO YAML/image/label contract, and writes an export manifest;
- records separate SHA-256 values for `dataset.yaml`, all image/label content, and
  `export_manifest.json`, with `export_manifest.sha256` protecting the manifest itself.

The default dataset YAML is `data/processed/training/ppe_dataset/dataset.yaml`. Existing output is
never overwritten; choose a new output path or deliberately archive the prior export.

## 6. Fine-tune safely

The checked-in training configuration starts from the current pinned SafeSight weights, uses 896
input, moderate mosaic, deterministic seed 42, and early stopping. Its default command is a dry
run and does not resolve, download, or load weights:

```bash
make train-ppe-detector
```

Training requires two explicit gates:

```bash
make train-ppe-detector \
  PPE_TRAIN_ARGS="--train --acknowledge-training-terms"
```

`--acknowledge-training-terms` confirms that model/dataset terms, footage authorization, privacy,
retention, and the held-out split were reviewed. Remote weight download is disabled by default;
use `--allow-weight-download` only after that separate review. Parameters such as `--device`,
`--batch`, `--imgsz`, `--epochs`, `--patience`, `--freeze`, `--mosaic`, and `--close-mosaic` are
available for recorded experiments.

The dry run validates every decoded image, matching label file, normalized box, ordered class map,
split, dataset-YAML hash, image/label-content hash, and export-manifest hash. Immediately before an
authorized run resolves starting weights, the trainer rebuilds that definition and refuses to
continue if any of those hashes changed after planning. This time-of-check/time-of-use guard binds
the authorization to the exact reviewed dataset; it is not a substitute for access control or
human label review.

Successful training writes `best.pt`, hashes it, and records the dataset, seed, parameters,
resolved starting weights, and artifacts in `training_manifest.json`. A new model is not promoted
to production automatically. Compare it against the unchanged pinned baseline on validation and
then the locked test split before deliberately configuring it as the local PPE model.

After that review, copy the approved, hash-verified artifact to the path configured for
`ppe_local_finetuned`, enable that profile, and set `detection.ppe_detector_profile` to
`ppe_local_finetuned`. Copy the recorded `best_weights_sha256` into that profile's
`model_sha256`; the runtime refuses to select the profile while the digest is absent. The profile
declares the exact ten-class taxonomy and keeps model download disabled. Its checked-in `0.35`
class floors are only starting values; replace them with the thresholds selected on validation.
Preserve the training manifest, weight hash, evaluation reports, and operative configuration
together. Do not use `yolo_custom` as a shortcut unless its class contract is deliberately updated
and independently checked.

## What this milestone still cannot automate

Human review is the ground-truth boundary. The software cannot decide whether a small or occluded
hand truly has a glove, whether footage is authorized for training, or whether a split is
representative. Temporal alert precision/recall and delay require a later chronological sequence
manifest; independent sampled frames cannot validate smoothing or alert episodes. Pose-assisted
regions should be evaluated only after these reports show that fixed body geometry, rather than
recognition, is the remaining dominant error.

This milestone implemented and exercised the guarded workflow only. It did not run model training,
download new training weights, or produce a fine-tuned model. Human-reviewed annotations and the
explicit data/training authorizations are still required before either operation is appropriate.
