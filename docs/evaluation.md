# Person detection evaluation

This repository includes a local workflow for extracting frames, manually annotating people, measuring person-detection counts, and comparing preset inference speed. It creates evidence for a specific set of reviewed frames; it does not establish representative accuracy, safety certification, or deployment readiness.

This page measures person boxes only. For worker-level helmet, vest, glove, boot, and goggle evidence, abstentions, association, controlled ablations, and guarded fine-tuning, use [PPE evaluation and fine-tuning](ppe_evaluation.md).

## What is measured

The evaluation is deliberately narrow:

- person boxes only, before tracking, PPE association, or safety rules;
- one-to-one box matching at a configured IoU threshold (default `0.50`);
- true positives, false positives, false negatives, precision, recall, and F1;
- missed detections per frame, where `missed_detections` equals false negatives;
- approximate recall by person-box height relative to the full frame;
- inference-only timing for the selected person presets.

It does not calculate AP/mAP, confidence calibration, tracking ID quality, PPE association quality, event precision/recall, or end-to-end latency. The matching rule is not COCO mAP: it greedily selects the remaining highest-IoU match, with deterministic ground-truth and prediction index tie-breaks, at one declared threshold.

## 1. Select and extract frames

Choose frames that cover the cameras and conditions you need to understand, including small and distant workers, crowds, occlusion, blur, lighting changes, empty scenes, and difficult backgrounds. Keep a held-out set for final QA rather than tuning every threshold on the same frames.

From the repository root:

```bash
make extract-person-evaluation-frames \
  PERSON_EXTRACT_ARGS="--video path/to/video.mp4 --frame-index 0 --frame-index 120 --frame-index 240"
```

By default this updates `data/annotations/person_evaluation.json` and writes JPEGs under `data/processed/evaluations/person/frames/`. Paths are controlled by `configs/evaluation.yaml`; `--manifest` and `--images-dir` override them. Use `--overwrite-images` only when selected existing JPEGs should be refreshed from the source; the corresponding annotation status and boxes are preserved.

The extractor never generates ground truth. Every new entry is intentionally written with:

```json
{
  "annotation_status": "draft",
  "person_boxes": []
}
```

Existing entries for the same source video and frame index are preserved. Without `--overwrite-images`, their JPEGs are also left unchanged.

## 2. Add manual ground truth

Open each extracted image, review the entire frame, and edit its manifest entry. Add every visible person as an `xyxy` pixel box in the order `[x1, y1, x2, y2]`. Coordinates must be non-negative, have positive area, and remain inside the recorded frame width and height.

Example reviewed positive frame:

```json
{
  "frame_id": "camera_a_1234567890_frame_00000120",
  "source_video": "data/raw/camera_a.mp4",
  "frame_index": 120,
  "annotation_status": "complete",
  "person_boxes": [
    [141, 86, 286, 513],
    [721, 201, 781, 394]
  ],
  "image_path": "data/processed/evaluations/person/frames/camera_a_1234567890_frame_00000120.jpg",
  "width": 1280,
  "height": 720
}
```

A reviewed frame containing no people is a valid negative example with `annotation_status: "complete"` and an empty `person_boxes` list. That is different from an unreviewed draft with the same empty list. Mark a frame complete only after a person has reviewed it; the accuracy command refuses a manifest containing any draft.

Use a written annotation policy for partial people, reflections, posters/screens, severe occlusion, and minimum visible size. Have a second reviewer audit a sample before treating the labels as QA evidence.

## 3. Evaluate a preset

Run the dedicated person pipeline against all complete annotations:

```bash
make evaluate-person-detection \
  PERSON_EVAL_ARGS="--preset balanced --comparison-images"
```

Allowed evaluation presets are `fast`, `balanced`, `accuracy`, and `baseline`. The default output is JSON plus Markdown under `data/processed/evaluations/person/`; optional comparison images draw manual and predicted boxes side by side. Useful overrides include `--manifest`, `--output-json`, `--output-markdown`, `--comparison-dir`, `--no-comparison-images`, `--config`, and `--detection-config`.

Interpret the count metrics together:

- precision answers how often predicted person boxes matched a manual box;
- recall answers how many manual person boxes were matched;
- F1 is the harmonic mean of precision and recall;
- a zero denominator is reported as `0.0`, never as a fabricated perfect score;
- per-frame false negatives identify the exact frames that need missed-person review.

Approximate size recall uses ground-truth box height divided by full-frame height. With checked-in thresholds, `small` is below `0.15`, `medium` is `0.15` to below `0.35`, and `large` is `0.35` or above. These are configurable diagnostic buckets, not COCO area categories. A bucket with no ground-truth people reports zero recall and must not be interpreted as a measured failure or success.

## 4. Benchmark speed and accuracy together

Benchmark the same frames on the deployment machine:

```bash
make benchmark-person-detection \
  PERSON_BENCHMARK_ARGS="--preset baseline --preset fast --preset balanced --preset accuracy --warmup-frames 1 --repetitions 3"
```

If no `--preset` flags are supplied, the list in `configs/evaluation.yaml` is used. Defaults currently use one warmup frame and one timed repetition; increase repetitions for a more stable local comparison. The benchmark writes JSON and Markdown reports and records each preset's effective configuration.

Only calls to `detect()` are timed. Reports distinguish `evaluated_frames` (all timed frames) from `accuracy_frames` (complete annotations) and include each preset's effective configuration. Reported FPS excludes video decoding, model construction, report writing, comparison images, tracking, PPE logic, annotation, and encoding. Model loading is lazy; the warmup calls separate most cold-start/model-download cost from timed inference. Record both cold-start behavior and post-warmup timing for operational planning.

Complete annotations add precision, recall, F1, and false-negative counts to the benchmark. Draft frames are allowed for speed measurement only and contribute no accuracy signal. The recommendation rule is conservative: it starts with the fastest measured preset and recommends a slower one only when that preset has strictly higher measured recall. Without complete annotations it always selects the fastest. Treat the recommendation as a report rule, not an automatic deployment decision.

## Calibrate for a camera and workload

Use results to choose a starting point, then validate the complete pipeline:

1. Freeze model weights, checksums, presets, thresholds, ROI definitions, software versions, and hardware.
2. Compare presets on representative held-out frames, not just easy samples.
3. Review false positives and misses by camera, person size, lighting, crowding, and occlusion.
4. If small-worker recall is weak, test a larger person image size, camera-specific ROI crops, or tiled detection. Measure the latency increase and new false positives.
5. Tune confidence thresholds on a validation split, then report once on the held-out test split.
6. Separately measure tracking continuity, PPE association, missing-alert precision/recall and delay, zone rules, and total processing throughput.

Tiles and ROIs can make a small worker occupy more input pixels, but they add inference calls and can create overlapping candidates or boundary artifacts. The pipeline fuses overlapping person boxes; fusion does not guarantee that a lower threshold, larger model, or more crops improves accuracy. Select settings from measured trade-offs on the actual hardware and camera distribution.

## Reproducibility and evidence boundary

Keep the versioned manifest and generated reports with the following record:

- footage provenance, permissions, license, site/camera split, and annotation policy;
- exact weights, weight source/checksum/license, and whether they were downloaded automatically;
- `configs/detection.yaml` and `configs/evaluation.yaml` used for the run;
- operating system, CPU/GPU, memory, dependency versions, and command line;
- excluded/corrupt frames and any manual report corrections.

The checked-in configuration may download Ultralytics weights on first use. Network availability, model terms, and dependency licenses must be reviewed before evaluation or redistribution. See the [model card](model_card.md) for the current model and license boundary.

Results apply only to the manually reviewed selected frames, configuration, weights, and hardware used. Until a representative, independently reviewed QA study is completed, do not publish these reports as a general accuracy claim or use the system as an unattended safety control.
