# Dataset card

Industrial Vision Monitor does not bundle third-party training datasets. The checked-in deterministic sample is generated locally and exists to exercise software behavior, not to measure model quality.

## Current dataset state

`data/dataset_manifest.json` is the source-of-record for the last dataset automation run. At the implementation handoff, automatic sources had been dry-run only; no dataset should be assumed present without checking the manifest and filesystem.

| Slug               | Intended role                              | Acquisition                               | License/action boundary                                                     |
| ------------------ | ------------------------------------------ | ----------------------------------------- | --------------------------------------------------------------------------- |
| `safe-unsafe`      | Industrial video pipeline validation       | Automatic Hugging Face snapshot           | Verify the live dataset card before redistribution or training              |
| `construction-ppe` | PPE detection training/evaluation baseline | Automatic fixed Ultralytics asset archive | Listed by the source as AGPL-3.0; verify before use                         |
| `sh17`             | Broader PPE classes                        | Manual Kaggle/source workflow             | CC BY-NC-SA 4.0 plus source-image terms; non-commercial restriction matters |
| `ipad`             | Future anomaly evaluation                  | Manual publisher access                   | Review and accept publisher terms                                           |
| `tomie`            | Future tracking/logistics study            | Manual publisher verification             | Confirm distribution and usage terms                                        |
| `roboflow-ppe`     | Optional named PPE dataset/version         | Manual selection/export                   | License is dataset-specific; record exact project/version                   |

Links, expected folders, expected files, status, and notes for each source are recorded in the manifest and in `scripts/download_datasets.py`.

## Generated sample

```bash
make download-samples
```

This creates `data/raw/sample.mp4`, a 72-frame synthetic scene used with the deterministic mock detector. It contains no real workers and carries no accuracy signal.

## Inspect before downloading

```bash
make check-dataset-access
make dataset-dry-run
```

Inspect one source:

```bash
.venv/bin/python scripts/download_datasets.py \
  --dataset construction-ppe \
  --dry-run
```

`check_dataset_access.py` reports optional environment credentials and checks expected local paths. It does not grant access or accept terms.

Optional credentials can be exported normally or placed in a root `.env` copied from `.env.example`. The scripts load that file without replacing values already supplied by the shell.

## Automatic downloads

```bash
make download-datasets
```

By default this processes only automatic sources (`safe-unsafe` and `construction-ppe`). These downloads can be large and require network access and disk space. Select a specific source or force a verified re-download with:

```bash
.venv/bin/python scripts/download_datasets.py --dataset safe-unsafe
.venv/bin/python scripts/download_datasets.py --dataset construction-ppe --force
```

The Hugging Face downloader uses `HF_TOKEN` if present but the listed source is expected to be public. Construction-PPE is retrieved from a fixed HTTPS asset URL and extracted with archive path validation. Expected files are verified before a source is marked downloaded.

External failures produce a failed manifest entry and nonzero exit status; they are not reported as successful downloads.

## Manual sources

`--dataset all` does not bypass terms. Manual entries are written as `manual_action_required` with placement instructions.

- SH17 may use `KAGGLE_USERNAME` and `KAGGLE_KEY` after the operator reviews the linked license and source-image terms.
- A Roboflow API key alone is insufficient. Choose a named dataset and version, verify its license, export it deliberately, and record the identity in `data/raw/roboflow_ppe/README.dataset.txt`.
- IPAD and TOMIE require publisher-specific review and are not needed for the current PPE vertical slice.

## Evaluation protocol required in QA

The repository provides separate manual person-box and worker-level PPE workflows. The PPE path adds group/hash split isolation, five-item status and visibility review, manual owned evidence boxes, controlled detector ablations, and a guarded training-data exporter. Neither workflow supplies representative annotations or replaces the broader protocol below. See [Person detection evaluation](evaluation.md) and [PPE evaluation and fine-tuning](ppe_evaluation.md).

Before any performance claim, freeze and record:

- exact dataset/version or footage provenance and license;
- train/validation/test split with site and camera separation to reduce leakage;
- class mapping, annotation policy, excluded frames, and transformations;
- model weights/configuration and hardware/software versions;
- detection precision/recall and per-class AP at declared thresholds;
- PPE association accuracy per worker, including `unknown` handling;
- missing-alert precision/recall and detection delay;
- tracking ID switches, fragmentation, and occlusion cases;
- subgroup and environment slices such as lighting, camera height, crowding, PPE style, body size, and skin tone where ethically and legally appropriate.

Do not tune on the final test set or present the synthetic sample as evaluation evidence.

## Privacy and retention

Real workplace footage can contain personal data even without face recognition. Obtain a lawful basis and notice, minimize collection, restrict access, define retention/deletion periods, secure copies and annotations, and document whether footage may be used for training. Do not commit raw datasets or uploaded videos to source control.
