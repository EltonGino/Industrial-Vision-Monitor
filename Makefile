SHELL := /bin/bash
PYTHON_BIN := $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python3; fi)

.PHONY: setup verify download-datasets dataset-dry-run download-samples \
	check-dataset-access run-api run-web build-web process-sample \
	extract-person-evaluation-frames evaluate-person-detection \
	benchmark-person-detection extract-ppe-evaluation-frames \
	evaluate-ppe-detection ablate-ppe export-ppe-training-dataset \
	train-ppe-detector test lint format check

PERSON_EXTRACT_ARGS ?=
PERSON_EVAL_ARGS ?=
PERSON_BENCHMARK_ARGS ?=
PPE_EXTRACT_ARGS ?=
PPE_EVAL_ARGS ?=
PPE_ABLATION_ARGS ?=
PPE_EXPORT_ARGS ?=
PPE_TRAIN_ARGS ?=

setup:
	bash scripts/setup_env.sh

verify:
	$(PYTHON_BIN) scripts/verify_environment.py

download-datasets:
	$(PYTHON_BIN) scripts/download_datasets.py

dataset-dry-run:
	$(PYTHON_BIN) scripts/download_datasets.py --dry-run

download-samples:
	$(PYTHON_BIN) scripts/download_sample_videos.py

check-dataset-access:
	$(PYTHON_BIN) scripts/check_dataset_access.py

run-api:
	$(PYTHON_BIN) -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000 --reload

run-web:
	cd apps/web && npm run dev

build-web:
	cd apps/web && npm run build

process-sample: download-samples
	$(PYTHON_BIN) -m src.video.process_video \
		--input data/raw/sample.mp4 \
		--run-dir data/processed/cli_runs/sample \
		--video-id sample \
		--detector mock \
		--tracker simple_iou

extract-person-evaluation-frames:
	$(PYTHON_BIN) scripts/extract_person_evaluation_frames.py $(PERSON_EXTRACT_ARGS)

evaluate-person-detection:
	$(PYTHON_BIN) scripts/evaluate_person_detection.py $(PERSON_EVAL_ARGS)

benchmark-person-detection:
	$(PYTHON_BIN) scripts/benchmark_person_detection.py $(PERSON_BENCHMARK_ARGS)

extract-ppe-evaluation-frames:
	$(PYTHON_BIN) scripts/extract_ppe_evaluation_frames.py $(PPE_EXTRACT_ARGS)

evaluate-ppe-detection:
	$(PYTHON_BIN) scripts/evaluate_ppe_detection.py $(PPE_EVAL_ARGS)

ablate-ppe:
	$(PYTHON_BIN) scripts/evaluate_ppe_detection.py --all-variants $(PPE_ABLATION_ARGS)

export-ppe-training-dataset:
	$(PYTHON_BIN) scripts/export_ppe_training_dataset.py $(PPE_EXPORT_ARGS)

train-ppe-detector:
	$(PYTHON_BIN) scripts/train_ppe_detector.py $(PPE_TRAIN_ARGS)

test:
	$(PYTHON_BIN) -m pytest

lint:
	$(PYTHON_BIN) -m ruff check src apps/api scripts tests
	cd apps/web && npm run lint

format:
	$(PYTHON_BIN) -m ruff format src apps/api scripts tests
	cd apps/web && npm run format

check: verify lint test build-web
