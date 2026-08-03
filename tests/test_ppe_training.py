from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from src.training import (
    CANONICAL_PPE_CLASSES,
    PPETrainingConfig,
    PPETrainingError,
    PretrainedWeightsConfig,
    build_ppe_training_plan,
    load_ppe_training_config,
    run_ppe_training,
    validate_ppe_dataset_yaml,
)

ROOT = Path(__file__).resolve().parents[1]


def test_checked_in_training_config_uses_cautious_reproducible_defaults() -> None:
    config = load_ppe_training_config(ROOT / "configs/ppe_training.yaml")

    assert config.imgsz == 896
    assert config.mosaic == 0.5
    assert config.seed == 42
    assert config.deterministic is True
    assert config.pretrained.allow_download is False


def _write_dataset(root: Path, *, names: object = CANONICAL_PPE_CLASSES) -> Path:
    dataset_root = root / "dataset"
    for split in ("train", "val", "test"):
        images = dataset_root / "images" / split
        labels = dataset_root / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        assert cv2.imwrite(str(images / f"{split}.png"), np.zeros((24, 32, 3), dtype=np.uint8))
        (labels / f"{split}.txt").write_text(
            "0 0.50000000 0.50000000 0.25000000 0.25000000\n",
            encoding="utf-8",
        )
    path = dataset_root / "dataset.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": list(names) if isinstance(names, tuple) else names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    return path


def _config(dataset: Path, root: Path) -> PPETrainingConfig:
    return PPETrainingConfig(
        dataset_yaml=str(dataset),
        runs_dir=str(root / "training-runs"),
        experiment_name="unit-test",
        pretrained=PretrainedWeightsConfig(source="weights.pt"),
        batch=2,
        imgsz=640,
        epochs=3,
        patience=1,
        freeze=5,
        mosaic=0.5,
        close_mosaic=1,
        seed=7,
        deterministic=True,
    )


def test_checked_in_training_config_builds_no_model_when_dataset_is_overridden(
    tmp_path: Path,
) -> None:
    dataset = _write_dataset(tmp_path)
    config = _config(dataset, tmp_path)

    plan = build_ppe_training_plan(config, tmp_path)

    assert plan.dataset.class_names == CANONICAL_PPE_CLASSES
    assert len(plan.dataset.dataset_yaml_sha256) == 64
    assert len(plan.dataset.dataset_content_sha256) == 64
    assert plan.run_dir == (tmp_path / "training-runs/unit-test").resolve()
    assert plan.to_dict()["weights_resolution"] == "deferred_until_explicit_training"
    assert not plan.runs_dir.exists()


def test_dataset_accepts_indexed_names_but_requires_exact_order(tmp_path: Path) -> None:
    indexed = {index: name for index, name in enumerate(CANONICAL_PPE_CLASSES)}
    valid = validate_ppe_dataset_yaml(_write_dataset(tmp_path / "valid", names=indexed))

    assert valid.class_names == CANONICAL_PPE_CLASSES

    wrong_order = list(CANONICAL_PPE_CLASSES)
    wrong_order[0], wrong_order[1] = wrong_order[1], wrong_order[0]
    invalid_path = _write_dataset(tmp_path / "invalid", names=wrong_order)
    with pytest.raises(PPETrainingError, match="exactly match this ordered taxonomy"):
        validate_ppe_dataset_yaml(invalid_path)


def test_dataset_rejects_missing_split_path(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path)
    document = yaml.safe_load(path.read_text(encoding="utf-8"))
    document["val"] = "images/missing"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")

    with pytest.raises(PPETrainingError, match="do not exist"):
        validate_ppe_dataset_yaml(path)


def test_dataset_rejects_missing_label_and_invalid_normalized_box(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path)
    train_label = path.parent / "labels/train/train.txt"
    train_label.unlink()
    with pytest.raises(PPETrainingError, match="no matching YOLO label"):
        validate_ppe_dataset_yaml(path)

    train_label.write_text("10 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(PPETrainingError, match="outside 0-9"):
        validate_ppe_dataset_yaml(path)

    train_label.write_text("0 0.95 0.5 0.2 0.2\n", encoding="utf-8")
    with pytest.raises(PPETrainingError, match="extends outside"):
        validate_ppe_dataset_yaml(path)


def test_dataset_rejects_empty_required_split(tmp_path: Path) -> None:
    path = _write_dataset(tmp_path)
    (path.parent / "images/train/train.png").unlink()
    (path.parent / "labels/train/train.txt").unlink()

    with pytest.raises(PPETrainingError, match="train.*no supported images"):
        validate_ppe_dataset_yaml(path)


def test_training_output_must_stay_inside_project_root(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path)
    config = _config(dataset, tmp_path)
    outside = tmp_path.parent / "outside-training-runs"
    unsafe = replace(config, runs_dir=str(outside))

    with pytest.raises(PPETrainingError, match="outside the configured local root"):
        build_ppe_training_plan(unsafe, tmp_path)


def test_run_requires_authorization_before_resolving_weights(tmp_path: Path) -> None:
    plan = build_ppe_training_plan(_config(_write_dataset(tmp_path), tmp_path), tmp_path)
    resolver_called = False

    def resolver(_: object) -> Path:
        nonlocal resolver_called
        resolver_called = True
        raise AssertionError("must not resolve")

    with pytest.raises(PPETrainingError, match="not authorized"):
        run_ppe_training(
            plan,
            acknowledged_training_terms=False,
            weights_resolver=resolver,
        )
    assert resolver_called is False


def test_run_rejects_dataset_changed_after_plan_before_loading_weights(tmp_path: Path) -> None:
    dataset = _write_dataset(tmp_path)
    plan = build_ppe_training_plan(_config(dataset, tmp_path), tmp_path)
    (dataset.parent / "labels/train/train.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    resolver_called = False

    def resolver(_: object) -> Path:
        nonlocal resolver_called
        resolver_called = True
        raise AssertionError("must not resolve changed dataset")

    with pytest.raises(PPETrainingError, match="changed after the dry-run plan"):
        run_ppe_training(
            plan,
            acknowledged_training_terms=True,
            weights_resolver=resolver,
        )
    assert resolver_called is False


def test_successful_injected_training_writes_manifest_and_best_weights(tmp_path: Path) -> None:
    plan = build_ppe_training_plan(_config(_write_dataset(tmp_path), tmp_path), tmp_path)
    pretrained = tmp_path / "weights.pt"
    pretrained.write_bytes(b"pretrained")
    calls: dict[str, object] = {}

    class FakeModel:
        trainer: object | None = None

        def train(self, **kwargs: object) -> object:
            calls.update(kwargs)
            best = plan.run_dir / "weights/best.pt"
            best.parent.mkdir(parents=True)
            best.write_bytes(b"fine-tuned")
            self.trainer = SimpleNamespace(best=best)
            return SimpleNamespace(save_dir=plan.run_dir)

    def factory(path: str) -> FakeModel:
        calls["model_path"] = path
        return FakeModel()

    result = run_ppe_training(
        plan,
        acknowledged_training_terms=True,
        model_factory=factory,
        weights_resolver=lambda _: pretrained,
    )

    assert calls["model_path"] == str(pretrained)
    assert calls["data"] == str(plan.dataset.yaml_path)
    assert calls["freeze"] == 5
    assert result.best_weights.read_bytes() == b"fine-tuned"
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["authorization"]["training_terms_acknowledged"] is True
    assert manifest["dataset"]["class_names"] == list(CANONICAL_PPE_CLASSES)
    assert len(manifest["dataset"]["integrity"]["dataset_yaml_sha256"]) == 64
    assert len(manifest["dataset"]["integrity"]["dataset_content_sha256"]) == 64
    assert manifest["artifacts"]["best_weights"] == str(result.best_weights)
    assert len(manifest["artifacts"]["best_weights_sha256"]) == 64


def test_cli_defaults_to_dry_run_and_never_calls_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dataset = _write_dataset(tmp_path)
    config = tmp_path / "training.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "ppe_training": {
                    "dataset_yaml": str(dataset),
                    "runs_dir": "data/processed/training/test-runs",
                    "experiment_name": "dry-run",
                    "pretrained": {"source": "missing.pt", "allow_download": False},
                    "parameters": {"epochs": 2, "close_mosaic": 1},
                }
            }
        ),
        encoding="utf-8",
    )
    module_path = ROOT / "scripts/train_ppe_detector.py"
    spec = importlib.util.spec_from_file_location("train_ppe_detector_test", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "run_ppe_training",
        lambda *_args, **_kwargs: pytest.fail("dry run must not train"),
    )

    assert module.main(["--config", str(config)]) == 0

    output = capsys.readouterr().out
    assert '"mode": "dry_run"' in output
    assert "no weights were downloaded or loaded" in output
