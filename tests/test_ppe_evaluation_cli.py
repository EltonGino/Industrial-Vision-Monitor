from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_cli() -> object:
    module_path = ROOT / "scripts/evaluate_ppe_detection.py"
    spec = importlib.util.spec_from_file_location("evaluate_ppe_detection_test", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ppe_evaluation_cli_lists_variants_without_loading_models(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_cli()

    assert module.main(["--list-variants"]) == 0  # type: ignore[attr-defined]

    output = capsys.readouterr().out
    assert "baseline" in output
    assert "resolution_1280" in output
    assert "thresholds_higher" in output


def test_ppe_evaluation_cli_guards_held_out_test_before_manifest_or_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_cli()

    assert module.main(["--split", "test"]) == 2  # type: ignore[attr-defined]

    error = capsys.readouterr().err
    assert "--allow-test-split" in error


def test_ppe_evaluation_cli_requires_frozen_hashes_before_manifest_or_model(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = _load_cli()

    assert module.main(["--split", "test", "--allow-test-split"]) == 2  # type: ignore[attr-defined]

    error = capsys.readouterr().err
    assert "--expected-variant-hash" in error


def test_held_out_output_guard_refuses_overwrite(tmp_path: Path) -> None:
    module = _load_cli()
    existing = tmp_path / "ppe_evaluation_baseline.json"
    existing.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Refusing to overwrite"):
        module._refuse_existing_test_outputs(tmp_path, "baseline")  # type: ignore[attr-defined]
