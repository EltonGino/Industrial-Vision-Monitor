from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DIRS = [
    "apps/api",
    "apps/web",
    "src/detection",
    "src/tracking",
    "src/ppe",
    "src/video",
    "src/rules",
    "src/events",
    "src/analytics",
    "src/storage",
    "src/utils",
    "configs",
    "models",
    "data/raw",
    "data/raw/uploads",
    "data/processed",
    "data/processed/runs",
    "data/samples",
    "scripts",
    "tests",
    "docs",
]

REQUIRED_FILES = [
    "requirements.txt",
    "pyproject.toml",
    "Makefile",
    "configs/app.yaml",
    "configs/detection.yaml",
    "configs/ppe_rules.yaml",
    "configs/zones.yaml",
    "apps/web/package.json",
]

PYTHON_IMPORTS = [
    "fastapi",
    "pydantic",
    "yaml",
    "cv2",
    "numpy",
    "multipart",
    "httpx2",
    "ultralytics",
    "clip",
    "supervision",
    "trackers",
    "huggingface_hub",
]


def main() -> int:
    failures: list[str] = []
    warnings: list[str] = []

    for relative in REQUIRED_DIRS:
        if not (ROOT / relative).is_dir():
            failures.append(f"Missing directory: {relative}")

    for relative in REQUIRED_FILES:
        if not (ROOT / relative).is_file():
            failures.append(f"Missing file: {relative}")

    for module in PYTHON_IMPORTS:
        if importlib.util.find_spec(module) is None:
            failures.append(f"Python dependency is not importable: {module}")

    package_json = ROOT / "apps/web/package.json"
    if package_json.exists():
        package = json.loads(package_json.read_text(encoding="utf-8"))
        for dependency in ["react", "react-dom", "vite", "typescript"]:
            if dependency not in package.get("dependencies", {}):
                failures.append(f"Frontend dependency missing from package.json: {dependency}")

    if not (ROOT / "apps/web/node_modules").exists():
        warnings.append("apps/web/node_modules is missing. Run make setup before make run-web.")

    for warning in warnings:
        print(f"WARNING: {warning}")

    if failures:
        print("Environment verification failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1

    print("Environment verification passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
