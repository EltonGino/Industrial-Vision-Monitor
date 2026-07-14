from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_DIRECTORIES = (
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
)


def project_path(*parts: str) -> Path:
    return PROJECT_ROOT.joinpath(*parts)


def ensure_required_directories() -> None:
    for relative_path in REQUIRED_DIRECTORIES:
        project_path(relative_path).mkdir(parents=True, exist_ok=True)
