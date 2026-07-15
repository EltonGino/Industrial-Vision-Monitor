from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "data/dataset_manifest.json"
DOWNLOAD_CACHE = ROOT / "data/raw/.downloads"


@dataclass(frozen=True)
class DatasetSpec:
    slug: str
    name: str
    source: str
    local_path: str
    license: str
    expected_files: tuple[str, ...]
    automatic: bool
    notes: str


DATASETS = (
    DatasetSpec(
        slug="safe-unsafe",
        name="Safe and Unsafe Behaviours",
        source="https://huggingface.co/datasets/Voxel51/Safe_and_Unsafe_Behaviours",
        local_path="data/raw/safe_unsafe_behaviours",
        license="Verify the dataset card before redistribution or training",
        expected_files=("README.md", "data"),
        automatic=True,
        notes="Public Hugging Face dataset used for industrial video pipeline validation.",
    ),
    DatasetSpec(
        slug="construction-ppe",
        name="Construction-PPE",
        source="https://docs.ultralytics.com/datasets/detect/construction-ppe/",
        local_path="data/raw/construction_ppe",
        license="AGPL-3.0",
        expected_files=("images/train", "images/val", "labels/train", "labels/val"),
        automatic=True,
        notes="Official 1,416-image Ultralytics PPE dataset (approximately 178 MB).",
    ),
    DatasetSpec(
        slug="sh17",
        name="SH17 Dataset",
        source="https://github.com/ahmadmughees/SH17dataset",
        local_path="data/raw/sh17",
        license="CC BY-NC-SA 4.0 plus source-image terms",
        expected_files=("images", "labels", "sh17.yaml"),
        automatic=False,
        notes="Images/labels are distributed through Kaggle and require license review.",
    ),
    DatasetSpec(
        slug="ipad",
        name="IPAD",
        source="https://ljf1113.github.io/IPAD_VAD/",
        local_path="data/raw/ipad",
        license="Review and accept the publisher's dataset terms",
        expected_files=("README.md",),
        automatic=False,
        notes="Advanced anomaly dataset; not needed for the PPE vertical slice.",
    ),
    DatasetSpec(
        slug="tomie",
        name="TOMIE",
        source="https://link.springer.com/article/10.1186/s13640-024-00623-6",
        local_path="data/raw/tomie",
        license="Review the paper and dataset distribution terms",
        expected_files=("README.md",),
        automatic=False,
        notes="Tracking/logistics dataset whose distribution must be confirmed manually.",
    ),
    DatasetSpec(
        slug="roboflow-ppe",
        name="Roboflow Universe PPE Datasets",
        source="https://universe.roboflow.com/browse/manufacturing/ppe",
        local_path="data/raw/roboflow_ppe",
        license="Dataset-specific; must be reviewed before download",
        expected_files=("README.dataset.txt",),
        automatic=False,
        notes="Choose a specific compatible dataset/version before using an API key.",
    ),
)


def load_local_env(path: Path = ROOT / ".env") -> None:
    """Load simple KEY=VALUE entries without overriding the calling shell."""

    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        os.environ.setdefault(key, value.strip().strip("'\""))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download approved public project datasets.")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[item.slug for item in DATASETS] + ["automatic", "all"],
        help="Dataset slug to process. Repeat for multiple; default is automatic datasets.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Show actions without downloading.")
    parser.add_argument("--force", action="store_true", help="Re-download existing datasets.")
    return parser.parse_args()


def main() -> int:
    load_local_env()
    args = parse_args()
    requested = _selected_slugs(args.dataset)
    previous = _read_previous_entries()
    entries: list[dict[str, object]] = []
    failures = 0

    for spec in DATASETS:
        target = ROOT / spec.local_path
        if spec.slug not in requested:
            entries.append(previous.get(spec.slug, _manifest_entry(spec, "not_downloaded")))
            continue

        print(f"\n{spec.name}")
        print(f"  source: {spec.source}")
        print(f"  license: {spec.license}")
        print(f"  expected folder: {spec.local_path}")
        print(f"  expected files: {', '.join(spec.expected_files)}")

        if not spec.automatic:
            notes = _manual_instructions(spec)
            print(f"  manual action required: {notes}")
            entries.append(_manifest_entry(spec, "manual_action_required", notes=notes))
            continue

        if args.dry_run:
            print("  dry run: download skipped")
            entries.append(_manifest_entry(spec, "dry_run", notes="Download not executed."))
            continue

        if not args.force and _expected_files_exist(target, spec.expected_files):
            print("  already downloaded and verified")
            entries.append(_manifest_entry(spec, "downloaded", notes="Existing files verified."))
            continue

        try:
            if spec.slug == "safe-unsafe":
                _download_huggingface_dataset(target)
            elif spec.slug == "construction-ppe":
                _download_construction_ppe(target)
            else:  # pragma: no cover - guarded by the registry
                raise RuntimeError(f"No automatic downloader for {spec.slug}")
            missing = _missing_expected_files(target, spec.expected_files)
            if missing:
                raise RuntimeError(f"download finished but expected files are missing: {missing}")
            print("  downloaded and verified")
            entries.append(_manifest_entry(spec, "downloaded", notes="Downloaded and verified."))
        except Exception as exc:  # scripts must report external failures clearly
            failures += 1
            notes = f"Automatic download failed: {type(exc).__name__}: {exc}"
            print(f"  ERROR: {notes}")
            print(
                "  Re-run this dataset after checking connectivity, disk space, and source terms."
            )
            entries.append(_manifest_entry(spec, "failed", notes=notes))

    _write_manifest(entries)
    print(f"\nWrote {MANIFEST_PATH.relative_to(ROOT)}")
    return 1 if failures else 0


def _selected_slugs(raw: list[str] | None) -> set[str]:
    selected = raw or ["automatic"]
    if "all" in selected:
        return {item.slug for item in DATASETS}
    result = (
        {item.slug for item in DATASETS if item.automatic} if "automatic" in selected else set()
    )
    result.update(item for item in selected if item not in {"automatic", "all"})
    return result


def _download_huggingface_dataset(target: Path) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - setup installs this dependency
        raise RuntimeError("huggingface-hub is missing; run make setup") from exc

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id="Voxel51/Safe_and_Unsafe_Behaviours",
        repo_type="dataset",
        local_dir=target,
        token=os.getenv("HF_TOKEN") or None,
    )


def _download_construction_ppe(target: Path) -> None:
    url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/construction-ppe.zip"
    DOWNLOAD_CACHE.mkdir(parents=True, exist_ok=True)
    archive = DOWNLOAD_CACHE / "construction-ppe.zip"
    print(f"  downloading {url}")
    urllib.request.urlretrieve(url, archive)  # noqa: S310 - fixed trusted HTTPS source
    if archive.stat().st_size == 0:
        raise RuntimeError("downloaded archive is empty")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="construction-ppe-", dir=target.parent) as temp_name:
        temp_dir = Path(temp_name)
        with zipfile.ZipFile(archive) as bundle:
            _safe_extract(bundle, temp_dir)
        roots = [item for item in temp_dir.iterdir() if item.name != "__MACOSX"]
        source_root = roots[0] if len(roots) == 1 and roots[0].is_dir() else temp_dir
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        for item in source_root.iterdir():
            destination = target / item.name
            if item.is_dir():
                shutil.copytree(item, destination, dirs_exist_ok=True)
            else:
                shutil.copy2(item, destination)
    archive.unlink(missing_ok=True)


def _safe_extract(bundle: zipfile.ZipFile, destination: Path) -> None:
    destination = destination.resolve()
    for member in bundle.infolist():
        member_path = (destination / member.filename).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise RuntimeError(f"unsafe path in archive: {member.filename}")
    bundle.extractall(destination)


def _manual_instructions(spec: DatasetSpec) -> str:
    if spec.slug == "sh17":
        return (
            "Review the CC BY-NC-SA 4.0 and Pexels terms, download the dataset from the "
            "project's Kaggle link, and place images/, labels/, and sh17.yaml in "
            f"{spec.local_path}."
        )
    if spec.slug == "roboflow-ppe":
        return (
            "Choose one named dataset and version, verify its license, export YOLO format, "
            f"and record its identity in {spec.local_path}/README.dataset.txt."
        )
    return (
        f"Review the terms at {spec.source}, obtain access from the publisher, and place the "
        f"documented files in {spec.local_path}."
    )


def _manifest_entry(
    spec: DatasetSpec,
    status: str,
    *,
    notes: str | None = None,
) -> dict[str, object]:
    payload = asdict(spec)
    payload.update(
        {
            "expected_files": list(spec.expected_files),
            "status": status,
            "requires_auth": spec.slug in {"sh17", "roboflow-ppe"},
            "notes": notes or spec.notes,
        }
    )
    return payload


def _read_previous_entries() -> dict[str, dict[str, object]]:
    if not MANIFEST_PATH.exists():
        return {}
    try:
        payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        return {
            str(item.get("slug")): item
            for item in payload.get("datasets", [])
            if isinstance(item, dict) and item.get("slug")
        }
    except (json.JSONDecodeError, OSError):
        return {}


def _expected_files_exist(target: Path, expected: tuple[str, ...]) -> bool:
    return target.is_dir() and not _missing_expected_files(target, expected)


def _missing_expected_files(target: Path, expected: tuple[str, ...]) -> list[str]:
    return [relative for relative in expected if not (target / relative).exists()]


def _write_manifest(entries: list[dict[str, object]]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"updated_at": datetime.now(timezone.utc).isoformat(), "datasets": entries}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
