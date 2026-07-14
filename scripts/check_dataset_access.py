from __future__ import annotations

import os
from pathlib import Path

from download_datasets import DATASETS, load_local_env

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    load_local_env()
    print("Dataset access and local-layout check")
    print(
        "- Safe and Unsafe Behaviours: public; HF_TOKEN is optional "
        f"({'set' if os.getenv('HF_TOKEN') else 'not set'})."
    )
    kaggle_ready = bool(os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"))
    print(f"- SH17 Kaggle credentials: {'present' if kaggle_ready else 'not set'}.")
    print(
        "- Roboflow API key: "
        f"{'present' if os.getenv('ROBOFLOW_API_KEY') else 'not set'}; "
        "a specific licensed dataset/version is still required."
    )

    for spec in DATASETS:
        target = ROOT / spec.local_path
        missing = [item for item in spec.expected_files if not (target / item).exists()]
        if not target.exists():
            status = "folder missing"
        elif missing:
            status = f"incomplete; missing {', '.join(missing)}"
        else:
            status = "expected layout present"
        print(f"- {spec.name}: {status} ({spec.local_path})")

    print("Run `make download-datasets` for approved automatic sources.")
    print("Use `python scripts/download_datasets.py --dataset <slug> --dry-run` to inspect one.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
