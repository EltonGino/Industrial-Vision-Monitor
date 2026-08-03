from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol


class EvaluationFrameReference(Protocol):
    """Minimum frame provenance shared by person and PPE manifests."""

    source_video: str
    frame_index: int
    image_path: str | None
    image_sha256: str | None
    source_sha256: str | None


class OpenCvFrameLoader:
    """Load manifest frames from extracted images or their source videos."""

    def __init__(self, root_dir: Path, *, cv2_module: Any | None = None) -> None:
        self.root_dir = root_dir
        self._cv2 = cv2_module
        self._captures: dict[Path, Any] = {}
        self._verified_hashes: dict[Path, str] = {}

    def __enter__(self) -> OpenCvFrameLoader:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def load(self, entry: EvaluationFrameReference) -> Any:
        cv2 = self._cv2 or _import_cv2()
        if entry.image_path:
            image_path = resolve_local_path(entry.image_path, self.root_dir)
            self._verify_hash(
                image_path,
                getattr(entry, "image_sha256", None),
                "evaluation image",
            )
            frame = cv2.imread(str(image_path))
            if frame is None:
                raise ValueError(f"Could not read extracted evaluation image: {image_path}")
            return frame

        video_path = resolve_local_path(entry.source_video, self.root_dir)
        self._verify_hash(
            video_path,
            getattr(entry, "source_sha256", None),
            "evaluation source video",
        )
        capture = self._captures.get(video_path)
        if capture is None:
            if not video_path.is_file():
                raise FileNotFoundError(f"Evaluation source video does not exist: {video_path}")
            capture = cv2.VideoCapture(str(video_path))
            if not capture.isOpened():
                capture.release()
                raise ValueError(f"Could not open evaluation source video: {video_path}")
            self._captures[video_path] = capture
        capture.set(cv2.CAP_PROP_POS_FRAMES, entry.frame_index)
        ok, frame = capture.read()
        if not ok or frame is None:
            raise ValueError(
                f"Could not read frame {entry.frame_index} from evaluation source: {video_path}"
            )
        return frame

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        self._captures.clear()
        self._verified_hashes.clear()

    def _verify_hash(self, path: Path, expected: str | None, label: str) -> None:
        if expected is None:
            return
        if not path.is_file():
            raise FileNotFoundError(f"{label.capitalize()} does not exist: {path}")
        actual = self._verified_hashes.get(path)
        if actual is None:
            actual = sha256_file(path)
            self._verified_hashes[path] = actual
        if actual != expected:
            raise ValueError(
                f"{label.capitalize()} SHA-256 changed after annotation: {path}. Expected "
                f"{expected}, found {actual}. Re-extract and re-review instead of using stale "
                "ground truth."
            )


def resolve_local_path(value: str | Path, root_dir: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root_dir / path


def portable_path(path: Path, root_dir: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root_dir.resolve()).as_posix()
    except ValueError:
        return str(resolved)


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - setup installs OpenCV
        raise RuntimeError("OpenCV is required for person evaluation frame access.") from exc
    return cv2
