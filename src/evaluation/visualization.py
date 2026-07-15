from __future__ import annotations

from pathlib import Path
from typing import Any

from src.evaluation.manifest import PersonBox
from src.evaluation.matching import BoxMatchingResult, PersonPrediction


def write_person_comparison_image(
    *,
    frame: Any,
    ground_truth: tuple[PersonBox, ...],
    predictions: tuple[PersonPrediction, ...],
    matching: BoxMatchingResult,
    output_path: Path,
    cv2_module: Any | None = None,
) -> None:
    """Write side-by-side manual ground truth and prediction overlays."""

    cv2 = cv2_module or _import_cv2()
    expected_panel = frame.copy()
    prediction_panel = frame.copy()
    matched_ground_truth = {match.ground_truth_index for match in matching.matches}
    matched_predictions = {match.prediction_index for match in matching.matches}

    _title(cv2, expected_panel, "Manual person boxes")
    for index, box in enumerate(ground_truth):
        color = (40, 200, 40) if index in matched_ground_truth else (20, 20, 230)
        _box(cv2, expected_panel, box, color, f"GT {index}")

    _title(cv2, prediction_panel, "Person predictions")
    for index, prediction in enumerate(predictions):
        color = (40, 200, 40) if index in matched_predictions else (20, 140, 255)
        _box(
            cv2,
            prediction_panel,
            prediction.bbox,
            color,
            f"P {index} {prediction.confidence:.2f}",
        )

    comparison = cv2.hconcat([expected_panel, prediction_panel])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), comparison):
        raise RuntimeError(f"Could not write person comparison image: {output_path}")


def _box(cv2: Any, image: Any, box: PersonBox, color: tuple[int, int, int], label: str) -> None:
    start = (int(round(box.x1)), int(round(box.y1)))
    end = (int(round(box.x2)), int(round(box.y2)))
    cv2.rectangle(image, start, end, color, 2)
    cv2.putText(
        image,
        label,
        (start[0], max(15, start[1] - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def _title(cv2: Any, image: Any, label: str) -> None:
    cv2.rectangle(image, (0, 0), (280, 30), (16, 16, 16), -1)
    cv2.putText(
        image,
        label,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )


def _import_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - setup installs OpenCV
        raise RuntimeError("OpenCV is required to create comparison images.") from exc
    return cv2
