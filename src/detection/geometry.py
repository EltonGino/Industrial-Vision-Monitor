from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from src.detection.base import Detection
from src.detection.config import CoordinateMode, PersonROIConfig, ROIShape

FrameSize = tuple[int, int]
Box = tuple[int, int, int, int]
Point = tuple[int, int]


@dataclass(frozen=True)
class CropRegion:
    """A full-frame crop window with optional polygon boundaries."""

    name: str
    kind: str
    bbox: Box
    polygon: tuple[Point, ...] | None = None

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]


def clip_bbox(bbox: Sequence[float | int], frame_size: FrameSize) -> Box | None:
    """Clip an xyxy box to a frame, returning ``None`` for invalid/empty boxes."""

    if len(bbox) != 4:
        return None
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("Frame width and height must be positive.")
    values = tuple(float(value) for value in bbox)
    if not all(math.isfinite(value) for value in values):
        return None
    x1, y1, x2, y2 = values
    left = max(0, min(width, math.floor(x1)))
    top = max(0, min(height, math.floor(y1)))
    right = max(0, min(width, math.ceil(x2)))
    bottom = max(0, min(height, math.ceil(y2)))
    if right <= left or bottom <= top:
        return None
    return (left, top, right, bottom)


def clip_detection(detection: Detection, frame_size: FrameSize) -> Detection | None:
    clipped = clip_bbox(detection.bbox, frame_size)
    if clipped is None:
        return None
    original = tuple(detection.bbox)
    metadata = dict(detection.metadata)
    if clipped != original:
        metadata["bbox_clipped"] = True
        metadata["unclipped_bbox"] = list(original)
    return Detection(detection.class_name, detection.confidence, list(clipped), metadata)


def generate_overlapping_tiles(
    frame_size: FrameSize,
    tile_size: int | tuple[int, int],
    overlap: float,
) -> tuple[CropRegion, ...]:
    """Generate deterministic row-major tiles and force coverage of every border."""

    frame_width, frame_height = frame_size
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame width and height must be positive.")
    tile_width, tile_height = _size_pair(tile_size)
    if tile_width <= 0 or tile_height <= 0:
        raise ValueError("Tile width and height must be positive.")
    if not 0.0 <= overlap <= 0.9:
        raise ValueError("Tile overlap must be between 0 and 0.9 inclusive.")

    effective_width = min(tile_width, frame_width)
    effective_height = min(tile_height, frame_height)
    x_positions = _axis_positions(frame_width, effective_width, overlap)
    y_positions = _axis_positions(frame_height, effective_height, overlap)
    tiles: list[CropRegion] = []
    for row, y1 in enumerate(y_positions):
        for column, x1 in enumerate(x_positions):
            x2 = min(frame_width, x1 + effective_width)
            y2 = min(frame_height, y1 + effective_height)
            tiles.append(
                CropRegion(
                    name=f"tile_r{row:03d}_c{column:03d}",
                    kind="tile",
                    bbox=(x1, y1, x2, y2),
                )
            )
    return tuple(tiles)


def resolve_roi(roi: PersonROIConfig, frame_size: FrameSize) -> CropRegion | None:
    """Resolve a configured ROI to clipped full-frame pixel coordinates."""

    if not roi.enabled:
        return None
    width, height = frame_size
    if width <= 0 or height <= 0:
        raise ValueError("Frame width and height must be positive.")

    if roi.shape is ROIShape.RECTANGLE:
        values = tuple(float(value) for value in roi.coordinates)
        if roi.coordinate_mode is CoordinateMode.NORMALIZED:
            values = (
                values[0] * width,
                values[1] * height,
                values[2] * width,
                values[3] * height,
            )
        clipped = clip_bbox(values, frame_size)
        if clipped is None:
            raise ValueError(
                f"Enabled ROI '{roi.name}' resolves to an empty or out-of-frame rectangle "
                f"for frame size {width}x{height}."
            )
        return CropRegion(name=roi.name, kind="roi", bbox=clipped)

    raw_points = tuple((float(point[0]), float(point[1])) for point in roi.coordinates)
    if roi.coordinate_mode is CoordinateMode.NORMALIZED:
        raw_points = tuple((x * width, y * height) for x, y in raw_points)
    points = tuple(
        (
            max(0, min(width, int(round(x)))),
            max(0, min(height, int(round(y)))),
        )
        for x, y in raw_points
    )
    if len(set(points)) < 3:
        raise ValueError(
            f"Enabled ROI '{roi.name}' collapses after clipping for frame size {width}x{height}."
        )
    bounds = clip_bbox(
        (
            min(point[0] for point in points),
            min(point[1] for point in points),
            max(point[0] for point in points),
            max(point[1] for point in points),
        ),
        frame_size,
    )
    if bounds is None or abs(_polygon_area(points)) < 1.0:
        raise ValueError(
            f"Enabled ROI '{roi.name}' resolves to an empty or out-of-frame polygon "
            f"for frame size {width}x{height}."
        )
    return CropRegion(name=roi.name, kind="roi", bbox=bounds, polygon=points)


def extract_crop(frame: Any, region: CropRegion) -> Any:
    """Extract a crop, masking pixels outside polygon ROIs when OpenCV is available."""

    x1, y1, x2, y2 = region.bbox
    crop = frame[y1:y2, x1:x2].copy()
    if region.polygon is None or getattr(crop, "size", 0) == 0:
        return crop

    try:
        import cv2
        import numpy as np
    except ImportError:  # pragma: no cover - normal project setup includes both
        return crop
    local_points = np.asarray(
        [[point_x - x1, point_y - y1] for point_x, point_y in region.polygon],
        dtype=np.int32,
    )
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [local_points], 255)
    return cv2.bitwise_and(crop, crop, mask=mask)


def map_bbox_to_frame(
    local_bbox: Sequence[float | int],
    region: CropRegion,
    frame_size: FrameSize,
) -> Box | None:
    if len(local_bbox) != 4:
        return None
    offset_x, offset_y = region.bbox[:2]
    mapped = (
        float(local_bbox[0]) + offset_x,
        float(local_bbox[1]) + offset_y,
        float(local_bbox[2]) + offset_x,
        float(local_bbox[3]) + offset_y,
    )
    return clip_bbox(mapped, frame_size)


def map_detection_to_frame(
    detection: Detection,
    region: CropRegion,
    frame_size: FrameSize,
) -> Detection | None:
    mapped = map_bbox_to_frame(detection.bbox, region, frame_size)
    if mapped is None:
        return None
    if region.polygon is not None and not point_in_polygon(_box_center(mapped), region.polygon):
        return None
    metadata = dict(detection.metadata)
    metadata.update(
        {
            "source_kind": region.kind,
            "source_id": region.name,
            "crop_bbox": list(region.bbox),
            "local_bbox": list(detection.bbox),
        }
    )
    return Detection(detection.class_name, detection.confidence, list(mapped), metadata)


def point_in_polygon(point: tuple[float, float], polygon: Sequence[Point]) -> bool:
    """Boundary-inclusive ray casting test."""

    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        x1, y1 = previous
        x2, y2 = current
        if _point_on_segment(point, previous, current):
            return True
        if (y1 > y) != (y2 > y):
            crossing_x = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < crossing_x:
                inside = not inside
        previous = current
    return inside


def frame_size_from_image(frame: Any) -> FrameSize | None:
    shape = getattr(frame, "shape", None)
    if shape is None or len(shape) < 2:
        return None
    height, width = shape[:2]
    if int(width) <= 0 or int(height) <= 0:
        return None
    return (int(width), int(height))


def _axis_positions(total: int, window: int, overlap: float) -> tuple[int, ...]:
    if window >= total:
        return (0,)
    step = max(1, int(round(window * (1.0 - overlap))))
    last = total - window
    positions = list(range(0, last + 1, step))
    if positions[-1] != last:
        positions.append(last)
    return tuple(positions)


def _size_pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return (value, value) if isinstance(value, int) else value


def _polygon_area(points: Sequence[Point]) -> float:
    return (
        sum(
            first[0] * second[1] - second[0] * first[1]
            for first, second in zip(points, (*points[1:], points[0]), strict=True)
        )
        / 2.0
    )


def _box_center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def _point_on_segment(
    point: tuple[float, float], start: Point, end: Point, tolerance: float = 1e-6
) -> bool:
    x, y = point
    x1, y1 = start
    x2, y2 = end
    cross = (x - x1) * (y2 - y1) - (y - y1) * (x2 - x1)
    if abs(cross) > tolerance:
        return False
    return (
        min(x1, x2) - tolerance <= x <= max(x1, x2) + tolerance
        and min(y1, y2) - tolerance <= y <= max(y1, y2) + tolerance
    )
