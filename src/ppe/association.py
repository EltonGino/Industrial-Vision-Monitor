from __future__ import annotations

from dataclasses import dataclass

from src.detection.base import Detection
from src.ppe.profile import PPE_ITEMS, PPEState, PPEStatus
from src.tracking.base import Track

REGION_MAPPING = {
    "helmet": "head",
    "goggles": "head",
    "vest": "torso",
    "gloves": "arms",
    "boots": "feet",
}

NEGATIVE_CLASS_MAPPING = {
    "helmet": {"no_helmet", "missing_helmet"},
    "vest": {"no_vest", "missing_vest"},
    "gloves": {"no_gloves", "missing_gloves"},
    "boots": {"no_boots", "missing_boots"},
    "goggles": {"no_goggles", "no_goggle", "missing_goggles"},
}


@dataclass(frozen=True)
class PPEAssociation:
    item: str
    state: PPEState
    matched_detection: Detection | None = None
    overlap_score: float = 0.0
    evidence: str = "none"


class PPEAssociator:
    """Globally assign PPE detections to worker body regions without reuse."""

    def __init__(
        self,
        required_items: tuple[str, ...] = ("helmet", "vest"),
        min_person_height_px: int = 80,
        overlap_threshold: float = 0.25,
        detection_confidence: float = 0.5,
        absence_confidence: float = 0.6,
    ) -> None:
        self.required_items = required_items
        self.min_person_height_px = min_person_height_px
        self.overlap_threshold = overlap_threshold
        self.detection_confidence = detection_confidence
        self.absence_confidence = absence_confidence

    def associate(
        self,
        track: Track,
        detections: list[Detection],
        frame_size: tuple[int, int] | None = None,
    ) -> dict[str, PPEAssociation]:
        return self.associate_all([track], detections, frame_size=frame_size).get(
            track.track_id, {}
        )

    def associate_all(
        self,
        tracks: list[Track],
        detections: list[Detection],
        *,
        frame_size: tuple[int, int] | None = None,
    ) -> dict[int, dict[str, PPEAssociation]]:
        assigned: dict[tuple[int, str], tuple[Detection, float, str]] = {}

        for item in PPE_ITEMS:
            positives = [
                detection
                for detection in detections
                if detection.class_name == item
                and detection.confidence >= self.detection_confidence
            ]
            negatives = [
                detection
                for detection in detections
                if detection.class_name in NEGATIVE_CLASS_MAPPING[item]
                and detection.confidence >= self.detection_confidence
            ]
            self._assign_candidates(tracks, item, positives, "positive", assigned)
            unmatched_tracks = [track for track in tracks if (track.track_id, item) not in assigned]
            self._assign_candidates(unmatched_tracks, item, negatives, "negative", assigned)

        result: dict[int, dict[str, PPEAssociation]] = {}
        for track in tracks:
            per_item: dict[str, PPEAssociation] = {}
            person_height = track.bbox[3] - track.bbox[1]
            for item in PPE_ITEMS:
                match = assigned.get((track.track_id, item))
                if match is not None:
                    detection, overlap, evidence = match
                    status = PPEStatus.PRESENT if evidence == "positive" else PPEStatus.MISSING
                    per_item[item] = PPEAssociation(
                        item=item,
                        state=PPEState(
                            status=status,
                            confidence=detection.confidence,
                            last_seen_frame=track.last_seen_frame,
                        ),
                        matched_detection=detection,
                        overlap_score=overlap,
                        evidence=evidence,
                    )
                    continue

                region = person_region(track.bbox, REGION_MAPPING[item])
                can_infer_absence = (
                    item in self.required_items
                    and person_height >= self.min_person_height_px
                    and region_is_visible(region, frame_size)
                )
                if can_infer_absence:
                    state = PPEState(
                        status=PPEStatus.MISSING,
                        confidence=self.absence_confidence,
                        last_seen_frame=track.last_seen_frame,
                    )
                    evidence = "absence"
                else:
                    state = PPEState(status=PPEStatus.UNKNOWN, confidence=0.0)
                    evidence = "insufficient_visibility"
                per_item[item] = PPEAssociation(item=item, state=state, evidence=evidence)
            result[track.track_id] = per_item
        return result

    def _assign_candidates(
        self,
        tracks: list[Track],
        item: str,
        detections: list[Detection],
        evidence: str,
        assigned: dict[tuple[int, str], tuple[Detection, float, str]],
    ) -> None:
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            region = person_region(track.bbox, REGION_MAPPING[item])
            for detection_index, detection in enumerate(detections):
                overlap = overlap_ratio(detection.bbox, region)
                if overlap >= self.overlap_threshold:
                    candidates.append((overlap, track_index, detection_index))

        used_tracks: set[int] = set()
        used_detections: set[int] = set()
        for overlap, track_index, detection_index in sorted(candidates, reverse=True):
            track = tracks[track_index]
            key = (track.track_id, item)
            if key in assigned or track_index in used_tracks or detection_index in used_detections:
                continue
            assigned[key] = (detections[detection_index], overlap, evidence)
            used_tracks.add(track_index)
            used_detections.add(detection_index)


def person_region(person_bbox: list[int], region_name: str) -> list[int]:
    x1, y1, x2, y2 = person_bbox
    height = y2 - y1
    width = x2 - x1

    if region_name == "head":
        return [x1, y1, x2, y1 + int(height * 0.25)]
    if region_name == "torso":
        return [x1, y1 + int(height * 0.2), x2, y1 + int(height * 0.7)]
    if region_name == "arms":
        return [
            max(0, x1 - int(width * 0.12)),
            y1 + int(height * 0.25),
            x2 + int(width * 0.12),
            y1 + int(height * 0.72),
        ]
    if region_name == "feet":
        return [x1, y1 + int(height * 0.8), x2, y2]
    return person_bbox


def region_is_visible(region: list[int], frame_size: tuple[int, int] | None) -> bool:
    x1, y1, x2, y2 = region
    if x2 <= x1 or y2 <= y1:
        return False
    if frame_size is None:
        return True
    width, height = frame_size
    return x1 >= 0 and y1 >= 0 and x2 <= width and y2 <= height


def overlap_ratio(bbox: list[int], region: list[int]) -> float:
    """Intersection divided by PPE detection area."""

    x1, y1, x2, y2 = bbox
    rx1, ry1, rx2, ry2 = region
    ix1 = max(x1, rx1)
    iy1 = max(y1, ry1)
    ix2 = min(x2, rx2)
    iy2 = min(y2, ry2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    bbox_area = max(0, x2 - x1) * max(0, y2 - y1)
    if bbox_area <= 0:
        return 0.0
    return intersection / bbox_area


_overlap_ratio = overlap_ratio
