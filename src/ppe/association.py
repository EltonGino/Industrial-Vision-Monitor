from __future__ import annotations

from dataclasses import dataclass

from src.detection.base import Detection
from src.ppe.profile import PPE_ITEMS, PPEObservationReason, PPEState, PPEStatus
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
    observation_reason: PPEObservationReason | None = None
    evaluable: bool | None = None
    supporting_detections: tuple[Detection, ...] = ()
    supporting_overlap_scores: tuple[float, ...] = ()

    @property
    def is_evaluable(self) -> bool:
        if self.evaluable is not None:
            return self.evaluable
        return self.state.status in {PPEStatus.PRESENT, PPEStatus.MISSING}


class PPEAssociator:
    """Globally assign PPE detections to worker body regions without reuse."""

    def __init__(
        self,
        required_items: tuple[str, ...] = ("helmet", "vest"),
        absence_inference_items: tuple[str, ...] | None = None,
        min_person_height_px: int = 80,
        overlap_threshold: float = 0.25,
        detection_confidence: float = 0.5,
        absence_confidence: float = 0.6,
        frame_edge_margin_px: int = 1,
    ) -> None:
        self.required_items = required_items
        # Retain the configured capability for compatibility and diagnostics, but
        # never turn an unmatched detector result into negative PPE evidence.
        # Missing conclusions require an explicit negative detection.
        self.absence_inference_items = tuple(absence_inference_items or ())
        self.min_person_height_px = min_person_height_px
        self.overlap_threshold = overlap_threshold
        self.detection_confidence = detection_confidence
        self.absence_confidence = absence_confidence
        self.frame_edge_margin_px = max(0, int(frame_edge_margin_px))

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
        positive_assignments: dict[tuple[int, str], tuple[Detection, float]] = {}
        negative_assignments: dict[tuple[int, str], tuple[Detection, float]] = {}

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
            self._assign_candidates(
                tracks,
                item,
                positives,
                positive_assignments,
            )
            self._assign_candidates(
                tracks,
                item,
                negatives,
                negative_assignments,
                frame_size=frame_size,
                require_negative_visibility=True,
            )

        result: dict[int, dict[str, PPEAssociation]] = {}
        for track in tracks:
            per_item: dict[str, PPEAssociation] = {}
            for item in PPE_ITEMS:
                key = (track.track_id, item)
                positive_match = positive_assignments.get(key)
                negative_match = negative_assignments.get(key)
                if positive_match is not None and negative_match is not None:
                    positive_detection, positive_overlap = positive_match
                    negative_detection, negative_overlap = negative_match
                    per_item[item] = PPEAssociation(
                        item=item,
                        state=PPEState(
                            status=PPEStatus.UNKNOWN,
                            confidence=0.0,
                            last_seen_frame=track.last_seen_frame,
                        ),
                        evidence="conflict",
                        observation_reason=PPEObservationReason.CONFLICTING_EVIDENCE,
                        evaluable=False,
                        supporting_detections=(
                            positive_detection,
                            negative_detection,
                        ),
                        supporting_overlap_scores=(
                            positive_overlap,
                            negative_overlap,
                        ),
                    )
                    continue

                match = positive_match or negative_match
                if match is not None:
                    detection, overlap = match
                    evidence = "positive" if positive_match is not None else "negative"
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
                        observation_reason=(
                            PPEObservationReason.POSITIVE_DETECTION
                            if evidence == "positive"
                            else PPEObservationReason.EXPLICIT_NEGATIVE_DETECTION
                        ),
                        evaluable=True,
                        supporting_detections=(detection,),
                        supporting_overlap_scores=(overlap,),
                    )
                    continue

                region = person_region(track.bbox, REGION_MAPPING[item])
                reason = self._unmatched_reason(
                    track,
                    region,
                    item,
                    detections,
                    frame_size,
                )
                per_item[item] = PPEAssociation(
                    item=item,
                    state=PPEState(
                        status=PPEStatus.UNKNOWN,
                        confidence=0.0,
                        last_seen_frame=track.last_seen_frame,
                    ),
                    evidence="none",
                    observation_reason=reason,
                    evaluable=False,
                )
            result[track.track_id] = per_item
        return result

    def _assign_candidates(
        self,
        tracks: list[Track],
        item: str,
        detections: list[Detection],
        assigned: dict[tuple[int, str], tuple[Detection, float]],
        *,
        frame_size: tuple[int, int] | None = None,
        require_negative_visibility: bool = False,
    ) -> None:
        candidates: list[tuple[float, int, int]] = []
        for track_index, track in enumerate(tracks):
            region = person_region(track.bbox, REGION_MAPPING[item])
            for detection_index, detection in enumerate(detections):
                if require_negative_visibility and not self._negative_evidence_is_valid(
                    track,
                    region,
                    detection,
                    frame_size,
                ):
                    continue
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
            assigned[key] = (detections[detection_index], overlap)
            used_tracks.add(track_index)
            used_detections.add(detection_index)

    def _negative_evidence_is_valid(
        self,
        track: Track,
        region: list[int],
        detection: Detection,
        frame_size: tuple[int, int] | None,
    ) -> bool:
        person_height = track.bbox[3] - track.bbox[1]
        return (
            person_height >= self.min_person_height_px
            and region_is_visible(region, frame_size)
            and bbox_is_unclipped(
                region,
                frame_size,
                margin_px=self.frame_edge_margin_px,
            )
            and not detection.metadata.get("crop_boundary_touches")
        )

    def _unmatched_reason(
        self,
        track: Track,
        region: list[int],
        item: str,
        detections: list[Detection],
        frame_size: tuple[int, int] | None,
    ) -> PPEObservationReason:
        person_height = track.bbox[3] - track.bbox[1]
        if person_height < self.min_person_height_px:
            return PPEObservationReason.PERSON_TOO_SMALL
        if not region_is_visible(region, frame_size):
            return PPEObservationReason.REGION_OUT_OF_FRAME
        if not person_bbox_is_unclipped(
            track.bbox,
            frame_size,
            margin_px=self.frame_edge_margin_px,
        ):
            return PPEObservationReason.PERSON_AT_FRAME_EDGE
        negative_classes = NEGATIVE_CLASS_MAPPING[item]
        if any(
            detection.class_name in negative_classes
            and detection.metadata.get("crop_boundary_touches")
            and overlap_ratio(detection.bbox, region) >= self.overlap_threshold
            for detection in detections
        ):
            return PPEObservationReason.CROP_NOT_EVALUATED
        relevant_classes = {item, *negative_classes}
        if any(
            detection.class_name in relevant_classes
            and detection.confidence < self.detection_confidence
            and overlap_ratio(detection.bbox, region) >= self.overlap_threshold
            for detection in detections
        ):
            return PPEObservationReason.INSUFFICIENT_CONFIDENCE
        return PPEObservationReason.NO_MODEL_EVIDENCE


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


def person_bbox_is_unclipped(
    bbox: list[int],
    frame_size: tuple[int, int] | None,
    *,
    margin_px: int = 1,
) -> bool:
    """Return whether the detector box is separated from every image boundary.

    A clipped person box can make a derived body region look fully visible even when
    the corresponding body part is outside the image. Absence evidence therefore
    requires a small frame margin whenever frame dimensions are available.
    """

    return bbox_is_unclipped(bbox, frame_size, margin_px=margin_px)


def bbox_is_unclipped(
    bbox: list[int],
    frame_size: tuple[int, int] | None,
    *,
    margin_px: int = 1,
) -> bool:
    """Return whether a mapped box is separated from every frame boundary."""

    if frame_size is None:
        return True
    x1, y1, x2, y2 = bbox
    width, height = frame_size
    margin = max(0, int(margin_px))
    return x1 >= margin and y1 >= margin and x2 <= width - margin and y2 <= height - margin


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
