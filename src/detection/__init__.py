"""Detection abstractions and detector implementations."""

from src.detection.base import Detection, Detector
from src.detection.config import (
    CoordinateMode,
    PersonConfigOverrides,
    PersonPipelineConfig,
    PersonPresetName,
    PersonROIConfig,
    PersonTileConfig,
    ROIShape,
    person_config_from_mapping,
)
from src.detection.factory import (
    create_detector,
    detector_from_config,
    person_pipeline_from_config,
)
from src.detection.fusion import (
    PersonFusionResult,
    bbox_intersection_over_smaller,
    bbox_iou,
    person_class_aware_nms,
)
from src.detection.geometry import (
    CropRegion,
    clip_bbox,
    clip_detection,
    extract_crop,
    generate_overlapping_tiles,
    map_bbox_to_frame,
    map_detection_to_frame,
    resolve_roi,
)
from src.detection.mock_detector import MockDetector
from src.detection.person_pipeline import (
    PersonDetectionPipeline,
    PersonPassResult,
    PersonPipelineResult,
)
from src.detection.results import (
    DetailedDetectionResult,
    DetectionRequest,
    DetectionView,
    RejectedDetection,
    detailed_result_from_detections,
)
from src.detection.yolo_detector import (
    UnsupportedModelClassesError,
    YoloDependencyError,
    YoloDetector,
    YoloDetectorError,
    YoloWeightsError,
)

__all__ = [
    "Detection",
    "DetectionRequest",
    "DetectionView",
    "DetailedDetectionResult",
    "Detector",
    "CoordinateMode",
    "CropRegion",
    "MockDetector",
    "PersonConfigOverrides",
    "PersonDetectionPipeline",
    "PersonFusionResult",
    "PersonPassResult",
    "PersonPipelineConfig",
    "PersonPipelineResult",
    "PersonPresetName",
    "PersonROIConfig",
    "PersonTileConfig",
    "ROIShape",
    "RejectedDetection",
    "UnsupportedModelClassesError",
    "YoloDependencyError",
    "YoloDetector",
    "YoloDetectorError",
    "YoloWeightsError",
    "bbox_iou",
    "bbox_intersection_over_smaller",
    "clip_bbox",
    "clip_detection",
    "create_detector",
    "detailed_result_from_detections",
    "detector_from_config",
    "extract_crop",
    "generate_overlapping_tiles",
    "map_bbox_to_frame",
    "map_detection_to_frame",
    "person_class_aware_nms",
    "person_config_from_mapping",
    "person_pipeline_from_config",
    "resolve_roi",
]

ROIConfig = PersonROIConfig
__all__.append("ROIConfig")
