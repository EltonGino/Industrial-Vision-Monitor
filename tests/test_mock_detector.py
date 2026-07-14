from src.detection.mock_detector import MockDetector


def test_mock_detector_adds_a_deterministic_forklift_without_changing_workers() -> None:
    detector = MockDetector()

    before_vehicle = detector.detect(frame=object(), frame_index=23)
    first = detector.detect(frame=object(), frame_index=24)
    repeated = detector.detect(frame=object(), frame_index=24)

    assert all(detection.class_name != "forklift" for detection in before_vehicle)
    assert len([detection for detection in first if detection.class_name == "person"]) == 2
    forklifts = [detection for detection in first if detection.class_name == "forklift"]
    assert len(forklifts) == 1
    assert forklifts[0].metadata["category"] == "vehicle"
    assert first == repeated
