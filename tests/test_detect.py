import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from detect import CLASS_NAMES, COCO_VEHICLE_CLASSES, format_detections, pick_weights


def test_class_maps_cover_bus_and_truck():
    assert set(CLASS_NAMES.values()) == {"Bus", "Truck"}
    assert set(COCO_VEHICLE_CLASSES.values()) == {"Bus", "Truck"}


def test_format_detections_lists_confidence_and_box():
    text = format_detections(
        [{"label": "Bus", "confidence": 0.941, "box": [13, 228, 799, 734]}]
    )
    assert "Bus" in text and "94.1%" in text and "799" in text


def test_format_detections_empty():
    assert "No bus or truck" in format_detections([])


def test_pick_weights_falls_back_without_best_pt(tmp_path):
    weights, names = pick_weights(tmp_path)
    assert weights == "yolo11n.pt"
    assert names == COCO_VEHICLE_CLASSES


def test_metrics_file_is_consistent():
    metrics = json.loads(
        (Path(__file__).parent.parent / "results" / "metrics.json").read_text()
    )
    assert metrics["overall"]["mAP50"] == 0.908
    assert metrics["train_images"] == 12439
    assert set(metrics["per_class"]) == {"Bus", "Truck"}
