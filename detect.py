"""Bus / Truck detection helpers.

The fine-tuned weights from the training notebook (best.pt) are used when
present. Otherwise the pretrained YOLO11n weights are used and filtered to
the two vehicle classes this project cares about (COCO: bus=5, truck=7),
so the demo still runs end to end.
"""
from pathlib import Path

CLASS_NAMES = {0: "Bus", 1: "Truck"}          # fine-tuned model classes
COCO_VEHICLE_CLASSES = {5: "Bus", 7: "Truck"}  # pretrained fallback


def pick_weights(root: Path | None = None) -> tuple[str, dict]:
    """Return (weights_path, class_id -> name) for the best available model."""
    root = root or Path(__file__).parent
    best = root / "weights" / "best.pt"
    if best.exists():
        return str(best), CLASS_NAMES
    return "yolo11n.pt", COCO_VEHICLE_CLASSES


def format_detections(detections: list[dict]) -> str:
    if not detections:
        return "No bus or truck detected in this image."
    lines = [f"Detected {len(detections)} vehicle(s):"]
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        lines.append(
            f"- {d['label']} — confidence {d['confidence']:.1%} "
            f"(box {x1}, {y1} → {x2}, {y2})"
        )
    return "\n".join(lines)


def detect_image(image_path: str, conf: float = 0.25) -> tuple[object, list[dict]]:
    """Run detection, return (annotated PIL image, detections)."""
    from PIL import Image, ImageDraw
    from ultralytics import YOLO

    weights, names = pick_weights()
    model = YOLO(weights)
    result = model.predict(source=image_path, conf=conf, iou=0.45, verbose=False)[0]

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    detections = []
    for box in result.boxes:
        cls_id = int(box.cls.item())
        if cls_id not in names:
            continue
        x1, y1, x2, y2 = [round(v) for v in box.xyxy[0].tolist()]
        confidence = float(box.conf.item())
        label = names[cls_id]
        detections.append(
            {"label": label, "confidence": confidence, "box": [x1, y1, x2, y2]}
        )
        draw.rectangle([x1, y1, x2, y2], outline=(255, 176, 0), width=4)
        draw.rectangle([x1, max(0, y1 - 28), x1 + 170, y1], fill=(255, 176, 0))
        draw.text((x1 + 6, max(0, y1 - 24)), f"{label} {confidence:.2f}", fill=(0, 0, 0))
    return image, detections
