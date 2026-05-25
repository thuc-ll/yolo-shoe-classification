from __future__ import annotations

import base64
import os
import sys
import tempfile
from io import BytesIO
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("YOLO_CONFIG_DIR", str((Path(tempfile.gettempdir()) / "ultralytics").resolve()))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

import cv2
from PIL import Image
from ultralytics import YOLO


MODEL_PATH = Path("weights/best.pt")
CONFIDENCE_THRESHOLD = 0.25

CLASS_DISPLAY_NAMES = {
    "boots": "Boots",
    "flip_flops": "Flip flops",
    "loafers": "Loafers",
    "sandals": "Sandals",
    "sneakers": "Sneakers",
    "soccer_shoes": "Soccer shoes",
}

_model: YOLO | None = None


def get_model() -> YOLO:
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Missing YOLO weights: {MODEL_PATH}")
        _model = YOLO(str(MODEL_PATH))
    return _model


def display_name(class_name: str) -> str:
    return CLASS_DISPLAY_NAMES.get(class_name, class_name.replace("_", " ").title())


def image_to_data_url(image: Image.Image) -> str:
    output = BytesIO()
    image.convert("RGB").save(output, format="JPEG", quality=90)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def public_static_url(path: Path | None) -> str | None:
    if path is None:
        return None
    static_root = Path("static").resolve()
    resolved = path.resolve()
    try:
        return "/static/" + resolved.relative_to(static_root).as_posix()
    except ValueError:
        return None


def predict_image(image_path: str | Path, result_path: str | Path | None = None) -> dict:
    image_path = Path(image_path)
    result_path = Path(result_path) if result_path else None

    model = get_model()
    result = model.predict(str(image_path), conf=CONFIDENCE_THRESHOLD, verbose=False)[0]

    if getattr(result, "probs", None) is not None:
        return classification_response(result, image_path, result_path)
    return detection_response(result, result_path)


def classification_response(result, image_path: Path, result_path: Path | None) -> dict:
    probs = result.probs
    names = result.names
    top_indices = probs.top5[:3]
    predictions = [
        {
            "class": names[index],
            "class_display": display_name(names[index]),
            "confidence": float(probs.data[index]),
        }
        for index in top_indices
    ]
    best = predictions[0]

    image = Image.open(image_path)
    if result_path:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(result_path, format="JPEG", quality=90)

    return {
        "mode": "classification",
        "model": MODEL_PATH.as_posix(),
        "predicted_class": best["class"],
        "predicted_class_display": best["class_display"],
        "confidence": best["confidence"],
        "top_predictions": predictions,
        "detections": [],
        "image": image_to_data_url(image),
        "result_url": public_static_url(result_path),
    }


def detection_response(result, result_path: Path | None) -> dict:
    names = result.names
    detections = []

    for box in result.boxes:
        class_id = int(box.cls[0])
        class_name = names[class_id]
        x1, y1, x2, y2 = [float(value) for value in box.xyxy[0]]
        detections.append(
            {
                "class": class_name,
                "class_display": display_name(class_name),
                "confidence": float(box.conf[0]),
                "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
            }
        )

    detections.sort(key=lambda item: item["confidence"], reverse=True)
    best = detections[0] if detections else None

    annotated = result.plot()
    annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(annotated)
    if result_path:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(result_path, format="JPEG", quality=90)

    return {
        "mode": "detection",
        "model": MODEL_PATH.as_posix(),
        "predicted_class": best["class"] if best else "no_object",
        "predicted_class_display": best["class_display"] if best else "No object",
        "confidence": best["confidence"] if best else 0.0,
        "top_predictions": detections[:3],
        "detections": detections,
        "image": image_to_data_url(image),
        "result_url": public_static_url(result_path),
    }
