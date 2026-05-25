from __future__ import annotations

import sys
from pathlib import Path
from uuid import uuid4

sys.dont_write_bytecode = True

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from detect import MODEL_PATH, predict_image


UPLOAD_DIR = Path("static/uploads")
RESULT_DIR = Path("static/results")
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = Flask(__name__)


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response


def save_upload(file_storage) -> Path:
    suffix = Path(file_storage.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Only image files are supported.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = secure_filename(file_storage.filename or "image.jpg")
    output_path = UPLOAD_DIR / f"{uuid4().hex}_{safe_name}"
    file_storage.save(output_path)
    return output_path


@app.route("/")
def index():
    return render_template("index.html", model_path=MODEL_PATH.as_posix())


@app.post("/api/predict")
def predict_upload():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded."}), 400

    try:
        image_path = save_upload(request.files["image"])
        result_path = RESULT_DIR / f"{image_path.stem}_result.jpg"
        result = predict_image(image_path, result_path)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/detect_frame")
def detect_frame():
    if "image" not in request.files:
        return jsonify({"error": "No camera frame received."}), 400

    try:
        image_path = save_upload(request.files["image"])
        result = predict_image(image_path)
        image_path.unlink(missing_ok=True)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
