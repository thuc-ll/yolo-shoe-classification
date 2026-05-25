from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.setdefault("YOLO_CONFIG_DIR", str((Path(tempfile.gettempdir()) / "ultralytics").resolve()))
Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO on the shoe dataset.")
    parser.add_argument("--data", default="data.yaml")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project="runs",
        name="train",
        exist_ok=True,
    )

    best_model = Path(results.save_dir) / "weights" / "best.pt"
    target = Path("weights/best.pt")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_model, target)
    print(f"Best weights copied to {target}")


if __name__ == "__main__":
    main()
