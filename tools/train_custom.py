"""Fine-tune YOLO11n on your own class, for example your team's robot.

1. Photograph it: 200-500 images with varied distance, angle, light and background, plus ~10 % without it.
2. Label with Roboflow or CVAT, one class named `robot`, and export in "YOLO" format.
3. python -m tools.train_custom path/to/data.yaml
4. Set detector.robot_model: models/robot.pt
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

from tracker.utils.config import ROOT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("data", type=Path, help="data.yaml from the export")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", help="0 = first NVIDIA GPU, mps = Apple, cpu")
    args = p.parse_args()
    names = yaml.safe_load(args.data.read_text())["names"]
    if "robot" not in (names.values() if isinstance(names, dict) else names):
        raise SystemExit(f"the dataset needs a class called 'robot', found {names}")
    from ultralytics import YOLO
    model = YOLO(str(ROOT / "models" / "yolo11n.pt"))
    result = model.train(data=str(args.data.resolve()), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                         device=args.device, project=str(ROOT / "runs"), name="robot", patience=20)
    target = ROOT / "models" / "robot.pt"
    shutil.copy(Path(result.save_dir) / "weights" / "best.pt", target)
    print(f"saved {target}; set detector.robot_model: models/robot.pt")


if __name__ == "__main__":
    main()
