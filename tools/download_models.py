"""Download the vision models into models/ (about 7 MB).

    python -m tools.download_models
"""
from __future__ import annotations

import logging
import shutil
import ssl
import urllib.request

import certifi

from tracker.utils.config import ROOT

ZOO = "https://github.com/opencv/opencv_zoo/raw/main/models"
MODELS = {
    "face_yunet.onnx": f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "vittrack.onnx": f"{ZOO}/object_tracking_vittrack/object_tracking_vittrack_2023sep.onnx",
    "yolo11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11n.pt",
}
MIN_BYTES = 100_000     # an error page or a Git LFS pointer is much smaller than a model


def main() -> None:
    logging.basicConfig(level="INFO", format="%(message)s")
    folder = ROOT / "models"
    folder.mkdir(exist_ok=True)
    # python.org builds on macOS ship without root certificates, so use certifi's.
    context = ssl.create_default_context(cafile=certifi.where())
    for name, url in MODELS.items():
        path = folder / name
        if path.exists():
            logging.info("%s already present", name)
            continue
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(url, context=context) as reply, partial.open("wb") as f:
            shutil.copyfileobj(reply, f)
        if partial.stat().st_size < MIN_BYTES:
            partial.unlink()
            raise SystemExit(f"{name}: the download is not a model file; check {url}")
        partial.rename(path)
        logging.info("%s downloaded", name)


if __name__ == "__main__":
    main()
