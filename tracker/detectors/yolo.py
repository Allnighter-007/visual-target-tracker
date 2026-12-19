"""YOLO detection with BoT-SORT ids (Ultralytics, AGPL-3.0)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import yaml

from ..types import Detection, TargetSpec
from ..utils.config import Config
from .base import Detector

# Ultralytics names the exported files by these suffixes.
SUFFIX = {"pytorch": ".pt", "onnx": ".onnx", "openvino": "_openvino_model", "ncnn": "_ncnn_model", "engine": ".engine"}


def model_path(cfg: Config, model: str) -> Path:
    backend = cfg["detector.backend"]
    if backend not in SUFFIX:
        raise ValueError(f"unknown detector.backend '{backend}', choose one of {sorted(SUFFIX)}")
    weights = Config.resolve(model)
    path = weights.with_name(weights.stem + SUFFIX[backend])
    if not path.exists():
        hint = ("python -m tools.download_models" if backend == "pytorch"
                else f"yolo export model={weights} format={backend} imgsz={cfg['detector.imgsz']}")
        raise FileNotFoundError(f"{path} not found. Create it with: {hint}")
    return path


class YoloDetector(Detector):
    gives_ids = True

    def __init__(self, cfg: Config, model: str) -> None:
        from ultralytics import YOLO     # slow import, so only when needed

        self._cfg = cfg
        self._model = YOLO(str(model_path(cfg, model)), task="detect")
        device = cfg["detector.device"]
        if device == "auto":
            import torch
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            if cfg["detector.backend"] != "pytorch" and device == "mps":
                device = "cpu"           # exported formats do not run on Apple's GPU backend
        self._device = device
        self._index = {name: i for i, name in self._model.names.items()}
        self._fps = cfg["camera.fps"] / cfg["detector.detect_every_n"]
        self._tracker_yaml = self._write_tracker_config()

    def _write_tracker_config(self) -> str:
        from ultralytics.utils import YAML, checks

        data = YAML.load(checks.check_yaml("botsort.yaml"))
        data["gmc_method"] = self._cfg["tracker.gmc_method"]
        data["track_buffer"] = self._buffer()
        path = Path(tempfile.mkdtemp(prefix="tracker_")) / "botsort.yaml"
        path.write_text(yaml.safe_dump(data))
        return str(path)

    def _buffer(self) -> int:
        """track_buffer counts frames, so a fixed number would mean a different time on every computer."""
        return max(2, round(self._cfg["tracker.track_buffer_s"] * self._fps))

    def set_fps(self, fps: float) -> None:
        self._fps = fps
        for tracker in self._trackers():
            tracker.max_frames_lost = self._buffer()

    def _trackers(self) -> list:
        return getattr(self._model.predictor, "trackers", []) if self._model.predictor else []

    def reset(self) -> None:
        for tracker in self._trackers():
            tracker.reset()

    def detect(self, frame: np.ndarray, spec: TargetSpec) -> list[Detection]:
        wanted = spec.classes or (("robot",) if spec.kind == "robot" else ())
        classes = [self._index[c] for c in wanted if c in self._index] or None
        if wanted and classes is None:
            raise ValueError(f"model has no class {wanted}; it knows {sorted(self._index)}")
        result = self._model.track(frame, persist=True, tracker=self._tracker_yaml, classes=classes,
                                   conf=self._cfg["detector.conf"], imgsz=self._cfg["detector.imgsz"],
                                   device=self._device, verbose=False)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []
        return [Detection(x, y, w, h, conf, self._model.names[int(c)], int(i)) for (x, y, w, h), conf, c, i in
                zip(boxes.xywh.tolist(), boxes.conf.tolist(), boxes.cls.tolist(), boxes.id.tolist())]
