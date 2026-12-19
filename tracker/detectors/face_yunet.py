"""Face detection: YuNet, or the much weaker Haar cascade if the YuNet model is missing."""
from __future__ import annotations

import logging

import cv2
import numpy as np

from ..types import Detection, TargetSpec
from ..utils.config import Config
from .base import Detector

log = logging.getLogger(__name__)


class YuNetDetector(Detector):
    def __init__(self, cfg: Config) -> None:
        self._net = cv2.FaceDetectorYN.create(str(Config.resolve(cfg["detector.face_model"])), "", (320, 320),
                                              cfg["detector.face_conf"])

    def detect(self, frame: np.ndarray, spec: TargetSpec) -> list[Detection]:
        self._net.setInputSize((frame.shape[1], frame.shape[0]))
        _, faces = self._net.detect(frame)
        return [Detection(float(f[0] + f[2] / 2), float(f[1] + f[3] / 2), float(f[2]), float(f[3]), float(f[14]), "face")
                for f in (faces if faces is not None else [])]


class HaarDetector(Detector):
    CONF = 0.7      # Haar gives no probability; just above accept_conf so locking still works

    def __init__(self) -> None:
        self._net = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(self, frame: np.ndarray, spec: TargetSpec) -> list[Detection]:
        boxes = self._net.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.2, 5, minSize=(40, 40))
        return [Detection(x + w / 2, y + h / 2, float(w), float(h), self.CONF, "face") for x, y, w, h in boxes]


def make_face_detector(cfg: Config) -> Detector:
    try:
        return YuNetDetector(cfg)
    except cv2.error:
        log.warning("YuNet model not usable (run python -m tools.download_models); falling back to Haar")
        return HaarDetector()
