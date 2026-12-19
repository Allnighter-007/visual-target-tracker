"""Colour target detector."""
from __future__ import annotations

from math import pi

import cv2
import numpy as np

from ..types import Detection, TargetSpec
from ..utils.config import Config
from .base import Detector

_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def colour_mask(frame: np.ndarray, ranges: list) -> np.ndarray:
    """All ranges OR-ed: red needs two because its hue wraps around 0."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in ranges:
        mask |= cv2.inRange(hsv, np.array(low, np.uint8), np.array(high, np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _KERNEL)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _KERNEL)


class HsvDetector(Detector):
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg

    def detect(self, frame: np.ndarray, spec: TargetSpec) -> list[Detection]:
        presets = self._cfg["hsv"]
        # `custom` starts as "anything saturated", so it only counts when asked for by name.
        colours = [spec.colour] if spec.colour else [c for c in presets if c != "custom"]
        ball = spec.ball or spec.kind == "any"
        out = []
        for colour in colours:
            contours, _ = cv2.findContours(colour_mask(frame, presets[colour]), cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if area < self._cfg["detector.hsv_min_area"]:
                    continue
                x, y, w, h = cv2.boundingRect(contour)
                if ball:
                    circularity = 4 * pi * area / cv2.arcLength(contour, True) ** 2
                    if circularity < self._cfg["detector.hsv_min_circularity"]:
                        continue
                    conf = min(1.0, circularity + 0.1)   # a digitised perfect circle measures about 0.9
                else:
                    hull = cv2.contourArea(cv2.convexHull(contour))
                    conf = 0.5 + 0.5 * area / hull       # ragged shapes are more likely to be background
                out.append(Detection(x + w / 2, y + h / 2, w, h, conf, f"{colour} {'ball' if ball else 'object'}"))
        return out
