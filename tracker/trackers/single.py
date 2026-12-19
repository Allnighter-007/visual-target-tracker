"""Single-object trackers: VitTrack, then CSRT, then KCF."""
from __future__ import annotations

import logging
from collections import deque

import cv2
import numpy as np

from ..types import Detection
from ..utils.config import Config

log = logging.getLogger(__name__)

ORDER = ("vit", "csrt", "kcf")


def _create(kind: str, cfg: Config):
    if kind == "vit":
        params = cv2.TrackerVit_Params()
        params.net = str(Config.resolve(cfg["tracker.vit_model"]))
        return cv2.TrackerVit_create(params)
    name = f"Tracker{kind.upper()}_create"
    factory = getattr(cv2, name, None) or getattr(cv2.legacy, name)
    return factory()


class SingleTracker:
    """Follows one box of anything. `update` returns None when the target is lost."""

    NO_SCORE_CONF = 0.8     # CSRT/KCF only report success or failure
    GROWTH_FRAMES, MAX_GROWTH = 10, 3.0

    def __init__(self, cfg: Config, frame: np.ndarray, box: tuple[int, int, int, int]) -> None:
        wanted = cfg["tracker.type"]
        if wanted not in ORDER:
            raise ValueError(f"unknown tracker.type '{wanted}', choose one of {ORDER}")
        self.kind, self._tracker = "", None
        for kind in ORDER[ORDER.index(wanted):]:
            try:
                self._tracker, self.kind = _create(kind, cfg), kind
                break
            except (cv2.error, AttributeError) as exc:
                log.warning("tracker '%s' unavailable: %s", kind, str(exc).strip().splitlines()[-1])
        if self._tracker is None:
            raise RuntimeError("no single-object tracker available; install opencv-contrib-python")
        self._tracker.init(frame, box)
        self._areas: deque[float] = deque([box[2] * box[3]], self.GROWTH_FRAMES)
        self._lost = False

    def update(self, frame: np.ndarray, cls: str, track_id: int) -> Detection | None:
        if self._lost:
            return None
        ok, (x, y, w, h) = self._tracker.update(frame)
        if not ok or w <= 0 or h <= 0:
            return None
        # VitTrack can slide onto the background: the box balloons while its score stays high. It never
        # recovers from that, so report the target as lost from here on.
        if w * h > self.MAX_GROWTH * self._areas[0]:
            self._lost = True
            return None
        self._areas.append(w * h)
        conf = float(self._tracker.getTrackingScore()) if self.kind == "vit" else self.NO_SCORE_CONF
        return Detection(x + w / 2, y + h / 2, float(w), float(h), conf, cls, track_id)
