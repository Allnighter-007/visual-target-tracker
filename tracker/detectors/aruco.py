"""ArUco marker detector (DICT_4X4_50) with distance."""
from __future__ import annotations

import cv2
import numpy as np

from ..control.geometry import CameraModel
from ..types import Detection, TargetSpec
from ..utils.config import Config
from .base import Detector


class ArucoDetector(Detector):
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)
        s = cfg["detector.aruco_marker_m"] / 2
        # Corner order required by SOLVEPNP_IPPE_SQUARE.
        self._object = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], np.float32)

    def detect(self, frame: np.ndarray, spec: TargetSpec) -> list[Detection]:
        corners, ids, _ = self._detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if ids is None:
            return []
        robot_ids = self._cfg["detector.robot_marker_ids"]
        h, w = frame.shape[:2]
        cam = CameraModel.from_config(self._cfg, w, h)
        k = np.array([[cam.fx, 0, w / 2], [0, cam.fy, h / 2], [0, 0, 1]])
        out = []
        for quad, marker_id in zip(corners, ids.ravel().tolist()):
            if spec.marker_id is not None and marker_id != spec.marker_id:
                continue
            if spec.kind == "robot" and robot_ids and marker_id not in robot_ids:
                continue
            pts = quad.reshape(4, 2)
            (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
            ok, _, tvec = cv2.solvePnP(self._object, pts, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            # The id is error-checked by the code itself, so a decoded marker is as good as certain.
            out.append(Detection(float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(x1 - x0), float(y1 - y0),
                                 1.0, f"marker {marker_id}", distance_m=float(np.linalg.norm(tvec)) if ok else None))
        return out
