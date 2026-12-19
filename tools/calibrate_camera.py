"""Find the real focal length with a printed chessboard (9x6 inner corners).

    python -m tools.calibrate_camera                  # live: move the board around
    python -m tools.calibrate_camera --images "shots/*.jpg"
Then set camera.calibration: config/calibration.yaml
"""
from __future__ import annotations

import argparse
import glob
import time
from math import atan, degrees

import cv2
import numpy as np
import yaml

from tracker.camera.webcam import WebcamSource
from tracker.utils.config import ROOT, Config

BOARD = (9, 6)
WANTED = 20
INTERVAL_S = 1.0
TIMEOUT_S = 120
MAX_ERROR_PX = 1.0


def find_corners(image: np.ndarray) -> np.ndarray | None:
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(grey, BOARD)
    if not ok:
        return None
    return cv2.cornerSubPix(grey, corners, (7, 7), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def calibrate(views: list[np.ndarray], size: tuple[int, int]) -> dict:
    board = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
    board[:, :2] = np.mgrid[:BOARD[0], :BOARD[1]].T.reshape(-1, 2)     # square size does not affect fx, fy
    error, k, _, _, _ = cv2.calibrateCamera([board] * len(views), views, size, None, None)
    return {"fx": float(k[0, 0]), "fy": float(k[1, 1]), "width": size[0], "height": size[1], "error_px": float(error)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images")
    args = p.parse_args()
    views, size = [], (0, 0)
    if args.images:
        for path in sorted(glob.glob(args.images)):
            image = cv2.imread(path)
            corners = None if image is None else find_corners(image)
            print(f"{path}: {'ok' if corners is not None else 'no board found'}")
            if corners is not None:
                views.append(corners)
                size = image.shape[1::-1]
    else:
        camera, last, end = WebcamSource(Config.load(mode="laptop")), 0.0, time.monotonic() + TIMEOUT_S
        try:
            while len(views) < WANTED and time.monotonic() < end:
                image = camera.read()
                if time.monotonic() - last > INTERVAL_S and (corners := find_corners(image)) is not None:
                    views.append(corners)
                    size, last = image.shape[1::-1], time.monotonic()
                    print(f"view {len(views)}/{WANTED}: now tilt or move the board")
        finally:
            camera.close()
    if len(views) < 8:
        raise SystemExit(f"only {len(views)} usable views; at least 8 are needed")
    result = calibrate(views, size)
    if result["error_px"] > MAX_ERROR_PX:
        raise SystemExit(f"error {result['error_px']:.2f} px is too high; use a flat board, good light and more angles")
    out = ROOT / "config" / "calibration.yaml"
    out.write_text(yaml.safe_dump(result))
    print(f"saved {out} (HFOV {2 * degrees(atan(size[0] / 2 / result['fx'])):.1f} deg, error {result['error_px']:.2f} px)")


if __name__ == "__main__":
    main()
