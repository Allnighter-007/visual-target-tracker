"""Printable ArUco markers (DICT_4X4_50) with the white border they need.

    python -m tools.gen_aruco 7 12 --size-mm 50
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2

DPI = 300


def marker(marker_id: int, size_mm: float):
    px = round(size_mm / 25.4 * DPI)
    code = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), marker_id, px)
    quiet = px // 5
    img = cv2.copyMakeBorder(code, quiet, quiet, quiet, quiet, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(img, f"id {marker_id}  {size_mm:g} mm", (quiet, img.shape[0] - quiet // 4), cv2.FONT_HERSHEY_SIMPLEX,
                px / 600, 120, 1, cv2.LINE_AA)
    return img


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ids", nargs="+", type=int, choices=range(50), metavar="ID", help="0-49")
    p.add_argument("--size-mm", type=float, default=50, help="black square side; must equal detector.aruco_marker_m")
    p.add_argument("--out", type=Path, default=Path("markers"))
    args = p.parse_args()
    args.out.mkdir(exist_ok=True)
    for i in args.ids:
        path = args.out / f"marker_{i}.png"
        cv2.imwrite(str(path), marker(i, args.size_mm))
        print(f"{path}: print at {DPI} DPI (100 % scale) on matte paper")


if __name__ == "__main__":
    main()
