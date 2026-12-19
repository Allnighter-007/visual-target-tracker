"""Measure camera latency: flash a window and time how long the camera takes to see it.

    python -m tools.latency_test            # point the webcam at this screen

The result includes the screen's own delay (about 10-25 ms), so it reads slightly high. Subtract that
before copying the value to camera.latency_s: too low is safe, too high makes the loop unstable.
"""
from __future__ import annotations

import argparse
import random
import threading
import time

import cv2
import numpy as np

from tracker.camera.webcam import WebcamSource
from tracker.utils.config import Config

MIN_CONTRAST = 15       # grey levels
SCREEN_MS = 15


def delays(flashes: list[tuple[float, bool]], samples: list[tuple[float, float]]) -> list[float]:
    """Seconds from each (time, is_white) change until brightness crosses the midpoint in that direction."""
    t, level = np.array(samples).T
    low, high = np.percentile(level, [10, 90])
    if high - low < MIN_CONTRAST:
        raise ValueError("the camera does not see the flashing; move it closer to the screen or dim the room")
    middle = (low + high) / 2
    out = []
    for (start, white), end in zip(flashes, [f[0] for f in flashes[1:]] + [np.inf]):
        hits = np.flatnonzero((t >= start) & (t < end) & ((level > middle) == white))
        if hits.size:
            out.append(float(t[hits[0]] - start))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--flashes", type=int, default=30)
    p.add_argument("--camera", type=int)
    args = p.parse_args()
    cfg = Config.load(mode="laptop")
    if args.camera is not None:
        cfg["camera.source"] = args.camera
    camera, samples, stop = WebcamSource(cfg), [], threading.Event()

    def grab() -> None:
        while not stop.is_set():
            frame = camera.read()
            samples.append((time.monotonic(), float(frame.mean())))

    thread = threading.Thread(target=grab, daemon=True)
    thread.start()
    flashes, white = [], False
    try:
        for _ in range(args.flashes):
            white = not white
            cv2.imshow("latency test", np.full((600, 800), 255 if white else 0, np.uint8))
            cv2.waitKey(1)
            flashes.append((time.monotonic(), white))
            end = time.monotonic() + random.uniform(0.4, 0.7)       # random: avoids beating with the frame rate
            while time.monotonic() < end:
                cv2.waitKey(5)
    finally:
        stop.set()
        thread.join(2)
        camera.close()
        cv2.destroyAllWindows()
    try:
        ms = np.array(delays(flashes[1:], samples)) * 1000
    except ValueError as exc:
        raise SystemExit(str(exc))
    print(f"{len(ms)} flashes: median {np.median(ms):.0f} ms, mean {ms.mean():.0f} ms, "
          f"5-95% {np.percentile(ms, 5):.0f}-{np.percentile(ms, 95):.0f} ms")
    print(f"suggested: camera.latency_s: {max(0, np.median(ms) - SCREEN_MS) / 1000:.3f}")


if __name__ == "__main__":
    main()
