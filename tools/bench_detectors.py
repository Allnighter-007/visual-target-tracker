"""Speed of every detector and single-object tracker on this computer.

    python -m tools.bench_detectors --mode pi5
"""
from __future__ import annotations

import argparse
import logging
import time

from tracker.actuators.sim_actuator import SimActuator
from tracker.camera.sim_camera import SimCamera
from tracker.commands.parser import parse
from tracker.detectors.base import DetectorBank
from tracker.trackers.single import ORDER, SingleTracker
from tracker.utils.config import Config

WARM_UP, FRAMES = 10, 60
SCENES = (("track person", (135, 92)), ("track face", (135, 92)), ("track red ball", (90, 90)), ("track marker 7", (48, 95)))


def timed(call) -> float:
    for _ in range(WARM_UP):
        call()
    start = time.perf_counter()
    for _ in range(FRAMES):
        call()
    return (time.perf_counter() - start) / FRAMES * 1000


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", default="laptop", help="detector settings to test")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    logging.basicConfig(level="ERROR")
    cfg = Config.load(mode=args.mode, overrides=args.set)
    actuator = SimActuator(cfg)
    camera = SimCamera(cfg, actuator, realtime=False)
    print("| Stage | Time per frame (ms) | Max FPS | Found |\n|---|---|---|---|")
    for text, pose in SCENES:
        actuator.command(*pose)
        time.sleep(1.5)
        frame, bank, spec = camera.read(), DetectorBank(cfg), parse(text, cfg).spec
        ms = timed(lambda: bank.detect(frame, spec, (0, 0), time.monotonic()))
        found = bank.detect(frame, spec, (0, 0), time.monotonic())
        print(f"| {text} | {ms:.1f} | {1000 / ms:.0f} | {', '.join(f'{d.cls} {d.conf:.2f}' for d in found) or 'nothing'} |")
    for kind in ORDER:
        cfg["tracker.type"] = kind
        tracker = SingleTracker(cfg, frame, (290, 210, 60, 60))
        ms = timed(lambda: tracker.update(frame, "x", 1))
        print(f"| {tracker.kind} (single-object) | {ms:.1f} | {1000 / ms:.0f} | - |")


if __name__ == "__main__":
    main()
