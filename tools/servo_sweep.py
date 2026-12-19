"""First power-on check for the real head: direction, range and limits of each axis.

    python -m tools.servo_sweep --port auto

Keep a hand on the servo power switch. Ctrl+C sends an emergency stop.
"""
from __future__ import annotations

import argparse
import time

from tracker.actuators.serial_actuator import SerialActuator
from tracker.utils.config import Config

NUDGE_DEG = 10.0
SPEED_DEG_S = 30.0
PERIOD_S = 0.03
TOLERANCE_DEG = 1.0


def move(act: SerialActuator, start: list[float], goal: list[float]) -> None:
    steps = max(1, int(max(abs(g - s) for s, g in zip(start, goal)) / SPEED_DEG_S / PERIOD_S))
    for i in range(1, steps + 1):
        act.command(*(s + (g - s) * i / steps for s, g in zip(start, goal)))
        time.sleep(PERIOD_S)
    for _ in range(int(0.6 / PERIOD_S)):        # keep talking, or the watchdog stops the last bit
        act.command(*goal)
        time.sleep(PERIOD_S)


def sweep(act: SerialActuator, cfg: Config, ask=input) -> list[str]:
    """Returns the problems found."""
    problems: list[str] = []
    home = [cfg["control.pan.home_deg"], cfg["control.tilt.home_deg"]]
    for i, (axis, positive) in enumerate((("pan", "RIGHT (seen from behind the camera)"), ("tilt", "DOWN"))):
        goal = list(home)
        goal[i] += NUDGE_DEG
        move(act, home, goal)
        if not ask(f"{axis}: did the camera turn {positive}? [y/n] ").strip().lower().startswith("y"):
            problems.append(f"{axis} is reversed: set control.{axis}.invert: {str(not cfg[f'control.{axis}.invert']).lower()}")
        move(act, goal, home)
        if problems and problems[-1].startswith(axis):
            continue                            # fix the direction before going to the limits
        position = list(home)
        for limit, beyond in (("min_deg", -15), ("max_deg", 15)):
            edge = cfg[f"control.{axis}.{limit}"]
            goal = list(home)
            goal[i] = edge + beyond             # ask for too much on purpose: the MCU must refuse
            move(act, position, goal)
            reached = act.pose()[i]
            print(f"{axis} {limit}: asked for {goal[i]:.0f}, stopped at {reached:.1f} (limit {edge})")
            if abs(reached - edge) > TOLERANCE_DEG:
                problems.append(f"{axis}: the {limit} limit was not enforced correctly ({reached:.1f} instead of {edge})")
            position = goal
        move(act, position, home)
    return problems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="auto")
    p.add_argument("--mode", default="laptop")
    args = p.parse_args()
    cfg = Config.load(mode=args.mode, overrides=[f"serial.port={args.port}"])
    act = SerialActuator(cfg)
    try:
        deadline = time.monotonic() + 10
        while not act.ready:
            if time.monotonic() > deadline:
                raise SystemExit("no connection to the microcontroller (see docs/TROUBLESHOOTING.md)")
            time.sleep(0.1)
        problems = sweep(act, cfg)
    except KeyboardInterrupt:
        act.estop()
        time.sleep(0.3)
        raise SystemExit("\nstopped")
    finally:
        act.close()
    print("\n".join(problems) if problems else "all checks passed")
    raise SystemExit(bool(problems))


if __name__ == "__main__":
    main()
