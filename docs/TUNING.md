# Tuning

Tune one axis at a time, tilt first. Use `set tilt.kp 0.15` or the dashboard sliders, and `save` when done.

## Why delay matters most

The controller repeatedly adds `Kp * e` to the command. If each measurement is *d* control ticks old, it keeps
correcting an error it has already fixed. For this loop the limits are:

| Delay d (ticks at 30 Hz) | Unstable above Kp | Overshoots above Kp |
|---|---|---|
| 1 (33 ms) | 1.00 | 0.25 |
| 2 (67 ms) | 0.62 | 0.15 |
| 3 (100 ms) | 0.45 | 0.11 |

Formulas: `2 sin(pi / (4d + 2))` and `d^d / (d+1)^(d+1)`.

With `prediction: true`, the estimate is moved forward to the present and compared with the current *command*. The
delay then mostly cancels, so Kp = 0.25 works at 120 ms or more. This depends on `camera.latency_s` being about right.

## The latency value

Simulated ball moving at up to 20 deg/s, real latency versus configured:

| Real | Configured | Result |
|---|---|---|
| 120 ms | 40 ms | fine |
| 200 ms | 120 ms | fine |
| 60 ms | 120 ms | fine with the default `accel_std_deg_s2: 10` |
| 120 ms | 180 ms | degraded (about 60 % of frames within 20 px) |

**Too low is safe. Too high makes the loop unstable.** If unsure, round down.

## Procedure

1. `python -m tools.servo_sweep`: fix reversed axes first.
2. `python -m tools.latency_test`: set `camera.latency_s`.
3. `set prediction off`. Use a static target, with the head starting 15-20 degrees away.
4. `set tilt.kp 0.1`. Raise in steps of 0.05 until it overshoots, then go back to 0.5-0.7 of that value.
5. Raise `tilt.kd` in steps of 0.01 until the remaining overshoot is gone.
6. Target still: lower `tilt.deadband` until the servo starts to chatter, then go one step back up.
7. Repeat for pan.
8. `set prediction on`. Kp can now usually return to 0.2-0.25.
9. Check each step: `python -m tools.plot_run --step`.

## Other knobs

| Setting | Effect |
|---|---|
| `target.accel_std_deg_s2` | higher follows sudden turns better, but tolerates less latency error |
| `kff` | share of the target's own speed added directly; 0 = always trails behind, above 1 = runs ahead |
| `control.actuator_lag_s` | servo delay; about 0.05 for MG996R-class servos |
| `control.max_step_deg`, `slew_deg_s` | hard limits; lower them while testing |
