# Evaluation

Numbers here were **measured on an Apple M5 laptop in simulation** (120 ms injected camera latency, servo lag, backlash,
pixel noise). Cells marked *to measure* need your hardware. Do not present the simulated numbers as hardware results.

Produce any table with `python -m tools.plot_run [--step]` and `python -m tools.bench_detectors --mode <mode>`.

## Tracking a moving ball (60 s, +-25 deg pan at up to 20 deg/s)

| Metric | Simulation | Real head |
|---|---|---|
| FPS mean: capture / detect / control | 30.0 / 30.0 / 30.0 | *to measure* |
| End-to-end latency, mean / 95 % | 134 / 139 ms | *to measure* |
| Mean / RMS error | 13.9 / 15.0 px (1.44 / 1.55 deg) | *to measure* |
| Within +-20 px on both axes | 96.2 % | *to measure* |
| Target lost | 0 % | *to measure* |
| Time to lock | 0.20 s | *to measure* |

## Step response (static ball, 19 deg pan and 8 deg tilt away)

| Metric | Pan | Tilt | Literature | Real head |
|---|---|---|---|---|
| Settling time (to +-1 deg) | 0.63 s | 0.60 s | about 1 s | *to measure* |
| Overshoot | 0.8 % | 0 % | < 5 % | *to measure* |
| Steady-state error | 0.16 deg (1.5 px) | 0.31 deg (3 px) | < 4 px | *to measure* |

## Maximum target speed (+-25 deg sine)

| Peak speed | Within 20 px | Within 60 px | Locked |
|---|---|---|---|
| 20 deg/s | 99 % | 100 % | 100 % |
| 26 deg/s | 59 % | 100 % | 100 % |
| 31 deg/s | 38 % | 100 % | 100 % |
| 39 deg/s | 25 % | 97 % | 99 % |
| 52 deg/s | 11 % | 35 % | 86 % |

The lock is reliable up to about 40 deg/s. Precise centring needs about 20 deg/s or less with the default, cautious filter.

## Detector speed (640x480)

| Stage | M5 laptop | Pi 5 | Jetson |
|---|---|---|---|
| YOLO11n 416 + BoT-SORT, Apple GPU | 16.1 ms (62 FPS) | - | - |
| YOLO11n 320 + BoT-SORT, CPU (PyTorch) | 15.4 ms (65 FPS) | - | - |
| YOLO11n 320 + BoT-SORT, CPU (ONNX) | 15.4 ms (65 FPS) | NCNN: *to measure* | TensorRT: *to measure* |
| YuNet face | 15.8 ms (63 FPS) | *to measure* | *to measure* |
| HSV ball | 1.7 ms (596 FPS) | *to measure* | *to measure* |
| ArUco | 3.1 ms (318 FPS) | *to measure* | *to measure* |
| VitTrack / CSRT / KCF | 4.7 / 16.8 / 2.5 ms | *to measure* | *to measure* |

## Robustness (fill in: 100 frames per cell, count by hand)

Precision = correct detections / all detections. Recall = correct detections / frames where the target is visible.

| Condition | Person P / R | Face P / R | Red ball P / R | Marker P / R |
|---|---|---|---|---|
| Bright, plain background | | | | |
| Bright, cluttered background | | | | |
| Dim | | | | |
| Strong light behind the target | | | | |
| Fast motion | | | | |

## Method for hardware runs

1. Static target, head starting about 20 deg away: `--duration 10 --command "track ..."`, then `plot_run --step`. Five runs.
2. Target moved left and right at a steady pace for 60 s, then `plot_run`.
3. Cover the target for 0.5, 2 and 5 s. Read "mean time to re-acquire".
