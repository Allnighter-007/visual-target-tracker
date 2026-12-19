# Architecture

```mermaid
flowchart LR
  CAM[CameraSource] --> C[Capture thread]
  C -- newest frame --> V[Vision thread<br/>detector + tracker]
  V <--> M[TargetManager<br/>state machine + Kalman]
  V -- TargetEstimate --> K[Control thread<br/>30 Hz]
  K -- angles --> S[Serial thread] <-- USB --> MCU[Arduino / ESP32<br/>limits, smoothing, watchdog]
  S -- head angle history --> V
  UI[Terminal / Web / TCP] --> B[CommandBus] --> M
  K -- telemetry --> D[Dashboard thread] & L[CSV log]
```

Threads share only *latest-value slots*: one value, always overwritten. A slow reader skips data; it never lags.

## States

```mermaid
stateDiagram-v2
  IDLE --> SEARCH: track / scan
  SEARCH --> ACQUIRING: candidate
  ACQUIRING --> SEARCH: missed a frame
  ACQUIRING --> LOCKED: 4 hits in a row
  LOCKED --> LOST: no match or low confidence
  LOST --> LOCKED: match near the prediction
  LOST --> REACQUIRE: 0.8 s
  REACQUIRE --> LOCKED: 5 confident hits
  REACQUIRE --> SEARCH: 3 s
  IDLE --> HOMING: home
  HOMING --> IDLE: arrived
```

`stop` leads to IDLE and `estop` to SAFE from every state. SAFE accepts only `reset`. A hand-selected object goes to
IDLE instead of SEARCH, because no detector could recognise it during a sweep.

## Decisions worth explaining

| Decision | Reason |
|---|---|
| Kalman filter on world angles, not pixels | when the head turns, everything moves in the image; adding the head angle first removes our own motion |
| Every command starts a new *epoch* | a frame still being processed for the old target cannot move the head for the new one |
| Objects seen beside the target are remembered as "not the target" | a bystander cannot take over the lock when the target is hidden |
| The serial thread forwards only fresh commands | an unconditional keep-alive would hide a hung controller from the MCU watchdog |
| The MCU repeats all limit checks | the host can crash; the last line of defence must not depend on it |
| Search waits for the first detector result | loading YOLO takes seconds; a blind sweep would pass the target |
| Firmware logic is a plain C++ header | the tests run the real code on a PC, with memory checkers |

## Where to change things

| To add | Implement | Register in |
|---|---|---|
| camera | `camera/base.py: CameraSource` | `open_camera` |
| detector | `detectors/base.py: Detector` | `DetectorBank._get` |
| motor driver | `actuators/base.py: Actuator` | `main.make_actuator` |
| drive base | `actuators/base_drive.py: BaseActuator` | `pipeline.control_loop` |

**Wheeled mode** (`base.enabled`): the follow logic is complete and tested, but only a logging stand-in receives
`cmd_vel`, because no motor driver was specified.

## Pitfalls and where they are handled

| # | Pitfall | Handled by |
|---|---|---|
| 1 | stale frames | `pipeline.capture_loop`, `LatestSlot` |
| 2 | exposure / white balance drift | `camera.lock_exposure`, live HSV sliders, presets |
| 3 | red hue wrap-around | two ranges in `hsv_presets.yaml` |
| 4 | false positives | `acquire_hits`, minimum area, circularity, confidence |
| 5 | lock jumps | lock by id; `_others` in `target_manager.py` |
| 6 | servo jitter | send limits in `serial_link.py`, deadband, MCU smoothing, separate supply |
| 7 | oscillation | latency compensation, gains tested in `test_controller.py` |
| 8 | windup, drifting to a corner | Ki = 0, clamp, reset and hold on loss |
| 9 | speed tied to FPS | `ticks` in `AxisPid.step` |
| 10 | serial desync | framed, checksummed, non-blocking parser |
| 11 | Arduino reset on open | handshake in `SerialLink._handshake` |
| 12 | lost link | 500 ms MCU watchdog |
| 13 | wrong direction, end stops | `servo_sweep.py`, `invert`, limits on both sides |
| 14 | detector flicker | Kalman filter, LOST coasting |
| 15 | `track_buffer` | `YoloDetector.set_fps` |
| 16 | throttling | cooling; CPU temperature in log and dashboard |
| 17 | motion blur | fixed short exposure plus more light |
| 18 | ArUco failures | `DICT_4X4_50`, subpixel corners, `IPPE_SQUARE`, border from `gen_aruco.py` |
| 19 | generic model misses your robot | `train_custom.py` |
| 20 | hard-coded port | USB id auto-detection |
