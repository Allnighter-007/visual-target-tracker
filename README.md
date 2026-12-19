# Command-driven visual target tracker

A camera on a pan-tilt head that follows what you tell it to: `track person`, `track red ball`, `track marker 7`.
A computer does the vision. An Arduino or ESP32 moves two servos and keeps the head safe. Everything also runs in a
simulator with no hardware.

<!-- demo GIF: record one with `record on`, then convert the mp4 from logs/ -->

## Quick start

Python 3.10-3.12 is recommended (developed on 3.12).

```bash
python -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --force-reinstall --no-deps "opencv-contrib-python>=4.9,<5"
python -m tools.download_models           # YOLO11n, YuNet, VitTrack (about 7 MB)

python -m tracker.main --mode sim         # no hardware needed; prints the dashboard link
```

The second `pip` line matters: `ultralytics` installs plain `opencv-python` over the contrib build, which removes the
CSRT and KCF fallback trackers.

With hardware: flash the firmware ([firmware/README.md](firmware/README.md)), wire it
([docs/HARDWARE.md](docs/HARDWARE.md)), then:

```bash
python -m tools.servo_sweep --port auto            # directions and limits: do this first
python -m tools.latency_test                       # put the result in camera.latency_s
python -m tracker.main --mode laptop --port auto
```

| Mode | Vision | Motors |
|---|---|---|
| `sim` | simulated camera | simulated |
| `laptop` | webcam, YOLO in PyTorch | Arduino/ESP32 over USB |
| `pi5` | Pi camera, YOLO in NCNN every 4th frame | same ([guide](docs/DEPLOY_PI5.md)) |
| `jetson` | webcam, YOLO in TensorRT | same ([guide](docs/DEPLOY_JETSON.md)) |

Useful options: `--command "track face"`, `--video clip.mp4`, `--set control.pan.kp=0.2`, `--headless`, `--duration 30`.

## Run it on a laptop webcam (no servos)

Three terminals, all opened in the project folder (`cd` into it first). macOS asks for camera permission the first
time: allow it for your terminal app, then run the command again.

**Terminal 1: start the tracker**

```bash
source .venv/bin/activate
python -m tracker.main --mode laptop --set actuator=sim --set dashboard.host=127.0.0.1 --command "track face"
```

`actuator=sim` stands in for the servo board. `dashboard.host=127.0.0.1` keeps the dashboard on this computer only, so
no token is needed. Use `track face` when you sit at the laptop: `track person` expects the whole body in view and
reads too far away otherwise. Type more commands here (`track person`, `track red ball`, `stop`, `status`, `quit`).

**See the video feed:** open http://127.0.0.1:8080 in a browser. It shows the webcam with boxes around what was
detected and the locked target highlighted. Drag a box on the video to track anything.

**Terminal 2: live location, direction and distance of the locked target**

```bash
while true; do curl -s "http://127.0.0.1:8080/api/state" | python3 -c "import sys,json;d=json.load(sys.stdin);print(d['state'],d['target_class'],'px',round(d['e_px_x'] or 0),round(d['e_px_y'] or 0),'deg',round(d['e_deg_pan'] or 0,1),round(d['e_deg_tilt'] or 0,1),'dist',d['distance_m'])"; sleep 0.2; done
```

Paste it as one line and stop it with Ctrl+C. Example output: `LOCKED face px 45 99 deg 4.6 10.1 dist 0.62`

| Value | Meaning |
|---|---|
| `px` x y | offset of the target from the frame centre, in pixels |
| `deg` pan tilt | turn needed to centre it: **+pan = turn right, +tilt = tilt down** (negative = left, up) |
| `dist` | metres. Measured for ArUco markers, estimated from box size for the rest (about ±25%; sizes in `detector.real_height_m`) |

Values are 0 and `dist` is `None` while nothing is locked. Every frame is also saved to `logs/run_*.csv`
(columns `cx`, `cy`, `e_px_x`, `e_px_y`, `e_deg_pan`, `e_deg_tilt`, `distance_m`).

To view from a phone on the same Wi-Fi, leave out `--set dashboard.host=127.0.0.1` and open the full link (with
`?token=...`) printed in terminal 1. The terminal 2 address then becomes `.../api/state?token=<that token>`.

## Commands

The same text works in the terminal, on the dashboard and over the network.

| Command | Effect |
|---|---|
| `track person`, `face`, `car`, `truck`, `bus`, `motorcycle`, `bicycle`, `vehicle`, `any` | detect and lock on one |
| `track red ball`, `track blue object` | colour target; colours are in `config/hsv_presets.yaml` |
| `track marker 7` | a specific ArUco marker, with distance |
| `track robot` | see below |
| `track click`, or `select x y w h` | anything: drag a box on the dashboard |
| `track id 3`, `next` | switch to another visible candidate |
| `stop`, `home`, `scan`, `jog 5 -2` | hold, go home, sweep, move by hand |
| `estop`, `reset` | emergency stop; nothing moves until `reset` |
| `set kp 0.2`, `set pan.kp 0.2`, `set prediction off`, `set hsv red ...`, `save` | live tuning |
| `record on`, `status`, `help`, `quit` | |

**`track robot`:** the standard COCO model has no robot class. Use one of:
1. An ArUco marker on the robot (`python -m tools.gen_aruco 7`). Works immediately; this is the default.
2. Your own model (`tools/train_custom.py`, then set `detector.robot_model`).
3. `track click`.

**Network:** JSON lines on TCP port 8765, this computer only by default:

```bash
echo '{"cmd": "track", "target": "person"}' | nc 127.0.0.1 8765
```

The dashboard also accepts `POST /api/command` with the same JSON. It is reachable from phones on the same Wi-Fi, so it
is protected by a random token: open the complete link printed at start-up. The connection is plain HTTP, so use it on
a network you trust.

## How it works (for the report and viva)

1. **Capture** keeps only the newest frame. Old frames in a queue would add delay, and delay causes overshoot.
2. **Detection** finds candidates (YOLO, YuNet, HSV or ArUco). Each gets an id that survives camera motion.
3. **The state machine** locks on one id after 4 hits in a row and never jumps to another object. If the target
   disappears it coasts on the prediction, then re-acquires by distance, size and colour, then searches.
4. **Pixels become angles** (`atan((x - W/2) / f)`), so the gains do not depend on the camera.
5. **A Kalman filter** works on the target's *world* direction: head angle at the moment of the photo plus the angle in
   the image. It estimates where the target is *now*, not where it was 120 ms ago.
6. **The controller** moves the command by `Kp*e + Kd*de` plus the target's own speed. Servos hold position by
   themselves, so the command acts as the integrator and Ki is 0.
7. **The microcontroller** checks the checksum, clamps the angles, limits the speed, and stops if it hears nothing for
   500 ms, whatever the host does.

More: [ARCHITECTURE](docs/ARCHITECTURE.md), [TUNING](docs/TUNING.md), [EVALUATION](docs/EVALUATION.md),
[TROUBLESHOOTING](docs/TROUBLESHOOTING.md).

## Tests

```bash
python -m pytest
```

They include the closed control loop in simulation, the serial thread against a mock microcontroller, and the real
firmware logic compiled for the PC.

## Licences

Ultralytics YOLO is AGPL-3.0: fine for coursework, but a closed-source product would need their commercial licence.
The simulator shows photos that ship with that package; they are not copied here.
