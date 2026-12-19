# Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `no Arduino/ESP32 found` | charge-only USB cable, missing CH340/CP210x driver, or an unusual board: set `--port COM5` |
| `nothing on ... speaks the tracker protocol` | firmware not flashed, Serial Monitor open, or `framing` differs from the firmware |
| `microcontroller restarted` in the log | brown-out: separate servo supply, capacitor, common ground |
| Head runs away from the target | axis reversed: run `servo_sweep`, set `invert` |
| Slow swinging around the target | `camera.latency_s` too high, or Kp too high: [TUNING](TUNING.md) |
| Buzzing on a still target | raise the deadband, balance the camera, check the supply |
| Always trails behind | latency set too low, `kff` too low, or a slow servo (SG90) |
| Nothing moves, LED solid | e-stop active: release the button, send `reset` |
| Stop LED blinks | no commands from the host for 500 ms |
| `cannot open camera` | another program uses it, wrong `camera.source`, or (macOS) allow the terminal under Privacy > Camera |
| Colour target lost when the light changes | `camera.lock_exposure: true`, then recalibrate on the dashboard |
| Wall or skin detected as "red" or "orange" | raise S low, use `ball` instead of `object` |
| Marker not found | keep the white border, matte paper, at least about 25 px wide in the image |
| Marker distance wrong | `detector.aruco_marker_m` must equal the printed black square; calibrate the camera |
| Dashboard says 403 | open the full link with `?token=` from the terminal |
| Phone cannot open the dashboard | different network, firewall, or the Wi-Fi isolates clients (common on campus): use a hotspot |
| `tracker 'csrt' unavailable` | plain OpenCV replaced contrib: run the second pip line from the README |
| `detection failed: ... not found` | model missing: the message shows the command that creates it |
| Crash mentioning `CascadeClassifier` or a missing tracker | OpenCV 5 is installed; this project needs 4.x |
