# Raspberry Pi 5

**Status: not yet run on a Pi.** The code paths exist and NCNN, `picamera2` and PCA9685 support is written, but only the
PCA9685 logic has been tested (against a fake I2C bus).

```bash
sudo apt install -y python3-picamera2 python3-venv
python3 -m venv --system-site-packages .venv        # so the venv can see picamera2
source .venv/bin/activate
pip install -r requirements-pi.txt
pip install --force-reinstall --no-deps "opencv-contrib-python>=4.9,<5"
python -m tools.download_models
yolo export model=models/yolo11n.pt format=ncnn imgsz=320
python -m tools.bench_detectors --mode pi5
python -m tracker.main --mode pi5 --port auto
```

- Serial permission: `sudo usermod -aG dialout $USER`, then log in again.
- USB webcam instead of the Pi camera: `--set camera.driver=webcam`.
- If the Python version or numpy clashes with the system's picamera2, use a USB webcam first.
- Too slow? Raise `detector.detect_every_n`. Watch the CPU temperature: above 80 C the Pi slows down.
- No microcontroller: enable I2C in `raspi-config` and use `--set actuator=pca9685`. The watchdog then lives in the same
  program it watches, so a frozen Pi holds the last position with nothing to intervene. Prefer the MCU.

## Hailo AI HAT+

Not implemented. It needs a new `Detector` around Hailo's Python API with a compiled `.hef` model, returning the same
`Detection` objects; set `gives_ids = False` and the built-in id assignment does the rest. Test NCNN first.
