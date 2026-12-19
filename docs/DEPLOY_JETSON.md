# Jetson Orin Nano

**Status: not yet run on a Jetson.**

1. Install JetPack, then the torch and torchvision wheels NVIDIA publishes for that exact JetPack version.
   Check: `python3 -c "import torch; print(torch.cuda.is_available())"` must print `True`.
2. Then:

```bash
pip install -r requirements-jetson.txt
pip install --force-reinstall --no-deps "opencv-contrib-python>=4.9,<5"
python -m tools.download_models
yolo export model=models/yolo11n.pt format=engine imgsz=640 half=True device=0   # several minutes, once
python -m tools.bench_detectors --mode jetson
python -m tracker.main --mode jetson --port auto
```

- A TensorRT `.engine` file works only on the board and JetPack version that made it. Export it on the Jetson.
- Full speed: `sudo nvpmodel -m 0 && sudo jetson_clocks`, with a fan.
- A CSI camera needs a GStreamer pipeline; `webcam.py` covers USB cameras. Start with USB.
- If pip replaced NVIDIA's torch, `torch.cuda.is_available()` turns `False`: reinstall the wheel last.
