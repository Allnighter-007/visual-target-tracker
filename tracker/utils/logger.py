"""Console logging setup and the per-tick CSV log used for the report."""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path

FIELDS = ["t", "state", "target_class", "track_id", "cx", "cy", "e_px_x", "e_px_y", "e_deg_pan", "e_deg_tilt",
          "pan_cmd", "tilt_cmd", "fps_capture", "fps_detect", "latency_ms", "conf",
          # extras after the columns required by the spec
          "pan_actual", "tilt_actual", "fps_control", "cpu_temp_c", "distance_m"]

FLUSH_S = 1.0


def setup_logging(level: str) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)   # one line per dashboard poll is noise


class CsvLogger:
    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / time.strftime("run_%Y%m%d_%H%M%S.csv")
        self._file = self.path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, FIELDS)
        self._writer.writeheader()
        self._flushed = time.monotonic()

    def write(self, row: dict) -> None:
        self._writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})
        if time.monotonic() - self._flushed > FLUSH_S:
            self._file.flush()
            self._flushed = time.monotonic()

    def close(self) -> None:
        self._file.close()
