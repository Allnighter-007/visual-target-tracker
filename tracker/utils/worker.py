"""Supervised thread: logs a crash, restarts, and gives up safely if it keeps crashing."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

log = logging.getLogger(__name__)

MAX_CRASHES = 5
CRASH_WINDOW_S = 60.0
RESTART_DELAY_S = 1.0


class Worker(threading.Thread):
    """Runs `body()` until it returns or `stop` is set. `body` must check `stop` itself."""

    def __init__(self, name: str, body: Callable[[], None], stop: threading.Event,
                 on_fatal: Callable[[str], None]) -> None:
        super().__init__(name=name, daemon=True)
        self._body, self._stop_event, self._on_fatal = body, stop, on_fatal

    def run(self) -> None:
        crashes: list[float] = []
        while not self._stop_event.is_set():
            try:
                self._body()
                return
            except Exception:
                log.exception("thread %s crashed", self.name)
                now = time.monotonic()
                crashes = [t for t in crashes if now - t < CRASH_WINDOW_S] + [now]
                if len(crashes) >= MAX_CRASHES:
                    self._on_fatal(f"thread {self.name} keeps crashing")
                    return
                self._stop_event.wait(RESTART_DELAY_S)
