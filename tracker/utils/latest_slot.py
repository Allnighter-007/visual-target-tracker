"""A one-item mailbox: writers overwrite, readers always get the newest value."""
from __future__ import annotations

import threading
from typing import Generic, TypeVar

T = TypeVar("T")


class LatestSlot(Generic[T]):
    """Queues add lag when the reader is slower than the writer; this never does."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._value: T | None = None
        self._seq = 0

    def put(self, value: T) -> None:
        with self._cond:
            self._value = value
            self._seq += 1
            self._cond.notify_all()

    def get(self) -> T | None:
        with self._cond:
            return self._value

    def wait_newer(self, seq: int, timeout: float) -> tuple[int, T | None]:
        """Block until something newer than `seq` arrives. Returns (seq, None) on timeout."""
        with self._cond:
            if self._cond.wait_for(lambda: self._seq > seq, timeout):
                return self._seq, self._value
            return seq, None
