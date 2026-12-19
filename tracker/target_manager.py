"""Decides what is being tracked: lock, loss, coasting and re-acquisition (the state machine)."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from math import exp, hypot

import cv2
import numpy as np

from .control.geometry import CameraModel
from .control.kalman import BearingKalman
from .types import Detection, State, TargetEstimate, TargetSpec
from .utils.config import Config

log = logging.getLogger(__name__)

Pose = tuple[float, float]
HIST_EVERY = 10             # refresh the stored appearance every n locked frames
LOOKING = (State.SEARCH, State.ACQUIRING, State.LOCKED, State.LOST, State.REACQUIRE)


@dataclass(frozen=True, slots=True)
class Snapshot:
    """A consistent view for the other threads."""
    state: State
    spec: TargetSpec | None
    epoch: int
    locked_id: int | None


def histogram(frame: np.ndarray, det: Detection) -> np.ndarray | None:
    """Hue/saturation histogram of the box centre (the edges are mostly background)."""
    h, w = frame.shape[:2]
    x0, x1 = int(max(0, det.cx - det.w / 4)), int(min(w, det.cx + det.w / 4 + 1))
    y0, y1 = int(max(0, det.cy - det.h / 4)), int(min(h, det.cy + det.h / 4 + 1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist, 1.0, 0, cv2.NORM_L1)


class TargetManager:
    """Commands come from any thread; `update` is called by the vision thread once per frame."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._lock = threading.RLock()
        self._state = State.IDLE
        self._spec: TargetSpec | None = None
        self._epoch = 0
        self._dets: list[Detection] = []
        self._wanted_id: int | None = None      # `track id n` / `next`: only this id may be acquired
        self._clear()

    def _clear(self) -> None:
        self._id: int | None = None
        self._cls = ""
        self._size = (0.0, 0.0)
        self._hits = 0
        self._last_hit: Detection | None = None
        self._since = 0.0
        self._kf: BearingKalman | None = None
        self._hist: np.ndarray | None = None
        self._frames_locked = 0
        self._others: set[int] = set()

    def _go(self, state: State, t: float = 0.0) -> None:
        if state is not self._state:
            log.info("%s -> %s", self._state.value, state.value)
        self._state, self._since, self._hits, self._last_hit = state, t, 0, None

    # ---- commands -------------------------------------------------------------------------------

    def _command(self, state: State) -> None:
        """New epoch: results computed for the previous command are now ignored everywhere."""
        self._epoch += 1
        self._clear()
        if state is not State.SEARCH and self._spec and self._spec.kind == "click":
            self._spec = None           # its tracker ends here, and its box is out of date
        self._go(state)

    def _check_safe(self) -> None:
        if self._state is State.SAFE:
            raise ValueError("emergency stop is active; send 'reset' first")

    def track(self, spec: TargetSpec) -> None:
        with self._lock:
            self._check_safe()
            self._spec, self._wanted_id, self._dets = spec, None, []
            self._command(State.SEARCH)

    def lock_id(self, track_id: int) -> None:
        with self._lock:
            self._check_safe()
            if self._spec and self._spec.kind == "click":
                raise ValueError("a hand-selected object is the only target; use 'track ...' to change")
            ids = sorted(d.track_id for d in self._dets if d.track_id is not None)
            if track_id not in ids:
                raise ValueError(f"no target with id {track_id} in view (ids: {ids or 'none'})")
            self._wanted_id = track_id
            self._command(State.SEARCH)

    def next(self) -> int:
        with self._lock:
            self._check_safe()
            ids = sorted(d.track_id for d in self._dets if d.track_id is not None)
            if not ids:
                raise ValueError("no candidates in view")
            current = self._id if self._id is not None else -1
            chosen = next((i for i in ids if i > current), ids[0])
            self.lock_id(chosen)
            return chosen

    def stop(self) -> None:
        with self._lock:
            if self._state is State.SAFE:
                return
            self._command(State.IDLE)

    def home(self) -> None:
        with self._lock:
            self._check_safe()
            self._command(State.HOMING)

    def homed(self) -> None:
        with self._lock:
            if self._state is State.HOMING:
                self._command(State.IDLE)

    def scan(self, default: TargetSpec) -> TargetSpec:
        """Sweep for the last target, or for anything if there was none."""
        with self._lock:
            self.track(self._spec if self._spec and self._spec.kind != "click" else default)
            return self._spec

    def estop(self) -> None:
        with self._lock:
            if self._state is not State.SAFE:
                self._command(State.SAFE)

    def reset(self) -> None:
        with self._lock:
            if self._state is State.SAFE:
                self._command(State.IDLE)

    def snapshot(self) -> Snapshot:
        with self._lock:
            return Snapshot(self._state, self._spec, self._epoch, self._id)

    @property
    def detections(self) -> list[Detection]:
        with self._lock:
            return list(self._dets)

    # ---- per-frame logic ------------------------------------------------------------------------

    def update(self, dets: list[Detection], t: float, pose: Pose, cam: CameraModel, epoch: int,
               frame: np.ndarray | None = None) -> TargetEstimate | None:
        """`t`: capture time. `pose`: head angles at that time. Returns None if a newer command arrived."""
        with self._lock:
            if epoch != self._epoch:
                return None
            self._dets = dets
            hit = None
            if self._state in LOOKING:
                hit = getattr(self, f"_in_{self._state.value.lower()}")(dets, t, pose, cam, frame)
            return self._estimate(hit, t, pose, cam)

    def _estimate(self, hit: Detection | None, t: float, pose: Pose, cam: CameraModel) -> TargetEstimate:
        base = dict(t_capture=t, epoch=self._epoch, state=self._state, track_id=self._id, cls=self._cls)
        if self._kf is not None:
            base |= dict(bearing=self._kf.bearing, rate=self._kf.rate, w=self._size[0], h=self._size[1])
        if hit is not None:
            return TargetEstimate(**base | dict(
                visible=True, cx=hit.cx, cy=hit.cy, w=hit.w, h=hit.h, conf=hit.conf, track_id=hit.track_id,
                cls=hit.cls, distance_m=hit.distance_m or self._distance(hit, cam),
                err_deg=cam.pixel_to_angle(hit.cx, hit.cy)))
        return TargetEstimate(**base)

    def _distance(self, hit: Detection, cam: CameraModel) -> float | None:
        """Pinhole range from apparent height; 'red ball' uses the 'ball' size."""
        sizes = self._cfg["detector.real_height_m"] or {}
        real = sizes.get(hit.cls, sizes.get(hit.cls.split()[-1]))
        return real * cam.fy / hit.h if real and hit.h > 0 else None

    def _select(self, dets: list[Detection], cam: CameraModel) -> Detection | None:
        """Large and central wins; never simply the first in the list."""
        if self._wanted_id is not None:
            return next((d for d in dets if d.track_id == self._wanted_id), None)
        if not dets:
            return None
        if self._spec.kind == "any":
            return max(dets, key=lambda d: d.conf)
        biggest = max(d.area for d in dets)
        half_diagonal = hypot(cam.width, cam.height) / 2
        return max(dets, key=lambda d: d.area / biggest
                   + 1 - hypot(d.cx - cam.width / 2, d.cy - cam.height / 2) / half_diagonal)

    def _in_search(self, dets, t, pose, cam, frame) -> Detection | None:
        usable = [d for d in dets if d.conf >= self._cfg["target.drop_conf"]]
        found = self._select(usable, cam)
        if found is None:
            if self._wanted_id is not None and t - (self._since or t) > self._cfg["target.reacquire_s"]:
                log.info("id %d is gone, looking for any %s", self._wanted_id, self._spec.label)
                self._wanted_id = None
            self._since = self._since or t
            return None
        self._go(State.ACQUIRING, t)
        self._hits, self._last_hit = 1, found
        return found

    def _in_acquiring(self, dets, t, pose, cam, frame) -> Detection | None:
        """Several frames in a row: one-frame false positives never move the head."""
        hit = next((d for d in dets if d.track_id == self._last_hit.track_id
                    and d.conf >= self._cfg["target.drop_conf"]), None)
        if hit is None:
            self._go(State.SEARCH, t)
            return None
        self._hits, self._last_hit = self._hits + 1, hit
        if self._hits >= self._cfg["target.acquire_hits"]:
            self._lock_on(hit, t, pose, cam, frame, fresh=True)
        return hit

    def _lock_on(self, hit: Detection, t, pose, cam, frame, fresh: bool) -> None:
        bearing = self._bearing(hit, pose, cam)
        if fresh or self._kf is None:
            self._kf = BearingKalman(self._cfg["target.measurement_std_deg"], self._cfg["target.accel_std_deg_s2"])
            self._kf.reset(bearing, t)
        else:
            self._kf.update(bearing, t)
        self._others.discard(hit.track_id)
        self._go(State.LOCKED, t)
        self._remember(hit)
        if fresh and frame is not None:
            self._hist = histogram(frame, hit)
        log.info("locked on %s id %s", hit.cls, hit.track_id)

    def _remember(self, hit: Detection) -> None:
        self._id, self._cls, self._size = hit.track_id, hit.cls, (hit.w, hit.h)

    @staticmethod
    def _bearing(hit: Detection, pose: Pose, cam: CameraModel) -> Pose:
        err = cam.pixel_to_angle(hit.cx, hit.cy)
        return pose[0] + err[0], pose[1] + err[1]

    def _in_locked(self, dets, t, pose, cam, frame) -> Detection | None:
        hit = next((d for d in dets if d.track_id == self._id), None)     # only ever our own id
        if hit is None or hit.conf < self._cfg["target.drop_conf"]:
            self._go(State.LOST, t)
            return self._in_lost(dets, t, pose, cam, frame)
        self._kf.update(self._bearing(hit, pose, cam), t)
        self._remember(hit)
        self._frames_locked += 1
        if frame is not None and self._frames_locked % HIST_EVERY == 0:
            new = histogram(frame, hit)
            if new is not None:
                self._hist = new if self._hist is None else 0.8 * self._hist + 0.2 * new
        # Anything seen next to our target is certainly not our target, so it can never take the lock.
        self._others |= {d.track_id for d in dets if d is not hit and d.track_id is not None
                         and (abs(d.cx - hit.cx) > hit.w / 2 or abs(d.cy - hit.cy) > hit.h / 2)}
        return hit

    def _match(self, dets, radius_deg: float, min_conf: float, pose, cam, frame) -> Detection | None:
        """Best candidate near the predicted bearing: distance + size similarity + appearance."""
        best, best_score = None, self._cfg["target.accept_score"]
        for d in dets:
            if d.conf < min_conf or d.track_id in self._others:
                continue
            b, p = self._bearing(d, pose, cam), self._kf.bearing
            distance = hypot(b[0] - p[0], b[1] - p[1])
            if distance > radius_deg:
                continue
            old_area = max(self._size[0] * self._size[1], 1.0)
            size = min(d.area, old_area) / max(d.area, old_area, 1.0)
            looks = 0.5                                     # unknown: neither for nor against
            if frame is not None and self._hist is not None:
                hist = histogram(frame, d)
                if hist is not None:
                    looks = 1 - cv2.compareHist(self._hist.astype(np.float32), hist, cv2.HISTCMP_BHATTACHARYYA)
            score = 0.4 * exp(-distance / radius_deg) + 0.2 * size + 0.4 * looks
            if d.track_id == self._id:
                score += 0.3
            if score > best_score:
                best, best_score = d, score
        return best

    def _in_lost(self, dets, t, pose, cam, frame) -> Detection | None:
        """Short gap: keep moving along the prediction, slowing down."""
        self._kf.coast(t, self._cfg["target.coast_decay_s"])
        size_deg = max(cam.pixel_to_angle(cam.width / 2 + s, 0)[0] for s in self._size)
        hit = self._match(dets, self._cfg["target.reacquire_base_deg"] / 2 + size_deg / 2,
                          self._cfg["target.drop_conf"], pose, cam, frame)
        if hit is not None:
            self._lock_on(hit, t, pose, cam, frame, fresh=False)
            return hit
        if t - self._since > self._cfg["target.coast_s"]:
            self._go(State.REACQUIRE, t)
        return None

    def _in_reacquire(self, dets, t, pose, cam, frame) -> Detection | None:
        """Longer gap: hold still and accept only a confident, repeated match in a growing window."""
        self._kf.coast(t, self._cfg["target.coast_decay_s"])
        waited = t - self._since
        radius = self._cfg["target.reacquire_base_deg"] + self._cfg["target.reacquire_growth_deg_s"] * waited
        hit = self._match(dets, radius, self._cfg["target.accept_conf"], pose, cam, frame)
        if hit is not None:
            same = self._last_hit is not None and self._last_hit.track_id == hit.track_id
            self._hits, self._last_hit = (self._hits + 1 if same else 1), hit
            if self._hits >= self._cfg["target.accept_hits"]:
                self._lock_on(hit, t, pose, cam, frame, fresh=True)
            return hit
        self._hits, self._last_hit = 0, None
        if waited > self._cfg["target.reacquire_s"]:
            if self._spec.kind == "click":
                # A hand-picked object has no detector, so a sweep could never recognise it.
                log.warning("selected object lost; drag a new box to continue")
                self.stop()
            else:
                self._wanted_id = None
                self._clear()
                self._go(State.SEARCH, t)
        return None
