import pytest

from tests.helpers import SimLoop, locked, sim_config
from tracker.commands.parser import any_spec, parse
from tracker.control.geometry import CameraModel
from tracker.target_manager import TargetManager
from tracker.types import Detection, State

CAM = CameraModel.from_fov(640, 480, 60, 46.8)
POSE = (90.0, 90.0)


class Driver:
    """Feeds hand-made detections at 30 fps."""

    def __init__(self, text="track person"):
        self.cfg = sim_config()
        self.m = TargetManager(self.cfg)
        self.t = 10.0
        self.m.track(parse(text, self.cfg).spec)

    def feed(self, *dets, n=1):
        for _ in range(n):
            self.t += 1 / 30
            self.est = self.m.update([Detection(*d) for d in dets], self.t, POSE, CAM, self.m.snapshot().epoch)
        return self.m.snapshot().state


def person(x, track_id, conf=0.9, size=80, y=240):
    return (x, y, size, size, conf, "person", track_id)


def test_needs_consecutive_hits():
    d = Driver()
    assert d.feed(person(300, 1), n=3) is State.ACQUIRING
    assert d.feed() is State.SEARCH                     # one gap starts over
    assert d.feed(person(300, 1), n=4) is State.LOCKED


def test_picks_large_and_central_not_first():
    d = Driver()
    d.feed(person(40, 1, size=40), person(330, 2), person(600, 3, size=50), n=4)
    assert d.m.snapshot().locked_id == 2


def test_never_jumps_to_a_bigger_object():
    d = Driver()
    d.feed(person(300, 1), n=4)
    d.feed(person(320, 2, size=300, conf=0.99), person(300, 1, conf=0.5), n=60)
    assert d.m.snapshot().locked_id == 1


def test_bystander_cannot_take_over_after_loss():
    """Someone seen next to the target is known not to be the target."""
    d = Driver()
    d.feed(person(300, 1), person(400, 2), n=10)
    assert d.feed(person(310, 2), n=90) in (State.LOST, State.REACQUIRE)


def test_short_gap_coasts_then_relocks_even_with_a_new_id():
    d = Driver()
    for i in range(10):
        d.feed(person(300 + 3 * i, 1))
    before = d.est.bearing[0]
    assert d.feed(n=10) is State.LOST
    assert d.est.bearing[0] > before and not d.est.visible      # still moving along the prediction
    rate = d.est.rate[0]
    d.feed(n=5)
    assert 0 < d.est.rate[0] < rate                             # and slowing down
    assert d.feed(person(345, 9)) is State.LOCKED and d.m.snapshot().locked_id == 9


def test_loss_sequence_and_hysteresis():
    d = Driver()
    d.feed(person(300, 1), n=10)
    assert d.feed(person(300, 1, conf=0.3)) is State.LOST       # below drop_conf
    assert d.feed(n=30) is State.REACQUIRE
    assert d.feed(person(300, 1, conf=0.5), n=10) is State.REACQUIRE     # above drop, below accept
    assert d.feed(person(300, 1, conf=0.7), n=4) is State.REACQUIRE
    assert d.feed(person(300, 1, conf=0.7)) is State.LOCKED     # fifth confident frame


def test_reacquire_window_grows_then_search():
    d = Driver()
    d.feed(person(300, 1), n=10)
    d.feed(n=30)
    far = person(500, 5)
    assert d.feed(far, n=6) is State.REACQUIRE                  # 17 degrees away: too far at first
    assert d.feed(far, n=60) is State.LOCKED
    d.feed(n=30)
    assert d.feed(n=100) is State.SEARCH


def test_commands():
    d = Driver()
    d.feed(person(300, 1), person(500, 2), n=10)
    with pytest.raises(ValueError, match="ids: \\[1, 2\\]"):
        d.m.lock_id(7)
    d.m.lock_id(2)
    d.feed(person(300, 1), person(500, 2), n=5)
    assert d.m.snapshot().locked_id == 2
    assert d.m.next() == 1
    d.m.stop()
    assert d.feed(person(300, 1), n=10) is State.IDLE
    assert d.m.scan(any_spec()).label == "person"
    d.m.home()
    assert d.m.snapshot().state is State.HOMING
    d.m.homed()
    assert d.m.snapshot().state is State.IDLE


def test_estop_blocks_everything_until_reset():
    d = Driver()
    d.m.estop()
    for action in (lambda: d.m.track(any_spec()), d.m.home, d.m.next, lambda: d.m.scan(any_spec())):
        with pytest.raises(ValueError, match="reset"):
            action()
    d.m.stop()
    assert d.feed(person(300, 1), n=9) is State.SAFE
    d.m.reset()
    assert d.m.snapshot().state is State.IDLE


def test_results_for_an_old_command_are_dropped():
    d = Driver()
    old = d.m.snapshot().epoch
    d.m.track(any_spec())
    assert d.m.update([Detection(*person(300, 1))], 11, POSE, CAM, old) is None


@pytest.mark.parametrize("gap,visited", [(0.3, {State.LOST}), (1.5, {State.LOST, State.REACQUIRE}),
                                         (6, {State.LOST, State.REACQUIRE, State.SEARCH})])
def test_occlusion_in_closed_loop(gap, visited):
    loop = SimLoop(sim_config())
    loop.command("track red ball")
    loop.run(3)
    loop.target()["hidden"] = True
    states = {r["state"] for r in loop.run(gap)}
    assert visited <= states
    loop.target()["hidden"] = False
    loop.run(12)
    assert locked(loop.run(3)) == 1.0


def test_distance_from_box_height():
    d = Driver()
    d.feed(person(320, 1, size=200), n=5)
    assert d.est.distance_m == pytest.approx(1.7 * CAM.fy / 200)    # about 4.7 m
    d = Driver("track marker 3")
    d.feed((320, 240, 50, 50, 1.0, "marker 3", None, 2.5), n=5)
    assert d.est.distance_m == 2.5                                  # measured distance wins
