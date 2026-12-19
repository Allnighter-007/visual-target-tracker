import cv2
import numpy as np
import pytest

from tests.helpers import sim_config
from tracker.commands.parser import parse
from tracker.detectors.base import IdAssigner
from tracker.detectors.hsv import HsvDetector
from tracker.types import Detection

CFG = sim_config()
DET = HsvDetector(CFG)


def scene(*hues, shape="circle"):
    """Grey image with one saturated shape per hue, left to right."""
    img = np.full((480, 640, 3), 120, np.uint8)
    for i, hue in enumerate(hues):
        bgr = cv2.cvtColor(np.uint8([[[hue, 220, 200]]]), cv2.COLOR_HSV2BGR)[0, 0].tolist()
        x = 100 + 150 * i
        if shape == "circle":
            cv2.circle(img, (x, 200), 30, bgr, -1)
        else:
            cv2.rectangle(img, (x - 60, 192), (x + 60, 208), bgr, -1)
    return img


def find(img, text):
    return DET.detect(img, parse(text, CFG).spec)


@pytest.mark.parametrize("hue", [0, 5, 9, 172, 179])
def test_red_wraps_around(hue):
    d, = find(scene(hue), "track red ball")
    assert (d.cx, d.cy) == pytest.approx((100, 200), abs=1.5) and d.w == pytest.approx(60, abs=4) and d.conf > 0.6


def test_colours_are_separate():
    img = scene(0, 60, 110, 28)
    for text, x in (("track red ball", 100), ("track green ball", 250), ("track blue ball", 400), ("track yellow ball", 550)):
        d, = find(img, text)
        assert d.cx == pytest.approx(x, abs=2)
    assert len(find(img, "track ball")) == 4


def test_bar_is_an_object_but_not_a_ball():
    img = scene(0, shape="bar")
    assert find(img, "track red ball") == []
    assert len(find(img, "track red object")) == 1


def test_small_specks_and_grey_are_ignored():
    img = scene()
    cv2.circle(img, (300, 300), 4, (0, 0, 220), -1)
    assert find(img, "track red ball") == []


def test_ids_survive_a_fast_pan():
    ids = IdAssigner(1.0)
    def frame(t, pan_px):
        dets = [Detection(x - pan_px, 100, 40, 40, 0.9, "ball") for x in (300, 420)]
        ids.assign(dets, (pan_px, 0), t)
        return [d.track_id for d in dets]
    assert frame(0, 0) == [1, 2]
    assert frame(0.03, 120) == [1, 2]       # without compensation ball 2 would now sit on ball 1's old place
