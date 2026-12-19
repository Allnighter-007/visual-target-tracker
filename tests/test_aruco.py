import cv2
import numpy as np
import pytest

from tests.helpers import sim_config
from tracker.commands.parser import parse
from tracker.detectors.aruco import ArucoDetector


def scene(*ids, size=120):
    img = np.full((480, 640, 3), 255, np.uint8)
    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for i, marker in enumerate(ids):
        x = 60 + 200 * i
        img[180:180 + size, x:x + size] = cv2.aruco.generateImageMarker(book, marker, size)[..., None]
    return img


def test_finds_the_right_id_and_distance():
    cfg = sim_config()
    found = ArucoDetector(cfg).detect(scene(3, 7), parse("track marker 7", cfg).spec)
    assert [d.cls for d in found] == ["marker 7"]
    assert (found[0].cx, found[0].cy) == pytest.approx((320, 240), abs=1.5)
    # pinhole: distance = f * real size / pixel size = 554 * 0.05 / 120
    assert found[0].distance_m == pytest.approx(0.231, rel=0.03)


def test_robot_uses_configured_ids():
    cfg = sim_config(detector__robot_marker_ids=[3])
    spec = parse("track robot", cfg).spec
    assert [d.cls for d in ArucoDetector(cfg).detect(scene(3, 7), spec)] == ["marker 3"]
    cfg["detector.robot_marker_ids"] = []
    assert len(ArucoDetector(cfg).detect(scene(3, 7), spec)) == 2


def test_nothing_found():
    cfg = sim_config()
    assert ArucoDetector(cfg).detect(scene(), parse("track marker 1", cfg).spec) == []
