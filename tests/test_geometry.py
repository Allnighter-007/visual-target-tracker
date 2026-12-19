import pytest

from tracker.actuators.base import PoseHistory, ServoMap
from tracker.control.geometry import CameraModel
from tests.helpers import sim_config

CAM = CameraModel.from_fov(640, 480, 60, 46.8)


def test_edges_match_field_of_view():
    assert CAM.pixel_to_angle(320, 240) == (0, 0)
    assert CAM.pixel_to_angle(640, 480) == pytest.approx((30, 23.4))
    assert CAM.pixel_to_angle(0, 0) == pytest.approx((-30, -23.4))


@pytest.mark.parametrize("x,y", [(0, 0), (100, 400), (500, 10)])
def test_round_trip(x, y):
    assert CAM.angle_to_pixel(*CAM.pixel_to_angle(x, y)) == pytest.approx((x, y))


def test_angles_do_not_depend_on_resolution():
    hd = CameraModel.from_fov(1280, 960, 60, 46.8)
    assert hd.pixel_to_angle(1000, 200) == pytest.approx(CAM.pixel_to_angle(500, 100))


def test_calibration_is_scaled(tmp_path):
    (tmp_path / "c.yaml").write_text("{fx: 1000, fy: 1000, width: 1280, height: 960}")
    cam = CameraModel.from_config(sim_config(camera__calibration=str(tmp_path / "c.yaml")), 640, 480)
    assert (cam.fx, cam.fy) == (500, 500)


def test_pose_history_interpolates_and_clamps():
    h = PoseHistory()
    assert h.at(1) is None
    h.add(1.0, (10, 20))
    h.add(2.0, (20, 40))
    assert h.at(1.5) == (15, 30) and h.at(0) == (10, 20) and h.at(9) == (20, 40)


def test_inverted_axis():
    cfg = sim_config(control__pan__invert=True, control__pan__min_deg=20, control__pan__max_deg=170)
    m = ServoMap(cfg)
    assert m.convert((100, 80)) == (80, 80) and m.convert(m.convert((100, 80))) == (100, 80)
    assert m.servo_limits()[0] == (10, 160)
