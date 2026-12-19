"""The whole application with real threads, driven through every command source."""
import csv
import json
import socket
import time

import pytest

from tests.helpers import sim_config
from tests.test_mock_mcu import wait
from tools.mock_mcu import MockServer
from tracker.main import App
from tracker.types import State


@pytest.fixture
def make_app(tmp_path):
    apps = []

    def make(**overrides):
        cfg = sim_config(**{"logging__dir": str(tmp_path), "net_api__port": 0, "dashboard__port": 0,
                            "dashboard__host": "127.0.0.1", "startup_commands": []} | overrides)
        app = App(cfg)
        app.start()
        apps.append(app)
        assert wait(lambda: app.shared.frames.get() is not None and app.shared.telemetry.get())
        return app
    yield make
    for app in apps:
        app.close()


def state(app):
    return app.shared.manager.snapshot().state


def ok(app, text):
    reply = app.bus.submit(text, "test")
    assert reply["ok"], reply
    return reply["message"]


def test_every_command(make_app, tmp_path):
    app = make_app()
    app.cfg.dir = tmp_path                              # `save` must not touch the real config
    ok(app, "track red ball")
    assert wait(lambda: state(app) is State.LOCKED)
    assert wait(lambda: "LOCKED" in ok(app, "status")) and "track marker <id>" in ok(app, "help")
    ok(app, "set kp 0.2")
    ok(app, "set pan.deadband 1")
    ok(app, "set hsv custom 1 2 3 4 5 6")
    ok(app, "save")
    assert "kp: 0.2" in (tmp_path / "local.yaml").read_text()
    ok(app, "set hsv custom 9 9 9 10 10 10")
    ok(app, "load hsv")
    assert app.cfg["hsv"]["custom"] == [[[1, 2, 3], [4, 5, 6]]]
    ok(app, "record on")
    time.sleep(1)
    ok(app, "record off")
    ok(app, "track ball")
    assert wait(lambda: len(app.shared.manager.detections) >= 2 and state(app) is State.LOCKED)
    first = app.shared.manager.snapshot().locked_id
    ok(app, "next")
    assert wait(lambda: state(app) is State.LOCKED and app.shared.manager.snapshot().locked_id != first)
    other = next(d.track_id for d in app.shared.manager.detections
                 if d.track_id != app.shared.manager.snapshot().locked_id)
    ok(app, f"track id {other}")
    assert wait(lambda: app.shared.manager.snapshot().locked_id == other)
    ok(app, "stop")
    assert state(app) is State.IDLE
    ok(app, "jog 5 -3")
    ok(app, "home")
    assert wait(lambda: state(app) is State.IDLE)
    assert app.shared.actuator.pose() == pytest.approx((90, 90), abs=1.1)
    ok(app, "track marker 7")
    assert wait(lambda: state(app) is State.LOCKED, 15)
    ok(app, "track robot")
    assert wait(lambda: state(app) is State.LOCKED, 15)
    assert "drag" in ok(app, "track click")
    ok(app, "scan")
    assert state(app) is not State.IDLE
    ok(app, "estop")
    assert state(app) is State.SAFE and app.shared.actuator.estopped
    for text in ("track person", "home", "jog 1 1", "next"):
        assert "reset" in app.bus.submit(text, "test")["message"]
    ok(app, "reset")
    assert state(app) is State.IDLE
    ok(app, "quit")
    assert app.stop.is_set()
    app.close()
    assert next(tmp_path.glob("video_*.mp4")).stat().st_size > 1000
    rows = list(csv.DictReader(next(tmp_path.glob("run_*.csv")).open()))
    assert len(rows) > 50 and "LOCKED" in {r["state"] for r in rows}


def test_click_select(make_app):
    app = make_app()
    assert "fit inside" in app.bus.submit("select 600 400 200 200", "test")["message"] and state(app) is State.IDLE
    ok(app, "track blue ball")
    assert wait(lambda: state(app) is State.LOCKED)
    time.sleep(1.5)
    e = app.shared.estimates.get()
    ok(app, f"select {int(e.cx - e.w / 2)} {int(e.cy - e.h / 2)} {int(e.w)} {int(e.h)}")
    assert wait(lambda: state(app) is State.LOCKED)
    time.sleep(2)
    assert state(app) is State.LOCKED and app.shared.estimates.get().cls == "selected object"
    assert app.shared.actuator.pose() == pytest.approx((60, 72), abs=3)
    assert "only target" in app.bus.submit("next", "test")["message"]
    ok(app, "estop")
    ok(app, "reset")
    time.sleep(0.3)
    assert app.shared.manager.snapshot().spec is None and not app.shared.manager.detections


def test_network_api(make_app):
    app = make_app()
    with socket.create_connection(("127.0.0.1", app._servers[0].port)) as conn:
        f = conn.makefile("rw")
        for line, good in (('{"cmd":"track","target":"red ball"}', True), ("nonsense", False), ('{"cmd":"fly"}', False)):
            f.write(line + "\n")
            f.flush()
            assert json.loads(f.readline())["ok"] is good
    assert wait(lambda: state(app) is State.LOCKED)


def test_web_and_token(make_app):
    from tracker.ui.web_dashboard import create_app
    app = make_app()
    web = create_app(app.shared, app.bus, None).test_client()
    assert web.get("/").status_code == 200 and web.get("/api/state").json["state"] == "IDLE"
    assert web.post("/api/command", json={"text": "track red ball"}).json["ok"]
    assert web.post("/api/command", json={"cmd": "track", "target": "nothing"}).status_code == 400
    assert web.post("/api/command", data="text=estop").status_code == 415      # forms from other sites
    assert web.get("/mask?colour=nope").status_code == 404
    locked_web = create_app(app.shared, app.bus, "secret").test_client()
    assert locked_web.get("/api/state").status_code == 403
    assert locked_web.get("/?token=wrong").status_code == 403
    assert locked_web.get("/?token=secret").status_code == 200
    assert locked_web.get("/api/state").status_code == 200                      # cookie from the page


def test_missing_model_stops_tracking_but_not_the_app(make_app):
    app = make_app(detector__model="models/not_there.pt")
    ok(app, "track person")
    assert wait(lambda: state(app) is State.IDLE)
    assert "not_there" in app.shared.notice
    ok(app, "track red ball")
    assert wait(lambda: state(app) is State.LOCKED)


def test_through_the_serial_protocol(make_app):
    """Real serial thread and mock MCU. The sim camera needs the sim head, so watch commands only."""
    server = MockServer()
    app = make_app(actuator="serial", camera__driver="video", camera__source=_video(), camera__latency_s=0,
                   serial__port=server.url, serial__boot_wait_s=0.3)
    assert wait(lambda: app.shared.actuator.ready)
    ok(app, "track red ball")
    assert wait(lambda: state(app) is State.LOCKED)
    assert wait(lambda: server.mcu.core.pos[0] > 100)          # the ball is right of centre
    ok(app, "estop")
    assert wait(lambda: server.mcu.core.estopped, 1)
    ok(app, "reset")
    assert wait(lambda: not app.shared.actuator.estopped)
    assert state(app) is State.IDLE
    app.close()
    assert server.mcu.core.pos == pytest.approx([90, 90], abs=1)
    server.close()


def _video():
    import tempfile

    import cv2
    import numpy as np
    path = tempfile.mkdtemp() + "/ball.mp4"
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for _ in range(60):
        img = np.full((480, 640, 3), 120, np.uint8)
        cv2.circle(img, (450, 240), 30, (20, 20, 220), -1)
        out.write(img)
    out.release()
    return path
