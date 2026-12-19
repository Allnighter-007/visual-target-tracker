import pytest

from tests.helpers import sim_config
from tracker.commands.bus import CommandBus, from_json
from tracker.commands.parser import VEHICLES, CommandError, parse

CFG = sim_config()


@pytest.mark.parametrize("text,kind,label", [
    ("track person", "yolo", "person"), ("TRACK Human", "yolo", "person"), ("follow me", "yolo", "person"),
    ("track face", "face", "face"), ("please track", None, None), ("track the red ball", "hsv", "red ball"),
    ("track blue", "hsv", "blue object"), ("track green object", "hsv", "green object"), ("track ball", "hsv", "any ball"),
    ("track robot", "robot", "robot"), ("track marker 7", "aruco", "marker 7"), ("track any", "any", "anything"),
    ("track lorry", "yolo", "truck"), ("select 10 20 50 60", "click", "selected object")])
def test_targets(text, kind, label):
    if kind is None:
        with pytest.raises(CommandError):
            parse(text, CFG)
        return
    spec = parse(text, CFG).spec
    assert (spec.kind, spec.label) == (kind, label)


def test_vehicle_is_every_vehicle_class():
    assert parse("track vehicle", CFG).spec.classes == VEHICLES


@pytest.mark.parametrize("text,name,args", [
    ("track id 3", "track_id", (3,)), ("track click", "await_click", ()), ("Stop now!", "stop", ()), ("home", "home", ()),
    ("E-STOP", "estop", ()), ("record on", "record", (True,)), ("jog -2 1.5", "jog", (-2.0, 1.5)), ("scan", "scan", ()),
    ("set pan.kp 0.3", "set", ("pan.kp", ("control.pan.kp",), 0.3)),
    ("set hsv red 0 1 2 3 4 5", "set_hsv", ("red", [[[0, 1, 2], [3, 4, 5]]]))])
def test_commands(text, name, args):
    c = parse(text, CFG)
    assert (c.name, c.args) == (name, args)


@pytest.mark.parametrize("text,hint", [
    ("", "help"), ("trak person", "track"), ("track persn", "person"), ("track marker", "usage"), ("track marker 99", "49"),
    ("track id x", "number"), ("set kp nan", "usable"), ("set kp 9", "between"), ("set kq 1", "kp"), ("jog 1", "usage"),
    ("jog inf 0", "usable"), ("set hsv red 5 0 0 1 9 9", "low <= high"), ("select 0 0 2 2", "8 pixels"), ("record", "usage"),
    ("track red banana", "usage"), ("load", "usage"), ("set every 1.5", "whole")])
def test_errors_are_helpful(text, hint):
    with pytest.raises(CommandError, match=hint):
        parse(text, CFG)


def test_bus_never_raises():
    class Broken:
        def execute(self, command):
            raise RuntimeError("boom")
    bus = CommandBus(CFG, Broken())
    assert bus.submit("home", "test") == {"ok": False, "message": "internal error: boom"}
    assert not bus.submit("nonsense", "test")["ok"]


def test_json():
    assert from_json({"cmd": "track", "target": "red ball"}) == "track red ball"
    assert from_json({"cmd": "set", "args": ["kp", 0.3]}) == "set kp 0.3"
    for bad in ([], {}, {"cmd": 3}, {"cmd": "x", "args": "y"}, None):
        with pytest.raises(ValueError):
            from_json(bad)
