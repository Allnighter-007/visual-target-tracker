"""Text -> Command. Forgiving about case, filler words and synonyms."""
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field

from ..types import TargetSpec
from ..utils.config import Config

VEHICLES = ("car", "truck", "bus", "motorcycle", "bicycle")
CLASS_WORDS = {
    "person": "person", "human": "person", "people": "person", "man": "person", "woman": "person", "me": "person",
    "car": "car", "truck": "truck", "lorry": "truck", "bus": "bus",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "bicycle": "bicycle", "bike": "bicycle", "cycle": "bicycle",
}
VERBS = {
    "track": "track", "follow": "track", "find": "track", "lock": "track", "stop": "stop", "hold": "stop",
    "halt": "stop", "home": "home", "center": "home", "centre": "home", "scan": "scan", "search": "scan",
    "estop": "estop", "e-stop": "estop", "emergency": "estop", "reset": "reset", "next": "next", "set": "set",
    "save": "save", "load": "load", "record": "record", "status": "status", "help": "help", "jog": "jog",
    "select": "select", "quit": "quit", "exit": "quit",
}
FILLER = {"the", "a", "an", "please", "on", "to", "my", "colour", "color", "coloured", "colored"}

# short name -> (config keys, low, high)
_AXIS = {"kp": (0, 1), "kd": (0, 1), "ki": (0, 0.5), "deadband": (0, 10)}
SETTINGS: dict[str, tuple[tuple[str, ...], float, float]] = {
    "step": (("control.max_step_deg",), 0.5, 30), "slew": (("control.slew_deg_s",), 10, 600),
    "kff": (("control.kff",), 0, 1.5), "latency": (("camera.latency_s",), 0, 1),
    "lag": (("control.actuator_lag_s",), 0, 0.5), "conf": (("detector.conf",), 0.05, 0.95),
    "every": (("detector.detect_every_n",), 1, 30),
}
for _name, (_lo, _hi) in _AXIS.items():
    _leaf = "deadband_deg" if _name == "deadband" else _name
    SETTINGS[_name] = ((f"control.pan.{_leaf}", f"control.tilt.{_leaf}"), _lo, _hi)
    for _axis in ("pan", "tilt"):
        SETTINGS[f"{_axis}.{_name}"] = ((f"control.{_axis}.{_leaf}",), _lo, _hi)

HELP = """track person|face|car|truck|bus|motorcycle|bicycle|vehicle|robot|any
track <colour> ball | track <colour> object | track marker <id> | track id <n>
track click, then drag a box on the dashboard (or: select <x> <y> <w> <h>)
next | stop | home | scan | estop | reset | jog <pan deg> <tilt deg>
set <{settings}> <value>   (pan.kp / tilt.kp for one axis) | set prediction on|off
set hsv <colour> <h> <s> <v> <h> <s> <v> [second range] | save | load hsv
record on|off | status | quit"""


class CommandError(ValueError):
    """The message is shown to the user."""


@dataclass(frozen=True)
class Command:
    name: str
    spec: TargetSpec | None = None
    args: tuple = field(default_factory=tuple)


def help_text() -> str:
    return HELP.format(settings="|".join(s for s in SETTINGS if "." not in s))


def any_spec() -> TargetSpec:
    return TargetSpec("any", "anything", classes=("person", *VEHICLES))


def _number(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise CommandError(f"'{text}' is not a number") from None
    if not math.isfinite(value):        # float() accepts "nan", which would poison the controller
        raise CommandError(f"'{text}' is not a usable number")
    return value


def _int(text: str) -> int:
    value = _number(text)
    if value != int(value):
        raise CommandError(f"'{text}' must be a whole number")
    return int(value)


def _suggest(word: str, options: list[str]) -> str:
    close = difflib.get_close_matches(word, options, 1)
    return f" Did you mean '{close[0]}'?" if close else ""


def _one(words: list[str], usage: str) -> str:
    if len(words) != 1:
        raise CommandError(f"usage: {usage}")
    return words[0]


def _parse_target(words: list[str], cfg: Config) -> Command:
    words = [w for w in words if w not in FILLER]
    if not words:
        raise CommandError("track what? For example: track person, track red ball, track marker 7")
    head, rest = words[0], words[1:]
    colours = list(cfg["hsv"])
    if head == "id":
        return Command("track_id", args=(_int(_one(rest, "track id <n>")),))
    if head in ("marker", "tag", "aruco"):
        n = _int(_one(rest, "track marker <id>"))
        if not 0 <= n < 50:
            raise CommandError("marker ids go from 0 to 49 (DICT_4X4_50)")
        return Command("track", TargetSpec("aruco", f"marker {n}", marker_id=n))
    if head in colours:
        shape = rest[0] if rest else "object"
        if len(rest) > 1 or shape not in ("ball", "object", "thing"):
            raise CommandError(f"usage: track {head} ball | track {head} object")
        return Command("track", TargetSpec("hsv", f"{head} {shape}", colour=head, ball=shape == "ball"))
    if rest:
        raise CommandError(f"cannot understand target '{' '.join(words)}'." + _suggest(head, colours))
    if head == "ball":
        return Command("track", TargetSpec("hsv", "any ball", ball=True))
    if head in ("face", "faces"):
        return Command("track", TargetSpec("face", "face"))
    if head == "robot":
        return Command("track", TargetSpec("robot", "robot"))
    if head in ("click", "select"):
        return Command("await_click")
    if head in ("any", "anything", "something"):
        return Command("track", any_spec())
    if head in ("vehicle", "vehicles"):
        return Command("track", TargetSpec("yolo", "vehicle", classes=VEHICLES))
    if head in CLASS_WORDS:
        name = CLASS_WORDS[head]
        return Command("track", TargetSpec("yolo", name, classes=(name,)))
    options = [*CLASS_WORDS, *colours, "face", "robot", "marker", "click", "any", "vehicle", "ball", "id"]
    raise CommandError(f"unknown target '{head}'." + (_suggest(head, options) or " Type 'help' for the list."))


def _parse_set(words: list[str], cfg: Config) -> Command:
    if words and words[0] == "hsv":
        colours = list(cfg["hsv"])
        if len(words) not in (8, 14) or words[1] not in colours:
            raise CommandError(f"usage: set hsv <{'|'.join(colours)}> h s v h s v [h s v h s v]")
        n = [_int(w) for w in words[2:]]
        ranges = [[n[i:i + 3], n[i + 3:i + 6]] for i in range(0, len(n), 6)]
        for low, high in ranges:
            if any(not 0 <= lo <= hi <= top for lo, hi, top in zip(low, high, (179, 255, 255))):
                raise CommandError("HSV needs low <= high, hue 0-179, saturation and value 0-255")
        return Command("set_hsv", args=(words[1], ranges))
    if len(words) != 2:
        raise CommandError("usage: set <name> <value>, for example: set kp 0.3")
    name, text = words
    if name == "prediction":
        if text not in ("on", "off"):
            raise CommandError("usage: set prediction on|off")
        return Command("set", args=(name, ("control.prediction",), text == "on"))
    if name not in SETTINGS:
        raise CommandError(f"unknown setting '{name}'." + (_suggest(name, list(SETTINGS))
                                                           or f" Choose one of: {', '.join(SETTINGS)}"))
    keys, low, high = SETTINGS[name]
    value = _int(text) if name == "every" else _number(text)
    if not low <= value <= high:
        raise CommandError(f"{name} must be between {low} and {high}")
    return Command("set", args=(name, keys, value))


def parse(text: str, cfg: Config) -> Command:
    words = text.lower().replace(",", " ").split()
    if not words:
        raise CommandError("empty command. Type 'help' for the list.")
    verb, rest = VERBS.get(words[0]), words[1:]
    if verb is None:
        raise CommandError(f"unknown command '{words[0]}'." + (_suggest(words[0], list(VERBS))
                                                               or " Type 'help' for the list."))
    if verb == "track":
        return _parse_target(rest, cfg)
    if verb == "set":
        return _parse_set(rest, cfg)
    if verb == "select":
        if len(rest) != 4:
            raise CommandError("usage: select <x> <y> <width> <height> (pixels)")
        box = tuple(_int(w) for w in rest)
        if min(box[0], box[1]) < 0 or min(box[2], box[3]) < 8:
            raise CommandError("the box must be inside the image and at least 8 pixels wide and high")
        return Command("track", TargetSpec("click", "selected object", box=box))
    if verb == "jog":
        if len(rest) != 2:
            raise CommandError("usage: jog <pan degrees> <tilt degrees>")
        return Command("jog", args=tuple(_number(w) for w in rest))
    if verb == "record":
        if rest not in (["on"], ["off"]):
            raise CommandError("usage: record on|off")
        return Command("record", args=(rest[0] == "on",))
    if verb == "load" and rest != ["hsv"]:
        raise CommandError("usage: load hsv")
    # Extra words after stop/estop are ignored on purpose: "stop now!" must stop.
    return Command(verb)
