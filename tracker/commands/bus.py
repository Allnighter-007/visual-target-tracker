"""Single entry point for commands from the terminal, the web page and the network."""
from __future__ import annotations

import logging
from typing import Protocol

from ..utils.config import Config
from .parser import Command, parse

log = logging.getLogger(__name__)


class Handler(Protocol):
    def execute(self, command: Command) -> str: ...


class CommandBus:
    def __init__(self, cfg: Config, handler: Handler) -> None:
        self._cfg, self._handler = cfg, handler

    def submit(self, text: str, source: str) -> dict:
        """Never raises: the reply says what went wrong."""
        try:
            reply = self._handler.execute(parse(text, self._cfg))
            ok = True
        except ValueError as exc:           # includes CommandError
            reply, ok = str(exc), False
        except Exception as exc:
            log.exception("command failed: %s", text)
            reply, ok = f"internal error: {exc}", False
        if not text.startswith("jog") or not ok:        # held jog keys would flood the log
            log.info("[%s] %s -> %s", source, text, reply.splitlines()[0] if reply else "ok")
        return {"ok": ok, "message": reply}


def from_json(data: object) -> str:
    """{"cmd": "track", "target": "person"} or {"cmd": "set", "args": ["kp", 0.3]} -> text."""
    if not isinstance(data, dict) or not isinstance(data.get("cmd"), str):
        raise ValueError('expected JSON like {"cmd": "track", "target": "person"}')
    args = data.get("args", [])
    if not isinstance(args, list):
        raise ValueError('"args" must be a list')
    return " ".join(str(p) for p in (data["cmd"], data.get("target", ""), *args) if p != "")
