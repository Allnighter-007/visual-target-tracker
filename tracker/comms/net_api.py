"""JSON-lines TCP server so another program or robot can send commands.

    {"cmd": "track", "target": "person"}   ->   {"ok": true, "message": "..."}
"""
from __future__ import annotations

import hmac
import json
import logging
import socketserver
import threading

from ..commands.bus import CommandBus, from_json

log = logging.getLogger(__name__)

MAX_LINE = 4096


class NetApi:
    """If a token is set, every message needs it: {"token": "...", "cmd": ...}."""

    def __init__(self, host: str, port: int, bus: CommandBus, token: str | None) -> None:
        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                while line := self.rfile.readline(MAX_LINE):
                    try:
                        data = json.loads(line)
                        text = from_json(data)
                        if token and not hmac.compare_digest(str(data.get("token", "")).encode(), token.encode()):
                            raise ValueError("wrong or missing token")
                        reply = bus.submit(text, f"net {self.client_address[0]}")
                    except ValueError as exc:       # includes JSONDecodeError and bad UTF-8
                        reply = {"ok": False, "message": str(exc)}
                    self.wfile.write(json.dumps(reply).encode() + b"\n")

        class Server(socketserver.ThreadingTCPServer):
            allow_reuse_address = True
            daemon_threads = True

            def handle_error(self, request, client_address) -> None:
                log.info("network client %s disconnected", client_address[0])

        self._server = Server((host, port), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, name="net-api", daemon=True).start()
        log.info("network API on %s:%d", host, self.port)

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
