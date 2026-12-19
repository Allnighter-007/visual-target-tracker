"""Flask dashboard: live video, commands, tuning sliders, HSV mask view."""
from __future__ import annotations

import hmac
import logging
import socket
import threading

import cv2
from flask import Flask, Response, abort, jsonify, make_response, render_template, request
from werkzeug.serving import make_server

from ..commands.bus import CommandBus, from_json
from ..commands.parser import SETTINGS
from ..detectors.hsv import colour_mask
from ..pipeline import Shared

log = logging.getLogger(__name__)

SLIDERS = ("kp", "kd", "deadband", "kff", "latency", "conf")
MASK_FPS = 8
COOKIE = "tracker_token"


def lan_address() -> str:
    """The address other devices use. Connecting a UDP socket picks the interface without sending anything."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def create_app(s: Shared, bus: CommandBus, token: str | None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False      # keep the sliders in our order

    @app.before_request
    def check_token():
        if token is None:
            return
        given = request.args.get("token") or request.headers.get("X-Token") or request.cookies.get(COOKIE, "")
        if not hmac.compare_digest(given.encode(), token.encode()):
            abort(403, "Open the full dashboard link (with ?token=...) printed in the terminal.")

    @app.get("/")
    def index():
        page = make_response(render_template("index.html", colours=list(s.cfg["hsv"])))
        if token is not None:
            page.set_cookie(COOKIE, token, httponly=True, samesite="Strict")
        return page

    def mjpeg(frames) -> Response:
        return Response((b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + f + b"\r\n" for f in frames),
                        mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.get("/video")
    def video():
        def frames():
            seq = 0
            while not s.stop.is_set():
                seq, jpeg = s.jpeg.wait_newer(seq, 1.0)
                if jpeg is not None:
                    yield jpeg
        return mjpeg(frames())

    @app.get("/mask")
    def mask():
        colour = request.args.get("colour", "")
        if colour not in s.cfg["hsv"]:
            abort(404)

        def frames():
            while not s.stop.wait(1 / MASK_FPS):
                frame = s.frames.get()
                if frame is not None:
                    yield cv2.imencode(".jpg", colour_mask(frame.image, s.cfg["hsv"][colour]))[1].tobytes()
        return mjpeg(frames())

    @app.get("/api/state")
    def state():
        tel = s.telemetry.get() or {}
        return jsonify(tel | {
            "sliders": {name: {"value": s.cfg[SETTINGS[name][0][0]], "min": SETTINGS[name][1], "max": SETTINGS[name][2]}
                        for name in SLIDERS},
            "hsv": s.cfg["hsv"],
            "in_view": [{"id": d.track_id, "cls": d.cls, "conf": round(d.conf, 2)} for d in s.manager.detections]})

    @app.post("/api/command")
    def command():
        # Requiring a JSON content type also blocks form posts from other websites.
        data = request.get_json()
        try:
            text = data["text"] if isinstance(data, dict) and isinstance(data.get("text"), str) else from_json(data)
        except ValueError as exc:
            return jsonify(ok=False, message=str(exc)), 400
        reply = bus.submit(text, "web")
        return jsonify(reply), 200 if reply["ok"] else 400

    return app


class WebDashboard:
    def __init__(self, s: Shared, bus: CommandBus, token: str | None) -> None:
        host, port = s.cfg["dashboard.host"], s.cfg["dashboard.port"]
        self._server = make_server(host, port, create_app(s, bus, token), threaded=True)
        self._server.daemon_threads = True
        shown = lan_address() if host == "0.0.0.0" else host
        self.url = f"http://{shown}:{self._server.server_port}/" + (f"?token={token}" if token else "")
        threading.Thread(target=self._server.serve_forever, name="web", daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
