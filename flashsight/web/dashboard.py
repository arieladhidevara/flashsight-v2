from __future__ import annotations

import json
import queue
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import cv2
import numpy as np


class DashboardServer:
    _FRAME_ACTIVE_WINDOW_SEC = 2.5
    _STATIC_FILES: dict[str, tuple[str, str]] = {
        "/": ("index.html", "text/html; charset=utf-8"),
        "/index.html": ("index.html", "text/html; charset=utf-8"),
        "/styles.css": ("styles.css", "text/css; charset=utf-8"),
        "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    }
    _VALID_ACTIONS = {
        "toggle_depth",
        "toggle_geometry",
        "toggle_feedback",
        "zero_offset",
        "reset_tracking",
        "reset_lasso",
        "quit",
        "select_point",
        "set_texture_prompt",
        "manual_lasso_start",
        "manual_lasso_add",
        "manual_lasso_finish",
        "manual_lasso_cancel",
        "set_hover_layer",
        "run_calibration",
        "run_self_calibration",
        "self_calib_capture",
        "self_calib_next",
        "self_calib_cancel",
        "upload_texture",
    }

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        assets_dir: Path | None = None,
        jpeg_quality: int = 78,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self.assets_dir = (
            Path(assets_dir)
            if assets_dir is not None
            else (Path(__file__).resolve().parents[2] / "frontend")
        )
        self._jpeg_quality = int(np.clip(int(jpeg_quality), 45, 95))

        self._lock = threading.Lock()
        self._main_jpeg: bytes = b""
        self._projector_jpeg: bytes = b""
        self._state: dict[str, Any] = {
            "target_locked": False,
            "lost_frames": 0,
            "distance_m": None,
            "view_mode": "RGB",
            "geometry_on": False,
            "feedback_state": "OFF",
            "texture_mode": "RED",
            "texture_active": False,
            "status_text": "Waiting for runtime...",
            "fps": 0.0,
            "frame_idx": 0,
            "target_outline": [],
            "active_layer_id": None,
            "layers": [],
            "manual_lasso_active": False,
            "manual_lasso_points": [],
            "hover_layer_id": None,
            "pointer_layer_id": None,
            "pointer_index_only": False,
            "pointer_detected": False,
            "pointer_x": None,
            "pointer_y": None,
            "pointer_source": "none",
            "camera_view_crop": {
                "active": False,
                "x": 0,
                "y": 0,
                "w": 640,
                "h": 480,
                "src_w": 640,
                "src_h": 480,
            },
        }
        self._actions: queue.Queue[dict[str, Any]] = queue.Queue()
        self._started_at = time.time()
        self._last_main_frame_request_ts = 0.0
        self._last_projector_frame_request_ts = 0.0

        self._placeholder_main = self._build_placeholder_frame("Waiting for camera feed")
        self._placeholder_projector = self._build_placeholder_frame("Waiting for projector feed")

        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def url(self) -> str:
        if self.host in ("0.0.0.0", ""):
            host = "127.0.0.1"
        else:
            host = self.host
        return f"http://{host}:{self.port}"

    def start(self) -> None:
        if self._server is not None:
            return
        if not self.assets_dir.exists():
            raise FileNotFoundError(f"Dashboard assets directory not found: {self.assets_dir}")

        handler_cls = self._build_handler()
        self._server = ThreadingHTTPServer((self.host, self.port), handler_cls)
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            name="FlashSightDashboard",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._server = None
        self._thread = None

    def update_frames(
        self,
        main_frame_bgr: np.ndarray | None = None,
        projector_frame_bgr: np.ndarray | None = None,
    ) -> None:
        main_jpeg: bytes | None = None
        proj_jpeg: bytes | None = None
        now = time.time()
        encode_main = (now - float(self._last_main_frame_request_ts)) <= float(self._FRAME_ACTIVE_WINDOW_SEC)
        encode_projector = (now - float(self._last_projector_frame_request_ts)) <= float(self._FRAME_ACTIVE_WINDOW_SEC)
        if main_frame_bgr is not None and encode_main:
            main_jpeg = self._encode_frame(main_frame_bgr)
        if projector_frame_bgr is not None and encode_projector:
            proj_jpeg = self._encode_frame(projector_frame_bgr)

        with self._lock:
            if main_jpeg:
                self._main_jpeg = main_jpeg
            if proj_jpeg:
                self._projector_jpeg = proj_jpeg

    def update_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            self._state = dict(state)

    def pop_actions(self, max_items: int = 1) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        max_items = max(0, int(max_items))
        for _ in range(max_items):
            try:
                items.append(self._actions.get_nowait())
            except queue.Empty:
                break
        return items

    def _encode_frame(self, frame_bgr: np.ndarray) -> bytes:
        if frame_bgr.size <= 0:
            return b""
        frame = frame_bgr
        if frame.dtype != np.uint8:
            frame = np.clip(frame.astype(np.float32), 0.0, 255.0).astype(np.uint8)
        ok, buf = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), int(self._jpeg_quality)],
        )
        if not ok:
            return b""
        return bytes(buf.tobytes())

    def _build_placeholder_frame(self, text: str) -> bytes:
        h, w = 360, 640
        y = np.linspace(0.0, 1.0, h, dtype=np.float32).reshape(h, 1)
        x = np.linspace(0.0, 1.0, w, dtype=np.float32).reshape(1, w)
        b = (36 + 84 * (0.4 + 0.6 * x)).astype(np.uint8)
        g = (28 + 76 * (0.4 + 0.6 * y)).astype(np.uint8)
        r = (10 + 42 * (1.0 - y)).astype(np.uint8)
        img = np.dstack((b.repeat(h, axis=0), g.repeat(w, axis=1), r.repeat(w, axis=1)))
        cv2.putText(img, text, (30, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 250, 255), 2, cv2.LINE_AA)
        return self._encode_frame(img)

    def _snapshot_state(self) -> dict[str, Any]:
        with self._lock:
            state = dict(self._state)
        state["uptime_sec"] = max(0.0, time.time() - self._started_at)
        return state

    def _get_main_frame(self) -> bytes:
        self._last_main_frame_request_ts = time.time()
        with self._lock:
            jpeg = self._main_jpeg
        return jpeg if jpeg else self._placeholder_main

    def _get_projector_frame(self) -> bytes:
        self._last_projector_frame_request_ts = time.time()
        with self._lock:
            jpeg = self._projector_jpeg
        return jpeg if jpeg else self._placeholder_projector

    def _read_asset(self, filename: str) -> bytes | None:
        asset_path = self.assets_dir / filename
        if not asset_path.exists() or not asset_path.is_file():
            return None
        return asset_path.read_bytes()

    def _enqueue_action(self, payload: dict[str, Any]) -> tuple[bool, str]:
        if not isinstance(payload, dict):
            return False, "Invalid payload type."
        action = str(payload.get("action", "")).strip().lower()
        if action not in self._VALID_ACTIONS:
            return False, "Unknown action."

        clean: dict[str, Any] = {"action": action}
        if action == "select_point":
            try:
                clean["x"] = int(payload.get("x"))
                clean["y"] = int(payload.get("y"))
            except Exception:
                return False, "select_point requires integer x and y."
            layer_id = payload.get("layer_id")
            if layer_id is not None:
                try:
                    clean["layer_id"] = int(layer_id)
                except Exception:
                    return False, "select_point layer_id must be integer."
        elif action == "set_texture_prompt":
            clean["prompt"] = str(payload.get("prompt", ""))
            layer_id = payload.get("layer_id")
            if layer_id is not None:
                try:
                    clean["layer_id"] = int(layer_id)
                except Exception:
                    return False, "set_texture_prompt layer_id must be integer."
        elif action == "manual_lasso_add":
            try:
                clean["x"] = int(payload.get("x"))
                clean["y"] = int(payload.get("y"))
            except Exception:
                return False, "manual_lasso_add requires integer x and y."
        elif action == "set_hover_layer":
            layer_id = payload.get("layer_id")
            if layer_id is None:
                clean["layer_id"] = None
            else:
                try:
                    clean["layer_id"] = int(layer_id)
                except Exception:
                    return False, "set_hover_layer layer_id must be integer or null."
        elif action in {"manual_lasso_start", "manual_lasso_finish", "manual_lasso_cancel"}:
            pass
        elif action == "upload_texture":
            layer_id = payload.get("layer_id")
            if layer_id is not None:
                try:
                    clean["layer_id"] = int(layer_id)
                except Exception:
                    return False, "upload_texture layer_id must be integer."
            image_b64 = payload.get("image_b64", "")
            if not isinstance(image_b64, str) or len(image_b64) < 4:
                return False, "upload_texture requires non-empty image_b64."
            clean["image_b64"] = image_b64

        self._actions.put(clean)
        return True, "queued"

    def _build_handler(self) -> type[BaseHTTPRequestHandler]:
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_cors_headers(self) -> None:
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header("Access-Control-Allow-Headers", "Content-Type")

            def _send_bytes(
                self,
                body: bytes,
                content_type: str,
                status: HTTPStatus = HTTPStatus.OK,
                no_cache: bool = True,
            ) -> None:
                try:
                    self.send_response(int(status))
                    self._send_cors_headers()
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(body)))
                    if no_cache:
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                        self.send_header("Pragma", "no-cache")
                        self.send_header("Expires", "0")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                    self.close_connection = True
                    return

            def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
                body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
                self._send_bytes(body, "application/json; charset=utf-8", status=status, no_cache=True)

            def _read_json_body(self) -> dict[str, Any]:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0:
                    return {}
                raw = self.rfile.read(content_len)
                if not raw:
                    return {}
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                except Exception:
                    return {}
                if isinstance(parsed, dict):
                    return parsed
                return {}

            def do_OPTIONS(self) -> None:
                self.send_response(int(HTTPStatus.NO_CONTENT))
                self._send_cors_headers()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_GET(self) -> None:
                path = urlsplit(self.path).path
                if path in dashboard._STATIC_FILES:
                    filename, content_type = dashboard._STATIC_FILES[path]
                    body = dashboard._read_asset(filename)
                    if body is None:
                        self._send_json({"ok": False, "error": "Asset not found."}, status=HTTPStatus.NOT_FOUND)
                        return
                    self._send_bytes(body, content_type, status=HTTPStatus.OK, no_cache=(path == "/"))
                    return

                if path == "/api/frame/main.jpg":
                    self._send_bytes(dashboard._get_main_frame(), "image/jpeg", status=HTTPStatus.OK, no_cache=True)
                    return

                if path == "/api/frame/projector.jpg":
                    self._send_bytes(dashboard._get_projector_frame(), "image/jpeg", status=HTTPStatus.OK, no_cache=True)
                    return

                if path == "/api/state":
                    self._send_json(dashboard._snapshot_state(), status=HTTPStatus.OK)
                    return

                if path == "/health":
                    self._send_json({"ok": True}, status=HTTPStatus.OK)
                    return

                self._send_json({"ok": False, "error": "Not found."}, status=HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                path = urlsplit(self.path).path
                if path != "/api/control":
                    self._send_json({"ok": False, "error": "Not found."}, status=HTTPStatus.NOT_FOUND)
                    return
                payload = self._read_json_body()
                ok, message = dashboard._enqueue_action(payload)
                if ok:
                    self._send_json({"ok": True, "message": message}, status=HTTPStatus.OK)
                else:
                    self._send_json({"ok": False, "message": message}, status=HTTPStatus.BAD_REQUEST)

        return Handler
